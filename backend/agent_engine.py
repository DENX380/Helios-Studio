import json
import os
import re
import threading
import time
from typing import Any, Dict, List, Optional

from backend.access_policy import build_dynamic_tool_schema, has_any_tools, resolve_model_access_policy
from backend.config import load_config, save_config
from backend.event_bus import event_bus
from backend.mcp_manager import mcp_manager
from backend.providers import CancelToken, list_ollama_models, stream_chat
from backend.storage import (
    append_message,
    get_session,
    list_rules,
    list_skills,
    rollback_checkpoint,
    save_session,
)
from backend.workspace_tools import execute_tool, safe_workspace_path

TOOL_BLOCK_RE = re.compile(r"<(?:tool|tool_call)>\s*(.*?)\s*</(?:tool|tool_call)>", re.DOTALL)
AT_FILE_RE = re.compile(r"@([A-Za-z0-9_./\\-]+\.[A-Za-z0-9]{1,10})")

TOOL_SCHEMA_DOC = """Доступные инструменты (вызывай строго блоком <tool>{"tool": "имя", "args": {...}}</tool>, по одному за шаг, затем жди результат; когда задача готова — отвечай обычным текстом БЕЗ тега <tool>):
- list_files {"path": "."} — список файлов и папок в рабочей директории
- read_file {"path": "rel/path", "start_line": 1, "end_line": 250} — прочитать файл с номерами строк
- grep_search {"query": "regex", "path": "."} — поиск текста или регулярного выражения по проекту
- write_file {"path": "rel/path", "content": "..."} — создать или перезаписать файл (автоматически сохраняет чекпоинт отката)
- edit_file {"path": "rel/path", "target": "точный фрагмент", "replacement": "новый фрагмент"} — точечно изменить файл с diff и чекпоинтом
- run_command {"command": "..."} — выполнить shell-команду в рабочей папке (опасные команды требуют подтверждения оператора)
- web_search {"query": "..."} — поиск актуальной информации в интернете
- create_artifact {"title": "...", "kind": "markdown|html", "summary": "...", "content": "..."} — создать отчёт, план или интерактивный HTML-артефакт
- update_steps {"steps": [{"title": "Краткий шаг", "status": "in_progress|done|pending"}]} — обновить живой чек-лист выполнения
- spawn_subagent {"role": "Код-ревьюер", "prompt": "..."} — запустить параллельного субагента для отдельной подзадачи
- mcp_call {"server": "имя_сервера", "tool": "имя_инструмента", "arguments": {...}} — вызвать инструмент подключённого MCP-сервера"""


class AgentEngine:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._active_runs: Dict[str, CancelToken] = {}

    def is_running(self, session_id: str) -> bool:
        with self._lock:
            return session_id in self._active_runs

    def cancel(self, session_id: str) -> bool:
        with self._lock:
            token = self._active_runs.get(session_id)
        if not token:
            event_bus.cancel_session_permissions(session_id)
            return False
        token.cancel()
        event_bus.cancel_session_permissions(session_id)
        return True

    def _build_system_prompt(
        self,
        cfg: Dict[str, Any],
        workspace: str,
        mode: str,
        summary: str = "",
        policy: Optional[Dict[str, Any]] = None,
    ) -> str:
        pol = policy or resolve_model_access_policy(cfg)
        parts = [cfg.get("system_prompt", "").strip()]

        if pol.get("level") == "chat_only" or not has_any_tools(pol):
            parts.append("Уровень прав доступа модели к ПК: ТОЛЬКО ЧАТ. Все инструменты, чтение файлов и команды отключены. Отвечай обычным текстом без тегов <tool>.")
        else:
            scope_txt = "ПОЛНЫЙ ДОСТУП К ПК (файлы по любым путям, программы и терминал)" if (pol.get("read_full_pc") or pol.get("write_full_pc")) else f"Рабочая папка проекта: {workspace}"
            parts.append(f"{scope_txt}\nУровень прав модели: {pol.get('title')} ({pol.get('level')}).\nТекущий режим агента: {mode}.")
            if mode == "PLAN":
                parts.append("РЕЖИМ PLAN: правка файлов проекта и запуск команд отключены, но чтение файлов, веб-поиск, артефакты и генерация медиа (озвучка, музыка, картинки, видео) ПОЛНОСТЬЮ РАЗРЕШЕНЫ.")
            elif mode == "OVERDRIVE":
                parts.append("РЕЖИМ OVERDRIVE: действуй максимально автономно в рамках выданных прав доступа, проверяй код тестами.")
            schema = build_dynamic_tool_schema(pol)
            if schema:
                parts.append(schema)
            if pol.get("allow_media_tools"):
                parts.append(
                    "ОБЯЗАТЕЛЬНОЕ ПРАВИЛО ПО МЕДИА (ОЗВУЧКА / МУЗЫКА / ИЗОБРАЖЕНИЯ / ВИДЕО): "
                    "У тебя РЕАЛЬНО работают встроенные инструменты generate_voice, generate_music, generate_image и generate_video — "
                    "они уже подключены внутри HELIOS Studio и работают сразу без API-ключей. "
                    "НИКОГДА не отвечай пользователю «я не могу синтезировать голос / создать музыку / у меня нет доступа к VoiceStudio/API» "
                    "и НЕ пиши вместо этого Python-скрипты (например Google Cloud TTS). "
                    "Когда пользователь просит озвучить текст, сделать голос, музыку, звук, картинку или видео — СРАЗУ вызывай нужный инструмент с engine=\"auto\":\n"
                    '- Озвучка: <tool>{"tool": "generate_voice", "args": {"text": "Текст для озвучки", "engine": "auto"}}</tool>\n'
                    '- Музыка/SFX: <tool>{"tool": "generate_music", "args": {"prompt": "lofi chill 85 bpm", "engine": "auto", "duration": 15}}</tool>\n'
                    '- Картинка: <tool>{"tool": "generate_image", "args": {"prompt": "описание", "engine": "auto"}}</tool>'
                )

        active_rules = [r for r in list_rules() if r.get("enabled") and r.get("content")]
        if active_rules:
            rule_block = "\n".join(f"- [{r['name']}]: {r['content']}" for r in active_rules)
            parts.append("Активные правила пользователя:\n" + rule_block)

        active_skills = [s for s in list_skills() if s.get("enabled") and s.get("content")]
        if active_skills:
            skill_block = "\n".join(f"- {s['name']}: {s['content']}" for s in active_skills)
            parts.append("Активные навыки (Skills):\n" + skill_block)

        if pol.get("allow_mcp"):
            mcp_tools = mcp_manager.all_connected_tools()
            if mcp_tools:
                mcp_lines = "\n".join(f"- server={t['server']} tool={t['name']}: {t['description'][:120]}" for t in mcp_tools[:25])
                parts.append("Подключённые MCP-инструменты (вызывай через mcp_call):\n" + mcp_lines)

        if summary:
            parts.append("Краткое содержание предыдущей части диалога:\n" + summary)

        return "\n\n".join(p for p in parts if p)

    @staticmethod
    def _parse_tool_call(text: str) -> Optional[Dict[str, Any]]:
        match = TOOL_BLOCK_RE.search(text or "")
        if not match:
            return None
        raw = re.sub(r"^```(?:json)?|```$", "", match.group(1).strip(), flags=re.MULTILINE).strip()
        try:
            obj = json.loads(raw)
        except Exception:
            return {"tool": "__invalid__", "args": {}, "raw": raw[:300]}
        if not isinstance(obj, dict):
            return {"tool": "__invalid__", "args": {}, "raw": raw[:300]}
        tname = obj.get("tool") or obj.get("name")
        if not tname:
            return {"tool": "__invalid__", "args": {}, "raw": raw[:300]}
        args = obj.get("args") if isinstance(obj.get("args"), dict) else obj.get("arguments")
        return {
            "tool": str(tname),
            "args": args if isinstance(args, dict) else {},
        }

    @staticmethod
    def _strip_tool_blocks(text: str) -> str:
        return TOOL_BLOCK_RE.sub("", text or "").strip()

    @staticmethod
    def _expand_at_files(prompt: str, workspace: str) -> str:
        refs = AT_FILE_RE.findall(prompt)
        if not refs:
            return prompt
        attachments = []
        seen = set()
        for rel in refs[:4]:
            if rel in seen:
                continue
            seen.add(rel)
            try:
                full = safe_workspace_path(workspace, rel)
                if os.path.isfile(full) and os.path.getsize(full) <= 120_000:
                    with open(full, "r", encoding="utf-8", errors="replace") as handle:
                        data = handle.read(10000)
                    attachments.append(f"--- Содержимое @{rel} ---\n{data}\n--- Конец @{rel} ---")
            except Exception:
                continue
        if not attachments:
            return prompt
        return prompt + "\n\n" + "\n\n".join(attachments)

    def _resolve_provider_model(self, cfg: Dict[str, Any], provider: Optional[str], model: Optional[str]) -> tuple[str, str]:
        prov = (provider or cfg.get("provider") or "ollama").lower()
        mod = (model or cfg.get("model") or "").strip()
        if prov == "ollama":
            installed = [m["name"] for m in list_ollama_models(cfg)]
            if not installed:
                raise RuntimeError("Ollama не запущена или в ней нет установленных моделей.")
            if not mod or (mod not in installed and f"{mod}:latest" not in installed):
                mod = installed[0]
        elif not mod:
            models = cfg.get("providers", {}).get(prov, {}).get("models", [])
            mod = models[0] if models else ""
        return prov, mod

    def _handle_slash(self, session_id: str, user_text: str, cfg: Dict[str, Any]) -> Optional[str]:
        parts = user_text.strip().split(maxsplit=1)
        cmd = parts[0].lower()
        if cmd in ("/plan", "/build", "/overdrive"):
            new_mode = cmd[1:].upper()
            save_config({"mode": new_mode})
            event_bus.publish("config_updated", {"mode": new_mode})
            return f"Режим агента переключён на **{new_mode}**."
        if cmd == "/clear":
            sess = get_session(session_id)
            if sess:
                sess["messages"] = []
                sess["summary"] = ""
                sess["steps"] = []
                save_session(sess)
            return "История текущей сессии очищена."
        if cmd == "/undo":
            sess = get_session(session_id)
            cps = [c for c in (sess or {}).get("checkpoints", []) if not c.get("rolled_back")]
            if not cps:
                return "Нет активных чекпоинтов для отката."
            res = rollback_checkpoint(cps[-1]["id"])
            return f"Откат выполнен: `{res['rel_path']}` (чекпоинт `{res['id']}`)."
        if cmd == "/diff":
            sess = get_session(session_id)
            cps = (sess or {}).get("checkpoints", [])[-5:]
            if not cps:
                return "В этой сессии пока нет изменений файлов."
            blocks = [f"### {c['rel_path']} (+{c['added']} -{c['removed']})\n```diff\n{c.get('diff', '')[:2000]}\n```" for c in cps]
            return "\n\n".join(blocks)
        if cmd == "/compact":
            sess = get_session(session_id)
            if not sess or len(sess.get("messages", [])) < 4:
                return "История слишком короткая для сжатия."
            prov, mod = self._resolve_provider_model(cfg, None, None)
            snippet = "\n".join(f"{m['role']}: {m['content'][:500]}" for m in sess["messages"][:-2])
            res = stream_chat(
                prov,
                mod,
                [
                    {"role": "system", "content": "Сожми историю диалога в краткое резюме (5-8 пунктов) с ключевыми фактами, файлами и решениями."},
                    {"role": "user", "content": snippet},
                ],
                temperature=0.2,
                cfg=cfg,
            )
            sess["summary"] = res["content"].strip()
            sess["messages"] = sess["messages"][-2:]
            save_session(sess)
            return "Контекст сжат в резюме:\n\n" + sess["summary"]
        return None

    def _run_subagent(self, role: str, prompt: str, workspace: str, cfg: Dict[str, Any], provider: str, model: str, cancel_token: CancelToken) -> str:
        messages = [
            {"role": "system", "content": f"Ты — специализированный субагент с ролью «{role}». Рабочая папка: {workspace}. Ответь максимально сжато, точно и по делу."},
            {"role": "user", "content": prompt},
        ]
        res = stream_chat(provider, model, messages, temperature=0.3, num_ctx=cfg.get("num_ctx", 4096), cancel_token=cancel_token, cfg=cfg)
        return res.get("content", "").strip()

    def start_chat_turn(
        self,
        session_id: str,
        user_message: str,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        mode: Optional[str] = None,
    ) -> Dict[str, Any]:
        with self._lock:
            if session_id in self._active_runs:
                raise RuntimeError("Агент уже обрабатывает запрос в этой сессии")
            cancel_token = CancelToken()
            self._active_runs[session_id] = cancel_token

        user_msg = append_message(session_id, "user", user_message)
        event_bus.publish("chat_user", {"session_id": session_id, "message": user_msg})

        thread = threading.Thread(
            target=self._run_worker,
            args=(session_id, user_message, provider, model, mode, cancel_token),
            daemon=True,
        )
        thread.start()
        return {"ok": True, "session_id": session_id, "message_id": user_msg["id"]}

    def _run_worker(
        self,
        session_id: str,
        user_message: str,
        provider: Optional[str],
        model: Optional[str],
        mode: Optional[str],
        cancel_token: CancelToken,
    ) -> None:
        cfg = load_config()
        active_mode = (mode or cfg.get("mode") or "BUILD").upper()
        workspace = cfg.get("workspace") or os.getcwd()
        think_proc_id = None

        try:
            if user_message.strip().startswith("/"):
                slash_reply = self._handle_slash(session_id, user_message, cfg)
                if slash_reply is not None:
                    saved = append_message(session_id, "assistant", slash_reply, meta={"slash": True})
                    event_bus.publish("chat_done", {"session_id": session_id, "message": saved})
                    return

            prov, mod = self._resolve_provider_model(cfg, provider, model)
            policy = resolve_model_access_policy(cfg, prov, mod)
            chat_only_mode = policy.get("level") == "chat_only" or not has_any_tools(policy)
            sess = get_session(session_id) or {}
            history = sess.get("messages", [])[:-1]
            summary = sess.get("summary", "")

            can_read_files = bool(policy.get("read_workspace") or policy.get("read_full_pc"))
            expanded_user = self._expand_at_files(user_message, workspace) if can_read_files else user_message
            system_prompt = self._build_system_prompt(cfg, workspace, active_mode, summary, policy=policy)

            conv: List[Dict[str, str]] = [{"role": "system", "content": system_prompt}]
            for m in history[-18:]:
                conv.append({"role": m["role"], "content": m["content"]})
            conv.append({"role": "user", "content": expanded_user})

            max_steps = 1 if chat_only_mode else max(2, min(20, int(cfg.get("max_steps", 12))))
            collected_tools: List[Dict[str, Any]] = []
            final_text = ""
            total_tokens = 0
            last_tps = 0.0

            think_proc = event_bus.spawn_process(
                "THINK",
                f"CORE · {mod[:20]}",
                f"Рассуждение агента ({prov} / {mod})",
                "LIVE STREAM",
                code="Инициализация контекста...",
                progress=18,
                session_id=session_id,
            )
            think_proc_id = think_proc["id"]
            event_bus.set_neural_state("EMBED", "Токенизация запроса и Embeddings", provider=prov, model=mod, tps=0.0, tokens=0)

            for step_idx in range(max_steps):
                if cancel_token.is_cancelled():
                    final_text = (final_text + "\n\n*(Выполнение остановлено пользователем)*").strip()
                    break

                est_chars = sum(len(m["content"]) for m in conv)
                ctx_pct = min(98, max(6, int((est_chars / 3.5) / max(1024, int(cfg.get("num_ctx", 4096))) * 100)))
                event_bus.set_telemetry(ctx_pct=ctx_pct)
                event_bus.set_neural_state(
                    "PREFILL",
                    f"Прогрев слоёв и KV-кэша (шаг {step_idx + 1})",
                    provider=prov,
                    model=mod,
                    ctx_pct=ctx_pct,
                    tokens=total_tokens,
                )

                step_buffer: List[str] = []
                last_delta_emit = [0.0]
                last_proc_emit = [0.0]

                def on_token(delta: str, tps: float) -> None:
                    if delta:
                        step_buffer.append(delta)
                    now = time.time()
                    if now - last_delta_emit[0] >= 0.09:
                        last_delta_emit[0] = now
                        event_bus.set_telemetry(tps=tps)
                        joined = "".join(step_buffer)
                        est_tok = total_tokens + max(1, len(joined) // 3)
                        if joined:
                            event_bus.set_neural_state("DECODE", f"Активация весов · {tps} ток/с", provider=prov, model=mod, tps=tps, tokens=est_tok, ctx_pct=ctx_pct)
                        else:
                            event_bus.set_neural_state("THINKING", f"Скрытое рассуждение · {tps} ток/с", provider=prov, model=mod, tps=tps, tokens=est_tok, ctx_pct=ctx_pct)
                        event_bus.publish(
                            "chat_delta",
                            {
                                "session_id": session_id,
                                "step": step_idx,
                                "text": joined if joined else "*(Модель размышляет...)*",
                                "tps": tps,
                            },
                        )
                    if now - last_proc_emit[0] >= 0.30:
                        last_proc_emit[0] = now
                        joined = "".join(step_buffer)
                        event_bus.update_process(
                            think_proc_id,
                            progress=min(94, 22 + step_idx * 14 + min(30, len(joined) // 45)),
                            tokens=f"{round((total_tokens + len(joined) / 3.2) / 1000, 1)}k",
                            code=(joined[-2500:] if joined else "Модель размышляет..."),
                        )

                result = stream_chat(
                    prov,
                    mod,
                    conv,
                    temperature=float(cfg.get("temperature", 0.4)),
                    num_ctx=int(cfg.get("num_ctx", 4096)),
                    on_token=on_token,
                    cancel_token=cancel_token,
                    cfg=cfg,
                )
                raw_reply = result.get("content", "")
                total_tokens += int(result.get("tokens", 0))
                last_tps = float(result.get("tps", 0.0))
                event_bus.set_telemetry(tps=last_tps)

                if cancel_token.is_cancelled() or result.get("cancelled"):
                    partial = self._strip_tool_blocks(raw_reply)
                    final_text = (partial + "\n\n*(Выполнение остановлено пользователем)*").strip()
                    break

                if chat_only_mode:
                    final_text = self._strip_tool_blocks(raw_reply) or raw_reply.strip()
                    break

                call = self._parse_tool_call(raw_reply)
                if not call:
                    final_text = raw_reply.strip()
                    break

                if call["tool"] == "__invalid__":
                    conv.append({"role": "assistant", "content": raw_reply})
                    conv.append({"role": "user", "content": 'Ошибка формата <tool>. Верни валидный JSON: <tool>{"tool": "имя", "args": {...}}</tool>.'})
                    continue

                tool_name = call["tool"]
                tool_args = call["args"]
                event_bus.set_neural_state("TOOL", f"Выходной роутер -> {tool_name}", provider=prov, model=mod, tps=last_tps, tokens=total_tokens, tool=tool_name)
                preface = self._strip_tool_blocks(raw_reply)
                if preface:
                    event_bus.publish("chat_delta", {"session_id": session_id, "step": step_idx, "text": preface, "tps": last_tps})

                def run_sub(r: str, p: str) -> str:
                    return self._run_subagent(r, p, workspace, cfg, prov, mod, cancel_token)

                tool_res = execute_tool(
                    tool_name=tool_name,
                    args=tool_args,
                    workspace=workspace,
                    session_id=session_id,
                    mode=active_mode,
                    subagent_runner=run_sub,
                    cancel_token=cancel_token,
                    access_policy=policy,
                )
                tool_record = {
                    "tool": tool_name,
                    "args": tool_args,
                    "ok": tool_res.get("ok", False),
                    "output": str(tool_res.get("output", ""))[:4000],
                    "checkpoint": tool_res.get("checkpoint"),
                    "artifact": tool_res.get("artifact"),
                    "media_item": tool_res.get("media_item"),
                    "proc_id": tool_res.get("proc_id"),
                }
                collected_tools.append(tool_record)
                event_bus.publish("chat_tool", {"session_id": session_id, "tool_call": tool_record})

                if cancel_token.is_cancelled():
                    final_text = "*(Выполнение остановлено пользователем)*"
                    break

                conv.append({"role": "assistant", "content": raw_reply})
                conv.append({
                    "role": "user",
                    "content": f"Результат инструмента {tool_name}:\n{tool_res.get('output', '')[:12000]}\n\nПродолжай работу или дай финальный ответ пользователю без <tool>.",
                })
            else:
                final_text = "Достигнут лимит шагов агента. Промежуточные действия сохранены в списке инструментов."

            was_cancelled = cancel_token.is_cancelled()
            event_bus.update_process(
                think_proc_id,
                progress=100,
                status="DONE",
                desc="Остановлено пользователем" if was_cancelled else f"Завершено ({prov} / {mod})",
                tokens=f"{round(total_tokens / 1000, 1)}k",
                code=final_text[:3000] or "Готово",
            )
            event_bus.set_telemetry(tps=0.0)
            event_bus.set_neural_state("IDLE", "Веса готовы к запросу", provider=prov, model=mod, tps=0.0, tokens=total_tokens)
            saved = append_message(
                session_id,
                "assistant",
                final_text or "Готово.",
                tool_calls=collected_tools,
                meta={"provider": prov, "model": mod, "tokens": total_tokens, "tps": last_tps, "mode": active_mode, "access_level": policy.get("level"), "cancelled": was_cancelled},
            )
            event_bus.publish("chat_done", {"session_id": session_id, "message": saved})
        except Exception as exc:
            if think_proc_id:
                event_bus.update_process(think_proc_id, progress=100, status="ERROR", code=str(exc))
            event_bus.set_telemetry(tps=0.0)
            event_bus.set_neural_state("ERROR", f"Сбой весов: {str(exc)[:60]}")
            err_msg = f"Ошибка выполнения агента: {exc}"
            saved = append_message(session_id, "assistant", err_msg, meta={"error": True})
            event_bus.publish("chat_error", {"session_id": session_id, "error": str(exc), "message": saved})
        finally:
            with self._lock:
                self._active_runs.pop(session_id, None)


agent_engine = AgentEngine()
