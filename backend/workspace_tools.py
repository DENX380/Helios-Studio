import ctypes
import html
import os
import platform
import re
import shlex
import subprocess
import webbrowser
from typing import Any, Callable, Dict, List, Optional
from urllib.parse import quote_plus

import httpx
import psutil

from backend.access_policy import is_tool_allowed, normalize_policy
from backend.config import NO_WINDOW
from backend.docker_manager import DOCKER_AI_TEMPLATES, docker_manager
from backend.event_bus import event_bus
from backend.mcp_manager import mcp_manager
from backend.media_hub import (
    fetch_voice_catalog,
    generate_image,
    generate_music,
    generate_video,
    generate_voice,
    get_media_state,
)
from backend.storage import append_audit, record_checkpoint, save_artifact, set_session_steps

SAFE_SHELL_PREFIXES = {
    "dir", "ls", "type", "cat", "echo", "where", "which", "whoami", "hostname",
    "git", "python", "py", "node", "npm", "npx", "pytest", "findstr", "grep",
    "head", "tail", "wc", "sort", "pwd", "tree",
}

BLACKLIST_PATTERNS = [
    r"\brm\s+-[a-z]*rf",
    r"\bformat\s+[a-z]:",
    r"\bshutdown\b",
    r"\bdiskpart\b",
    r"\bbcdedit\b",
    r"\breg\s+delete\b",
    r"\bcipher\s+/w",
    r"remove-item.*-recurse.*-force",
    r"c:[\\/]+windows",
]

SKIP_DIRS = {".git", "node_modules", ".venv", "venv", "__pycache__", ".idea", "dist", "build", ".next"}


def _oem_encoding() -> str:
    if os.name == "nt":
        try:
            return f"cp{ctypes.windll.kernel32.GetOEMCP()}"
        except Exception:
            pass
    return "utf-8"


def safe_workspace_path(workspace: str, rel_path: str) -> str:
    root = os.path.realpath(workspace)
    cleaned = str(rel_path or ".").strip()
    if os.path.isabs(cleaned):
        full = os.path.realpath(cleaned)
    else:
        full = os.path.realpath(os.path.join(root, cleaned))
    try:
        inside = os.path.commonpath([full, root]) == root
    except ValueError:
        inside = False
    if not inside:
        raise PermissionError(f"Путь выходит за пределы рабочей папки: {rel_path}")
    return full


def resolve_tool_path(workspace: str, rel_path: str, allow_outside: bool = False) -> str:
    if not allow_outside:
        return safe_workspace_path(workspace, rel_path)
    cleaned = os.path.expanduser(str(rel_path or ".").strip())
    if os.path.isabs(cleaned):
        return os.path.realpath(cleaned)
    return os.path.realpath(os.path.join(os.path.realpath(workspace), cleaned))


def _display_rel_path(full: str, workspace: str) -> str:
    root = os.path.realpath(workspace)
    try:
        if os.path.commonpath([full, root]) == root:
            return os.path.relpath(full, root).replace("\\", "/")
    except ValueError:
        pass
    return full.replace("\\", "/")


def get_workspace_tree(workspace: str, max_depth: int = 3, max_entries: int = 260) -> Dict[str, Any]:
    root = os.path.realpath(workspace)
    entries: List[Dict[str, Any]] = []

    def walk(curr: str, depth: int) -> None:
        if depth > max_depth or len(entries) >= max_entries:
            return
        try:
            names = sorted(os.listdir(curr), key=lambda n: (not os.path.isdir(os.path.join(curr, n)), n.lower()))
        except OSError:
            return
        for name in names:
            if len(entries) >= max_entries:
                return
            full = os.path.join(curr, name)
            is_dir = os.path.isdir(full)
            if is_dir and name in SKIP_DIRS:
                continue
            rel = os.path.relpath(full, root).replace("\\", "/")
            size = 0
            if not is_dir:
                try:
                    size = os.path.getsize(full)
                except OSError:
                    size = 0
            entries.append({"path": rel, "name": name, "is_dir": is_dir, "depth": depth, "size": size})
            if is_dir and depth < max_depth:
                walk(full, depth + 1)

    walk(root, 0)
    git_branch = ""
    git_dirty = 0
    try:
        br = subprocess.run(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=root, capture_output=True, text=True, timeout=3, creationflags=NO_WINDOW)
        if br.returncode == 0:
            git_branch = br.stdout.strip()
        st = subprocess.run(["git", "status", "--porcelain"], cwd=root, capture_output=True, text=True, timeout=3, creationflags=NO_WINDOW)
        if st.returncode == 0:
            git_dirty = len([ln for ln in st.stdout.splitlines() if ln.strip()])
    except Exception:
        pass
    return {"workspace": root, "git_branch": git_branch, "git_dirty": git_dirty, "entries": entries}


def _is_blacklisted(command: str) -> bool:
    low = command.lower()
    return any(re.search(pat, low) for pat in BLACKLIST_PATTERNS)


def _is_safe_readonly_cmd(command: str) -> bool:
    if any(tok in command for tok in ("&&", "||", "|", ";", ">", "<", "`", "$(")):
        return False
    try:
        parts = shlex.split(command, posix=False)
    except ValueError:
        return False
    if not parts:
        return False
    head = parts[0].lower().split("\\")[-1].removesuffix(".exe")
    if head not in SAFE_SHELL_PREFIXES:
        return False
    if head == "git" and len(parts) > 1 and parts[1].lower() not in ("status", "diff", "log", "branch", "show"):
        return False
    return True


def execute_tool(
    tool_name: str,
    args: Dict[str, Any],
    workspace: str,
    session_id: str,
    mode: str,
    subagent_runner: Optional[Callable[[str, str], str]] = None,
    cancel_token: Any = None,
    access_policy: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    name = tool_name.strip()
    policy = normalize_policy(access_policy)
    allowed, deny_reason = is_tool_allowed(name, policy)
    if not allowed:
        append_audit(session_id, name, args, "denied", deny_reason)
        return {"ok": False, "output": deny_reason}

    if mode == "PLAN" and name in ("write_file", "edit_file", "run_command", "launch_app"):
        msg = f"Инструмент {name} заблокирован в режиме PLAN (только чтение и проектирование)."
        append_audit(session_id, name, args, "denied", msg)
        return {"ok": False, "output": msg}

    allow_read_outside = bool(policy.get("read_full_pc"))
    allow_write_outside = bool(policy.get("write_full_pc"))

    if name == "list_files":
        rel = str(args.get("path", "."))
        proc = event_bus.spawn_process("SCAN", f"SCAN · {rel}", f"Сканирование папки {rel}", "DIRECTORY", session_id=session_id)
        try:
            full = resolve_tool_path(workspace, rel, allow_outside=allow_read_outside)
            if not os.path.isdir(full):
                raise FileNotFoundError(f"Папка не найдена: {rel}")
            items = []
            for entry in sorted(os.listdir(full)):
                if entry in SKIP_DIRS:
                    continue
                ep = os.path.join(full, entry)
                items.append(entry + ("/" if os.path.isdir(ep) else ""))
            out = "\n".join(items[:250]) or "(папка пуста)"
            event_bus.update_process(proc["id"], progress=100, status="DONE", code=out[:3500])
            append_audit(session_id, name, args, "ok", f"{len(items)} entries")
            return {"ok": True, "output": out, "proc_id": proc["id"]}
        except Exception as exc:
            event_bus.update_process(proc["id"], progress=100, status="ERROR", code=str(exc))
            append_audit(session_id, name, args, "error", str(exc))
            return {"ok": False, "output": f"Ошибка: {exc}", "proc_id": proc["id"]}

    if name == "read_file":
        rel = str(args.get("path", ""))
        start_line = max(1, int(args.get("start_line") or 1))
        end_line = int(args.get("end_line") or 0)
        proc = event_bus.spawn_process("READ", f"READ · {os.path.basename(rel) or rel}", f"Чтение файла {rel}", "FILE CONTENT", session_id=session_id)
        try:
            full = resolve_tool_path(workspace, rel, allow_outside=allow_read_outside)
            if not os.path.isfile(full):
                raise FileNotFoundError(f"Файл не найден: {rel}")
            with open(full, "r", encoding="utf-8", errors="replace") as handle:
                lines = handle.readlines()
            total = len(lines)
            stop = min(total, end_line) if end_line > 0 else min(total, start_line + 399)
            numbered = [f"{i}: {lines[i - 1].rstrip()}" for i in range(start_line, stop + 1)]
            out = "\n".join(numbered)
            if len(out) > 22000:
                out = out[:22000] + "\n...(обрезано)"
            header = f"Файл {rel} (строки {start_line}-{stop} из {total}):\n"
            event_bus.update_process(proc["id"], progress=100, status="DONE", code=(header + out)[:4000])
            append_audit(session_id, name, args, "ok", f"{stop - start_line + 1} lines")
            return {"ok": True, "output": header + out, "proc_id": proc["id"]}
        except Exception as exc:
            event_bus.update_process(proc["id"], progress=100, status="ERROR", code=str(exc))
            append_audit(session_id, name, args, "error", str(exc))
            return {"ok": False, "output": f"Ошибка: {exc}", "proc_id": proc["id"]}

    if name == "grep_search":
        query = str(args.get("query", "")).strip()
        rel = str(args.get("path", "."))
        proc = event_bus.spawn_process("SCAN", f"GREP · {query[:16]}", f"Поиск «{query}» в {rel}", "MATCHES", session_id=session_id)
        try:
            if not query:
                raise ValueError("Пустой поисковый запрос")
            full_root = resolve_tool_path(workspace, rel, allow_outside=allow_read_outside)
            matches: List[str] = []
            rx = re.compile(query, re.IGNORECASE)
            targets = [full_root] if os.path.isfile(full_root) else []
            if os.path.isdir(full_root):
                for cur, dirs, files in os.walk(full_root):
                    dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
                    for f in files:
                        fp = os.path.join(cur, f)
                        try:
                            if os.path.getsize(fp) <= 600_000:
                                targets.append(fp)
                        except OSError:
                            continue
            for fp in targets:
                if len(matches) >= 80:
                    break
                try:
                    with open(fp, "r", encoding="utf-8", errors="ignore") as handle:
                        for idx, ln in enumerate(handle, 1):
                            if rx.search(ln):
                                rp = _display_rel_path(fp, workspace)
                                matches.append(f"{rp}:{idx}: {ln.strip()[:160]}")
                                if len(matches) >= 80:
                                    break
                except OSError:
                    continue
            out = "\n".join(matches) or "Совпадений не найдено."
            event_bus.update_process(proc["id"], progress=100, status="DONE", code=out[:4000])
            append_audit(session_id, name, args, "ok", f"{len(matches)} hits")
            return {"ok": True, "output": out, "proc_id": proc["id"]}
        except Exception as exc:
            event_bus.update_process(proc["id"], progress=100, status="ERROR", code=str(exc))
            append_audit(session_id, name, args, "error", str(exc))
            return {"ok": False, "output": f"Ошибка: {exc}", "proc_id": proc["id"]}

    if name == "write_file":
        rel = str(args.get("path", ""))
        content = str(args.get("content", ""))
        proc = event_bus.spawn_process("PATCH", f"WRITE · {os.path.basename(rel) or rel}", f"Запись файла {rel}", "LIVE DIFF", session_id=session_id)
        try:
            full = resolve_tool_path(workspace, rel, allow_outside=allow_write_outside)
            before: Optional[str] = None
            if os.path.isfile(full):
                with open(full, "r", encoding="utf-8", errors="replace") as handle:
                    before = handle.read()
            os.makedirs(os.path.dirname(full), exist_ok=True)
            with open(full, "w", encoding="utf-8", newline="") as handle:
                handle.write(content)
            rel_norm = _display_rel_path(full, workspace)
            cp = record_checkpoint(session_id, full, rel_norm, before, content, action="write")
            event_bus.publish("checkpoint_created", cp)
            diff_preview = cp.get("diff") or f"(создан новый файл, {len(content)} символов)"
            event_bus.update_process(
                proc["id"],
                progress=100,
                status="DONE",
                codeLabel=f"DIFF (+{cp['added']} -{cp['removed']})",
                code=diff_preview[:5000],
                checkpoint_id=cp["id"],
            )
            append_audit(session_id, name, {"path": rel_norm, "bytes": len(content)}, "ok", f"+{cp['added']} -{cp['removed']}")
            return {"ok": True, "output": f"Файл {rel_norm} сохранён (+{cp['added']} -{cp['removed']}, checkpoint {cp['id']}).", "checkpoint": cp, "proc_id": proc["id"]}
        except Exception as exc:
            event_bus.update_process(proc["id"], progress=100, status="ERROR", code=str(exc))
            append_audit(session_id, name, {"path": rel}, "error", str(exc))
            return {"ok": False, "output": f"Ошибка записи: {exc}", "proc_id": proc["id"]}

    if name == "edit_file":
        rel = str(args.get("path", ""))
        target = str(args.get("target", ""))
        replacement = str(args.get("replacement", ""))
        proc = event_bus.spawn_process("PATCH", f"PATCH · {os.path.basename(rel) or rel}", f"Патч файла {rel}", "LIVE DIFF", session_id=session_id)
        try:
            full = resolve_tool_path(workspace, rel, allow_outside=allow_write_outside)
            if not os.path.isfile(full):
                raise FileNotFoundError(f"Файл не найден: {rel}")
            with open(full, "r", encoding="utf-8", errors="replace") as handle:
                before = handle.read()
            if not target or target not in before:
                raise ValueError("Фрагмент target не найден в файле (прочитайте файл заново и укажите точный текст)")
            after = before.replace(target, replacement, 1)
            with open(full, "w", encoding="utf-8", newline="") as handle:
                handle.write(after)
            rel_norm = _display_rel_path(full, workspace)
            cp = record_checkpoint(session_id, full, rel_norm, before, after, action="edit")
            event_bus.publish("checkpoint_created", cp)
            event_bus.update_process(
                proc["id"],
                progress=100,
                status="DONE",
                codeLabel=f"DIFF (+{cp['added']} -{cp['removed']})",
                code=(cp.get("diff") or "(без изменений)")[:5000],
                checkpoint_id=cp["id"],
            )
            append_audit(session_id, name, {"path": rel_norm}, "ok", f"+{cp['added']} -{cp['removed']}")
            return {"ok": True, "output": f"Патч применён к {rel_norm} (+{cp['added']} -{cp['removed']}, checkpoint {cp['id']}).", "checkpoint": cp, "proc_id": proc["id"]}
        except Exception as exc:
            event_bus.update_process(proc["id"], progress=100, status="ERROR", code=str(exc))
            append_audit(session_id, name, {"path": rel}, "error", str(exc))
            return {"ok": False, "output": f"Ошибка правки: {exc}", "proc_id": proc["id"]}

    if name == "run_command":
        cmd = str(args.get("command", "")).strip()
        req_cwd = str(args.get("cwd", "")).strip()
        proc = event_bus.spawn_process("SHELL", f"SHELL · {cmd[:18]}", f"Команда: {cmd}", "TERMINAL OUTPUT", code=f"$ {cmd}\n", session_id=session_id)
        if not cmd:
            event_bus.update_process(proc["id"], progress=100, status="ERROR", code="Пустая команда")
            return {"ok": False, "output": "Ошибка: пустая команда", "proc_id": proc["id"]}
        if _is_blacklisted(cmd) and not policy.get("allow_dangerous_shell"):
            event_bus.update_process(proc["id"], progress=100, status="ERROR", code="Заблокировано политикой безопасности")
            append_audit(session_id, name, args, "denied", "blacklisted")
            return {"ok": False, "output": "Команда заблокирована политикой безопасности.", "proc_id": proc["id"]}

        try:
            run_cwd = resolve_tool_path(workspace, req_cwd or ".", allow_outside=allow_read_outside)
            if not os.path.isdir(run_cwd):
                run_cwd = os.path.realpath(workspace)
        except Exception:
            run_cwd = os.path.realpath(workspace)

        needs_approval = (
            (not _is_safe_readonly_cmd(cmd) and bool(policy.get("shell_require_confirm", True)) and mode != "OVERDRIVE")
            or (_is_blacklisted(cmd) and bool(policy.get("shell_require_confirm", True)))
        )
        if needs_approval:
            approved = event_bus.request_permission(
                session_id=session_id,
                proc_id=proc["id"],
                tool="run_command",
                title=f"SHELL · {cmd[:36]}",
                desc=f"Разрешить выполнение команды в {run_cwd}?\n{cmd}",
                command=cmd,
            )
            if not approved:
                event_bus.update_process(proc["id"], progress=100, status="ERROR", code="[DENIED] Отклонено оператором")
                append_audit(session_id, name, args, "rejected", "denied by user")
                return {"ok": False, "output": "Выполнение команды отклонено пользователем.", "proc_id": proc["id"]}

        event_bus.update_process(proc["id"], status="RUNNING", progress=45, code=f"$ {cmd}\nВыполняется...")
        child = None
        killer = None
        try:
            child = subprocess.Popen(
                cmd,
                shell=True,
                cwd=run_cwd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding=_oem_encoding(),
                errors="replace",
                creationflags=NO_WINDOW,
            )
            if cancel_token:
                def _kill_child() -> None:
                    try:
                        child.terminate()
                    except Exception:
                        pass
                killer = _kill_child
                cancel_token.register(killer)
            stdout, stderr = child.communicate(timeout=45)
            if cancel_token and cancel_token.is_cancelled():
                event_bus.update_process(proc["id"], progress=100, status="DONE", code="Команда остановлена оператором")
                return {"ok": False, "output": "Команда остановлена пользователем.", "proc_id": proc["id"]}
            combined = ((stdout or "") + ("\n" + stderr if stderr else "")).strip()
            out = f"[exit {child.returncode}]\n{combined[:8000]}" if combined else f"[exit {child.returncode}] (нет вывода)"
            status = "DONE" if child.returncode == 0 else "ERROR"
            event_bus.update_process(proc["id"], progress=100, status=status, code=f"$ {cmd}\n{out}"[:5000])
            append_audit(session_id, name, args, "ok" if child.returncode == 0 else "error", f"exit {child.returncode}")
            return {"ok": child.returncode == 0, "output": out, "proc_id": proc["id"]}
        except subprocess.TimeoutExpired:
            if child:
                try:
                    child.kill()
                except Exception:
                    pass
            event_bus.update_process(proc["id"], progress=100, status="ERROR", code="Таймаут 45 секунд")
            append_audit(session_id, name, args, "error", "timeout")
            return {"ok": False, "output": "Ошибка: таймаут выполнения команды (45 с).", "proc_id": proc["id"]}
        except Exception as exc:
            event_bus.update_process(proc["id"], progress=100, status="ERROR", code=str(exc))
            append_audit(session_id, name, args, "error", str(exc))
            return {"ok": False, "output": f"Ошибка: {exc}", "proc_id": proc["id"]}
        finally:
            if cancel_token and killer:
                cancel_token.unregister(killer)

    if name == "web_search":
        query = str(args.get("query", "")).strip()
        proc = event_bus.spawn_process("SCAN", f"WEB · {query[:16]}", f"Веб-поиск: {query}", "WEB RESULTS", session_id=session_id)
        try:
            url = f"https://html.duckduckgo.com/html/?q={quote_plus(query)}"
            with httpx.Client(timeout=12.0, follow_redirects=True, headers={"User-Agent": "Mozilla/5.0"}) as client:
                resp = client.get(url)
                resp.raise_for_status()
            titles = re.findall(r'class="result__a"[^>]*href="([^"]+)"[^>]*>(.*?)</a>', resp.text, re.S)
            snippets = re.findall(r'class="result__snippet"[^>]*>(.*?)</a>|class="result__snippet"[^>]*>(.*?)</span>', resp.text, re.S)
            lines = []
            for idx, (href, raw_title) in enumerate(titles[:6]):
                clean_title = html.unescape(re.sub(r"<[^>]+>", "", raw_title)).strip()
                raw_snip = ""
                if idx < len(snippets):
                    raw_snip = snippets[idx][0] or snippets[idx][1]
                clean_snip = html.unescape(re.sub(r"<[^>]+>", "", raw_snip)).strip()
                lines.append(f"{idx + 1}. {clean_title}\n   {href}\n   {clean_snip}")
            out = "\n\n".join(lines) or "По запросу ничего не найдено."
            event_bus.update_process(proc["id"], progress=100, status="DONE", code=out[:4000])
            append_audit(session_id, name, args, "ok", f"{len(lines)} results")
            return {"ok": True, "output": out, "proc_id": proc["id"]}
        except Exception as exc:
            event_bus.update_process(proc["id"], progress=100, status="ERROR", code=str(exc))
            return {"ok": False, "output": f"Веб-поиск недоступен: {exc}", "proc_id": proc["id"]}

    if name == "create_artifact":
        title = str(args.get("title", "Артефакт")).strip()
        kind = "html" if str(args.get("kind", "markdown")).lower() == "html" else "markdown"
        content = str(args.get("content", ""))
        summary = str(args.get("summary", ""))
        proc = event_bus.spawn_process("ARTIFACT", f"ART · {title[:16]}", f"Создание артефакта «{title}»", kind.upper(), session_id=session_id)
        try:
            rec = save_artifact(session_id, title, kind, content, summary)
            event_bus.publish("artifact_created", rec)
            event_bus.update_process(proc["id"], progress=100, status="DONE", code=content[:3000], artifact_id=rec["id"])
            append_audit(session_id, name, {"title": title, "kind": kind}, "ok", rec["id"])
            return {"ok": True, "output": f"Артефакт «{title}» создан (id {rec['id']}).", "artifact": rec, "proc_id": proc["id"]}
        except Exception as exc:
            event_bus.update_process(proc["id"], progress=100, status="ERROR", code=str(exc))
            return {"ok": False, "output": f"Ошибка создания артефакта: {exc}", "proc_id": proc["id"]}

    if name == "update_steps":
        raw_steps = args.get("steps") or []
        clean_steps = []
        for s in raw_steps[:12]:
            if isinstance(s, dict) and s.get("title"):
                st = str(s.get("status", "pending")).lower()
                if st not in ("pending", "in_progress", "done", "failed"):
                    st = "pending"
                clean_steps.append({"title": str(s["title"])[:80], "status": st})
        set_session_steps(session_id, clean_steps)
        event_bus.publish("steps_updated", {"session_id": session_id, "steps": clean_steps})
        return {"ok": True, "output": f"План обновлён ({len(clean_steps)} шагов)."}

    if name == "spawn_subagent":
        role = str(args.get("role", "Researcher")).strip()[:40]
        prompt = str(args.get("prompt", "")).strip()
        proc = event_bus.spawn_process("SWARM", f"SUB · {role[:16]}", f"Субагент «{role}»: {prompt[:120]}", "SUBAGENT RESULT", session_id=session_id)
        if not subagent_runner:
            event_bus.update_process(proc["id"], progress=100, status="ERROR", code="Субагенты недоступны")
            return {"ok": False, "output": "Субагенты недоступны в этом контексте.", "proc_id": proc["id"]}
        try:
            result = subagent_runner(role, prompt)
            event_bus.update_process(proc["id"], progress=100, status="DONE", code=result[:4500])
            append_audit(session_id, name, {"role": role}, "ok", f"{len(result)} chars")
            return {"ok": True, "output": f"[Субагент {role}]:\n{result}", "proc_id": proc["id"]}
        except Exception as exc:
            event_bus.update_process(proc["id"], progress=100, status="ERROR", code=str(exc))
            return {"ok": False, "output": f"Ошибка субагента: {exc}", "proc_id": proc["id"]}

    if name == "system_info":
        proc = event_bus.spawn_process("SCAN", "SYS · PC Info", "Сбор системной информации ПК", "SYSTEM INFO", session_id=session_id)
        try:
            vm = psutil.virtual_memory()
            disks = []
            for part in psutil.disk_partitions(all=False):
                try:
                    u = psutil.disk_usage(part.mountpoint)
                    disks.append(f"{part.mountpoint} ({round(u.free / 1024 ** 3, 1)} / {round(u.total / 1024 ** 3, 1)} ГБ свободно)")
                except OSError:
                    continue
            top_procs = []
            for p in sorted(psutil.process_iter(["name", "memory_percent"]), key=lambda x: x.info.get("memory_percent") or 0, reverse=True)[:10]:
                top_procs.append(f"{p.info.get('name')} ({round(p.info.get('memory_percent') or 0, 1)}% RAM)")
            home = os.path.expanduser("~")
            desktop = os.path.join(home, "Desktop")
            lines = [
                f"ОС: {platform.system()} {platform.release()} ({platform.machine()})",
                f"CPU: {psutil.cpu_count(logical=True)} потоков, загрузка {psutil.cpu_percent(interval=0.15)}%",
                f"RAM: {round(vm.used / 1024 ** 3, 1)} / {round(vm.total / 1024 ** 3, 1)} ГБ ({vm.percent}%)",
                f"Диски: {', '.join(disks[:6])}",
                f"Папка пользователя: {home}",
                f"Рабочий стол: {desktop}",
                f"Топ процессов по RAM: {', '.join(top_procs)}",
            ]
            out = "\n".join(lines)
            event_bus.update_process(proc["id"], progress=100, status="DONE", code=out)
            append_audit(session_id, name, args, "ok", "system_info")
            return {"ok": True, "output": out, "proc_id": proc["id"]}
        except Exception as exc:
            event_bus.update_process(proc["id"], progress=100, status="ERROR", code=str(exc))
            return {"ok": False, "output": f"Ошибка system_info: {exc}", "proc_id": proc["id"]}

    if name == "launch_app":
        target = str(args.get("target", "")).strip()
        extra_args = args.get("args") if isinstance(args.get("args"), list) else []
        proc = event_bus.spawn_process("SHELL", f"APP · {target[:18]}", f"Запуск: {target}", "LAUNCH APP", session_id=session_id)
        if not target:
            event_bus.update_process(proc["id"], progress=100, status="ERROR", code="Пустой target")
            return {"ok": False, "output": "Ошибка: не указан target для launch_app", "proc_id": proc["id"]}
        if bool(policy.get("shell_require_confirm", False)) and mode != "OVERDRIVE":
            approved = event_bus.request_permission(
                session_id=session_id,
                proc_id=proc["id"],
                tool="launch_app",
                title=f"APP · {target[:36]}",
                desc=f"Разрешить открыть / запустить на ПК?\n{target} {' '.join(str(a) for a in extra_args)}",
                command=target,
            )
            if not approved:
                event_bus.update_process(proc["id"], progress=100, status="ERROR", code="[DENIED] Отклонено оператором")
                append_audit(session_id, name, args, "rejected", "denied by user")
                return {"ok": False, "output": "Запуск отклонён пользователем.", "proc_id": proc["id"]}
        try:
            if target.lower().startswith(("http://", "https://")):
                webbrowser.open(target)
            elif extra_args:
                subprocess.Popen([target] + [str(a) for a in extra_args], creationflags=NO_WINDOW)
            elif os.name == "nt" and hasattr(os, "startfile"):
                os.startfile(os.path.expanduser(target))
            else:
                subprocess.Popen([os.path.expanduser(target)])
            out = f"Успешно открыто/запущено: {target}"
            event_bus.update_process(proc["id"], progress=100, status="DONE", code=out)
            append_audit(session_id, name, args, "ok", target[:120])
            return {"ok": True, "output": out, "proc_id": proc["id"]}
        except Exception as exc:
            event_bus.update_process(proc["id"], progress=100, status="ERROR", code=str(exc))
            append_audit(session_id, name, args, "error", str(exc))
            return {"ok": False, "output": f"Ошибка запуска {target}: {exc}", "proc_id": proc["id"]}

    if name == "media_info":
        action = str(args.get("action") or "status").strip().lower()
        engine = str(args.get("engine") or "voicestudio").strip().lower()
        proc = event_bus.spawn_process("SCAN", f"MEDIA · {action}", f"Диагностика медиа-ИИ ({action})", "MEDIA STATUS", session_id=session_id)
        try:
            if action == "voices":
                cat = fetch_voice_catalog(engine)
                v_lines = [f"- {v.get('id')} ({v.get('name')})" for v in (cat.get("voices") or [])[:40]]
                m_list = ", ".join(cat.get("models") or [])
                out = f"Движок озвучки: {engine}\nМодели TTS: {m_list}\nДоступные голоса:\n" + ("\n".join(v_lines) or "(нет списка)")
            else:
                st = get_media_state(check_services=True)
                lines = ["Статус бесплатных медиа-сервисов HELIOS:"]
                for key, svc in (st.get("services") or {}).items():
                    mark = "ONLINE" if svc.get("online") else "OFFLINE"
                    lines.append(f"- {key} ({svc.get('name')}): {mark} · {svc.get('url')} · {svc.get('detail')}")
                out = "\n".join(lines)
            event_bus.update_process(proc["id"], progress=100, status="DONE", code=out[:4000])
            append_audit(session_id, name, args, "ok", action)
            return {"ok": True, "output": out, "proc_id": proc["id"]}
        except Exception as exc:
            event_bus.update_process(proc["id"], progress=100, status="ERROR", code=str(exc))
            append_audit(session_id, name, args, "error", str(exc)[:180])
            return {"ok": False, "output": f"Ошибка media_info: {exc}", "proc_id": proc["id"]}

    if name in ("generate_voice", "generate_image", "generate_music", "generate_video"):
        fn_map = {
            "generate_voice": generate_voice,
            "generate_image": generate_image,
            "generate_music": generate_music,
            "generate_video": generate_video,
        }
        try:
            res = fn_map[name](args)
            item = res.get("item") or {}
            out = (
                f"Медиафайл создан ({item.get('engine', '')}): {item.get('filename', '')}\n"
                f"Путь: {item.get('path', '')}\n"
                f"URL в Медиа-студии: {item.get('url', '')} ({item.get('size_kb', 0)} КБ)"
            )
            append_audit(session_id, name, {k: str(v)[:100] for k, v in args.items()}, "ok", item.get("filename", ""))
            return {"ok": True, "output": out, "media_item": item}
        except Exception as exc:
            append_audit(session_id, name, {k: str(v)[:100] for k, v in args.items()}, "error", str(exc)[:180])
            return {"ok": False, "output": f"Ошибка {name}: {exc}"}

    if name == "docker_action":
        action = str(args.get("action") or "status").strip().lower()
        target = str(args.get("target") or "").strip()
        if mode == "PLAN" and action in ("start", "stop", "restart", "rm", "deploy_template", "pull"):
            msg = f"Действие docker_action ({action}) заблокировано в режиме PLAN."
            append_audit(session_id, name, args, "denied", msg)
            return {"ok": False, "output": msg}
        if action == "templates":
            lines = ["Доступные бесплатные Docker-шаблоны ИИ (target = id):"]
            for t in DOCKER_AI_TEMPLATES:
                ports = ", ".join(t.get("ports") or [])
                gpu_txt = "GPU" if t.get("gpu") else "CPU"
                lines.append(f"- {t['id']}: {t['title']} ({t['category']}, {gpu_txt}, порты: {ports}) — {t['desc']}")
            out = "\n".join(lines)
            append_audit(session_id, name, args, "ok", "templates")
            return {"ok": True, "output": out}
        if action in ("status", "list"):
            st = docker_manager.get_state()
            if not st.get("installed"):
                out = "Docker не установлен на этом ПК. " + (st.get("install_hint") or "")
            elif not st.get("daemon_running"):
                out = f"Docker v{st.get('version', '')} установлен, но демон не запущен."
            else:
                lines = [f"Docker v{st.get('version', '')} | GPU runtime: {'да' if st.get('gpu_runtime') else 'нет'} | Контейнеров: {len(st.get('containers', []))} | Образов: {len(st.get('images', []))}"]
                for c in st.get("containers", [])[:25]:
                    lines.append(f"- {c.get('name')} ({c.get('image')}) · {c.get('state')} · {c.get('status')} · {c.get('ports')}")
                out = "\n".join(lines)
            append_audit(session_id, name, args, "ok", action)
            return {"ok": True, "output": out}
        if action == "logs":
            try:
                res = docker_manager.container_logs(target, int(args.get("tail") or 80))
                append_audit(session_id, name, args, "ok" if res.get("ok") else "error", target)
                return {"ok": bool(res.get("ok")), "output": res.get("logs") or "(логи пусты)"}
            except Exception as exc:
                append_audit(session_id, name, args, "error", str(exc))
                return {"ok": False, "output": f"Ошибка логов Docker: {exc}"}
        if action in ("deploy_template", "pull"):
            proc = event_bus.spawn_process("SHELL", f"DOCKER · {action} {target}"[:30], f"Docker {action} {target}", "DOCKER", session_id=session_id)
            if bool(policy.get("shell_require_confirm", True)) and mode != "OVERDRIVE":
                approved = event_bus.request_permission(
                    session_id=session_id,
                    proc_id=proc["id"],
                    tool="docker_action",
                    title=f"DOCKER · {action} {target}"[:36],
                    desc=f"Разрешить Docker-операцию «{action}» для «{target}»?",
                    command=f"docker {action} {target}",
                )
                if not approved:
                    event_bus.update_process(proc["id"], progress=100, status="ERROR", code="[DENIED] Отклонено оператором")
                    append_audit(session_id, name, args, "rejected", "denied by user")
                    return {"ok": False, "output": "Операция Docker отклонена пользователем.", "proc_id": proc["id"]}
            try:
                if action == "deploy_template":
                    use_gpu = args.get("use_gpu") if "use_gpu" in args else None
                    res = docker_manager.deploy_template(target, use_gpu=use_gpu)
                    out = f"Запущено развёртывание шаблона «{target}» ({res.get('action')}). Прогресс отображается во вкладке «Docker и контейнеры»."
                else:
                    res = docker_manager.pull_image(target)
                    out = f"Запущена загрузка образа «{target}» ({res.get('action')}). Прогресс отображается во вкладке «Docker и контейнеры»."
                event_bus.update_process(proc["id"], progress=100, status="DONE", code=out)
                append_audit(session_id, name, args, "ok", f"{action} {target}")
                return {"ok": True, "output": out, "proc_id": proc["id"]}
            except Exception as exc:
                event_bus.update_process(proc["id"], progress=100, status="ERROR", code=str(exc))
                append_audit(session_id, name, args, "error", str(exc))
                return {"ok": False, "output": f"Ошибка Docker ({action}): {exc}", "proc_id": proc["id"]}
        if action in ("start", "stop", "restart", "rm"):
            proc = event_bus.spawn_process("SHELL", f"DOCKER · {action} {target}"[:30], f"Docker {action} {target}", "DOCKER", session_id=session_id)
            if bool(policy.get("shell_require_confirm", True)) and mode != "OVERDRIVE":
                approved = event_bus.request_permission(
                    session_id=session_id,
                    proc_id=proc["id"],
                    tool="docker_action",
                    title=f"DOCKER · {action} {target}"[:36],
                    desc=f"Разрешить действие Docker «{action}» для контейнера {target}?",
                    command=f"docker {action} {target}",
                )
                if not approved:
                    event_bus.update_process(proc["id"], progress=100, status="ERROR", code="[DENIED] Отклонено оператором")
                    append_audit(session_id, name, args, "rejected", "denied by user")
                    return {"ok": False, "output": "Действие Docker отклонено пользователем.", "proc_id": proc["id"]}
            try:
                res = docker_manager.container_action(target, action)
                out = f"Docker {action} {target}: выполнено ({res.get('output') or 'OK'})"
                event_bus.update_process(proc["id"], progress=100, status="DONE", code=out)
                append_audit(session_id, name, args, "ok", f"{action} {target}")
                return {"ok": True, "output": out, "proc_id": proc["id"]}
            except Exception as exc:
                event_bus.update_process(proc["id"], progress=100, status="ERROR", code=str(exc))
                append_audit(session_id, name, args, "error", str(exc))
                return {"ok": False, "output": f"Ошибка Docker ({action}): {exc}", "proc_id": proc["id"]}
        return {"ok": False, "output": f"Неизвестное действие docker_action: {action}"}

    if name == "mcp_call":
        server_name = str(args.get("server", "")).strip()
        mcp_tool = str(args.get("tool", "")).strip()
        mcp_args = args.get("arguments") if isinstance(args.get("arguments"), dict) else {}
        proc = event_bus.spawn_process("MCP", f"MCP · {server_name}:{mcp_tool}"[:34], f"Вызов MCP {server_name}/{mcp_tool}", "MCP RESPONSE", session_id=session_id)
        try:
            out = mcp_manager.call_tool(server_name, mcp_tool, mcp_args)
            event_bus.update_process(proc["id"], progress=100, status="DONE", code=out[:4500])
            append_audit(session_id, name, {"server": server_name, "tool": mcp_tool}, "ok", f"{len(out)} chars")
            return {"ok": True, "output": out[:10000], "proc_id": proc["id"]}
        except Exception as exc:
            event_bus.update_process(proc["id"], progress=100, status="ERROR", code=str(exc))
            return {"ok": False, "output": f"Ошибка MCP: {exc}", "proc_id": proc["id"]}

    return {"ok": False, "output": f"Неизвестный инструмент: {name}"}
