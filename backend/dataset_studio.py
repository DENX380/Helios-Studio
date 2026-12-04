import csv
import io
import json
import os
import re
import threading
import time
import uuid
from typing import Any, Dict, List, Optional

from backend.config import DATA_DIR, atomic_write_json, load_config, read_json
from backend.event_bus import event_bus
from backend.providers import CancelToken, stream_chat
from backend.storage import get_session, list_sessions

DATASETS_STUDIO_DIR = os.path.join(DATA_DIR, "datasets_studio")
DATASETS_INDEX_FILE = os.path.join(DATASETS_STUDIO_DIR, "index.json")

DATASET_PRESETS: List[Dict[str, str]] = [
    {
        "id": "python_dev",
        "title": "Python-разработчик",
        "style": "Практические задачи на Python, отладка, алгоритмы, FastAPI, тесты pytest, чистый код без воды.",
        "system": "Ты — сильный Python-инженер. Пиши чистый, рабочий и проверенный код с учётом краевых случаев.",
    },
    {
        "id": "ru_assistant",
        "title": "Русскоязычный ассистент",
        "style": "Чёткие, грамотные, структурированные ответы на русском языке по техническим, бытовым и аналитическим вопросам.",
        "system": "Ты — точный и полезный русскоязычный ИИ-ассистент. Отвечай ясно, структурированно и без лишней воды.",
    },
    {
        "id": "tool_agent",
        "title": "Агент с инструментами и JSON",
        "style": "Задачи на точное следование JSON-схемам, выбор инструментов и пошаговое планирование действий.",
        "system": "Ты — автономный агент. Строго соблюдай требуемый формат JSON и тегов инструментов.",
    },
    {
        "id": "domain_qa",
        "title": "База знаний / Свой текст (Doc-to-QA)",
        "style": "Вопросы и точные ответы, составленные строго по предоставленному тексту, документации или исходному коду.",
        "system": "Ты — эксперт по внутренней документации и кодовой базе проекта. Отвечай точно по фактам.",
    },
]

REFUSAL_MARKERS = (
    "как ии-модель",
    "как языковая модель",
    "я не могу выполнить",
    "as an ai language model",
    "i cannot fulfill this request",
    "у меня нет доступа к",
)


def _ensure_dir() -> None:
    os.makedirs(DATASETS_STUDIO_DIR, exist_ok=True)


def _ds_file(ds_id: str) -> str:
    clean = re.sub(r"[^a-zA-Z0-9_-]", "", ds_id or "")
    return os.path.join(DATASETS_STUDIO_DIR, f"{clean}.json")


def _ds_jsonl_path(ds_id: str) -> str:
    clean = re.sub(r"[^a-zA-Z0-9_-]", "", ds_id or "")
    return os.path.join(DATASETS_STUDIO_DIR, f"{clean}.jsonl")


def _norm_key(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", "", (text or "").lower())).strip()


def _extract_pairs_from_llm(raw_text: str) -> List[Dict[str, str]]:
    txt = re.sub(r"<think>[\s\S]*?</think>", "", raw_text or "", flags=re.IGNORECASE).strip()
    txt = re.sub(r"^```(?:json)?|```$", "", txt, flags=re.MULTILINE).strip()

    def _collect(obj: Any) -> List[Dict[str, str]]:
        out: List[Dict[str, str]] = []
        arr = obj if isinstance(obj, list) else (
            next((v for v in obj.values() if isinstance(v, list)), [obj]) if isinstance(obj, dict) else []
        )
        for it in arr:
            if not isinstance(it, dict):
                continue
            low = {str(k).lower().strip(): v for k, v in it.items()}
            instr = ""
            for k in ("instruction", "question", "prompt", "user", "q"):
                if isinstance(low.get(k), str) and low[k].strip():
                    instr = low[k].strip()
                    break
            extra_in = str(low.get("input") or "").strip()
            if extra_in and extra_in not in instr:
                instr = f"{instr}\n\n{extra_in}" if instr else extra_in
            resp = ""
            for k in ("response", "output", "answer", "assistant", "completion", "a"):
                if isinstance(low.get(k), str) and low[k].strip():
                    resp = low[k].strip()
                    break
            if len(instr) >= 6 and len(resp) >= 12:
                out.append({"instruction": instr, "response": resp})
        return out

    try:
        parsed = json.loads(txt)
        res = _collect(parsed)
        if res:
            return res
    except Exception:
        pass

    m = re.search(r"\[[\s\S]*\]", txt)
    if m:
        try:
            res = _collect(json.loads(m.group(0)))
            if res:
                return res
        except Exception:
            pass

    items: List[Dict[str, str]] = []
    for chunk in re.findall(r"\{[^{}]+\}", txt, flags=re.DOTALL):
        try:
            items.extend(_collect(json.loads(chunk)))
        except Exception:
            continue
    return items


def compute_dataset_stats(items: List[Dict[str, Any]]) -> Dict[str, Any]:
    total = len(items)
    if not total:
        return {
            "count": 0,
            "avg_prompt_tokens": 0,
            "avg_response_tokens": 0,
            "total_tokens_est": 0,
            "duplicates": 0,
            "short_count": 0,
            "ru_pct": 0,
            "code_pct": 0,
            "quality_score": 0,
        }
    seen = set()
    dups = 0
    shorts = 0
    ru_hits = 0
    code_hits = 0
    p_chars = 0
    r_chars = 0
    for it in items:
        ins = str(it.get("instruction") or "")
        rsp = str(it.get("response") or "")
        p_chars += len(ins)
        r_chars += len(rsp)
        nk = _norm_key(ins)
        if nk in seen:
            dups += 1
        else:
            seen.add(nk)
        if len(rsp.strip()) < 25:
            shorts += 1
        if re.search(r"[а-яА-ЯёЁ]", ins + rsp):
            ru_hits += 1
        if "```" in rsp or "def " in rsp or "class " in rsp or "SELECT " in rsp:
            code_hits += 1

    avg_p = int(round((p_chars / total) / 3.5))
    avg_r = int(round((r_chars / total) / 3.5))
    total_tok = int(round((p_chars + r_chars) / 3.5))
    dup_ratio = dups / total
    short_ratio = shorts / total
    size_bonus = min(1.0, total / 40.0)
    quality = int(max(0, min(100, round((1.0 - dup_ratio * 0.7 - short_ratio * 0.5) * 75 + size_bonus * 25))))
    return {
        "count": total,
        "avg_prompt_tokens": avg_p,
        "avg_response_tokens": avg_r,
        "total_tokens_est": total_tok,
        "duplicates": dups,
        "short_count": shorts,
        "ru_pct": int(round(ru_hits / total * 100)),
        "code_pct": int(round(code_hits / total * 100)),
        "quality_score": quality,
    }


class DatasetStudio:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._gen_token: Optional[CancelToken] = None
        self._gen_state: Dict[str, Any] = {
            "running": False,
            "dataset_id": "",
            "progress": 0,
            "generated": 0,
            "target": 0,
            "status": "Ожидание",
            "log": [],
            "error": None,
        }

    def _load_index(self) -> List[Dict[str, Any]]:
        _ensure_dir()
        idx = read_json(DATASETS_INDEX_FILE, [])
        return idx if isinstance(idx, list) else []

    def _save_index(self, idx: List[Dict[str, Any]]) -> None:
        _ensure_dir()
        atomic_write_json(DATASETS_INDEX_FILE, idx)

    def _sync_jsonl(self, ds: Dict[str, Any]) -> str:
        path = _ds_jsonl_path(ds["id"])
        sys_p = str(ds.get("system_prompt") or "").strip()
        with open(path, "w", encoding="utf-8", newline="\n") as fh:
            for it in ds.get("items") or []:
                rec: Dict[str, Any] = {
                    "instruction": str(it.get("instruction") or "").strip(),
                    "response": str(it.get("response") or "").strip(),
                }
                if sys_p:
                    rec["system"] = sys_p
                if rec["instruction"] and rec["response"]:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return path

    def list_datasets(self) -> List[Dict[str, Any]]:
        with self._lock:
            out = []
            for meta in self._load_index():
                ds = read_json(_ds_file(meta["id"]), None)
                if not isinstance(ds, dict):
                    continue
                stats = compute_dataset_stats(ds.get("items") or [])
                out.append({
                    "id": ds["id"],
                    "name": ds.get("name", "Без названия"),
                    "topic": ds.get("topic", ""),
                    "system_prompt": ds.get("system_prompt", ""),
                    "created_at": ds.get("created_at", 0),
                    "updated_at": ds.get("updated_at", 0),
                    "jsonl_path": _ds_jsonl_path(ds["id"]),
                    "stats": stats,
                })
            out.sort(key=lambda x: x.get("updated_at", 0), reverse=True)
            return out

    def get_dataset(self, ds_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            ds = read_json(_ds_file(ds_id), None)
            if not isinstance(ds, dict):
                return None
            ds["stats"] = compute_dataset_stats(ds.get("items") or [])
            ds["jsonl_path"] = _ds_jsonl_path(ds["id"])
            return ds

    def _save_dataset(self, ds: Dict[str, Any]) -> Dict[str, Any]:
        ds["updated_at"] = time.time()
        atomic_write_json(_ds_file(ds["id"]), ds)
        self._sync_jsonl(ds)
        idx = self._load_index()
        if not any(m.get("id") == ds["id"] for m in idx):
            idx.insert(0, {"id": ds["id"], "name": ds["name"], "created_at": ds.get("created_at", time.time())})
        else:
            for m in idx:
                if m.get("id") == ds["id"]:
                    m["name"] = ds["name"]
        self._save_index(idx)
        return self.get_dataset(ds["id"]) or ds

    def create_dataset(self, name: str, topic: str = "", system_prompt: str = "") -> Dict[str, Any]:
        clean_name = (name or "").strip()[:80] or f"Датасет {time.strftime('%d.%m %H:%M')}"
        with self._lock:
            ds_id = "ds_" + uuid.uuid4().hex[:8]
            now = time.time()
            ds = {
                "id": ds_id,
                "name": clean_name,
                "topic": (topic or "").strip()[:300],
                "system_prompt": (system_prompt or "").strip()[:1500],
                "items": [],
                "created_at": now,
                "updated_at": now,
            }
            return self._save_dataset(ds)

    def delete_dataset(self, ds_id: str) -> bool:
        with self._lock:
            idx = [m for m in self._load_index() if m.get("id") != ds_id]
            self._save_index(idx)
            removed = False
            for fp in (_ds_file(ds_id), _ds_jsonl_path(ds_id)):
                if os.path.isfile(fp):
                    try:
                        os.remove(fp)
                        removed = True
                    except OSError:
                        pass
            return removed

    def add_or_update_item(self, ds_id: str, instruction: str, response: str, item_id: Optional[str] = None, source: str = "manual") -> Dict[str, Any]:
        ins = (instruction or "").strip()
        rsp = (response or "").strip()
        if not ins or not rsp:
            raise ValueError("Заполните вопрос (instruction) и ответ (response)")
        with self._lock:
            ds = read_json(_ds_file(ds_id), None)
            if not isinstance(ds, dict):
                raise ValueError("Датасет не найден")
            items = ds.setdefault("items", [])
            if item_id:
                for it in items:
                    if it.get("id") == item_id:
                        it["instruction"] = ins
                        it["response"] = rsp
                        return self._save_dataset(ds)
            items.insert(0, {
                "id": "ex_" + uuid.uuid4().hex[:8],
                "instruction": ins,
                "response": rsp,
                "source": source,
                "ts": time.time(),
            })
            return self._save_dataset(ds)

    def delete_item(self, ds_id: str, item_id: str) -> Dict[str, Any]:
        with self._lock:
            ds = read_json(_ds_file(ds_id), None)
            if not isinstance(ds, dict):
                raise ValueError("Датасет не найден")
            ds["items"] = [it for it in (ds.get("items") or []) if it.get("id") != item_id]
            return self._save_dataset(ds)

    def clean_dataset(self, ds_id: str, min_response_len: int = 20) -> Dict[str, Any]:
        with self._lock:
            ds = read_json(_ds_file(ds_id), None)
            if not isinstance(ds, dict):
                raise ValueError("Датасет не найден")
            seen = set()
            kept = []
            removed = 0
            for it in ds.get("items") or []:
                ins = str(it.get("instruction") or "").strip()
                rsp = str(it.get("response") or "").strip()
                low_rsp = rsp.lower()
                nk = _norm_key(ins)
                if not ins or len(rsp) < min_response_len or nk in seen or any(m in low_rsp for m in REFUSAL_MARKERS):
                    removed += 1
                    continue
                seen.add(nk)
                kept.append(it)
            ds["items"] = kept
            saved = self._save_dataset(ds)
            return {"dataset": saved, "removed": removed, "kept": len(kept)}

    def import_from_chats(self, ds_id: str, session_ids: Optional[List[str]] = None) -> Dict[str, Any]:
        with self._lock:
            ds = read_json(_ds_file(ds_id), None)
            if not isinstance(ds, dict):
                raise ValueError("Датасет не найден")
            targets = session_ids or [s["id"] for s in list_sessions()]
            seen = {_norm_key(it.get("instruction", "")) for it in (ds.get("items") or [])}
            added = 0
            for sid in targets:
                sess = get_session(sid)
                if not sess:
                    continue
                msgs = sess.get("messages") or []
                last_user = None
                for m in msgs:
                    role = m.get("role")
                    txt = str(m.get("content") or "").strip()
                    if role == "user" and txt and not txt.startswith("/"):
                        last_user = txt
                    elif role == "assistant" and last_user and len(txt) >= 25:
                        low_t = txt.lower()
                        if not (m.get("meta") or {}).get("error") and not any(mk in low_t for mk in REFUSAL_MARKERS):
                            nk = _norm_key(last_user)
                            if nk not in seen:
                                seen.add(nk)
                                ds.setdefault("items", []).insert(0, {
                                    "id": "ex_" + uuid.uuid4().hex[:8],
                                    "instruction": last_user,
                                    "response": txt,
                                    "source": "chat",
                                    "ts": time.time(),
                                })
                                added += 1
                        last_user = None
            saved = self._save_dataset(ds)
            return {"dataset": saved, "added": added}

    def import_raw_file(self, ds_id: str, filename: str, raw_bytes: bytes) -> Dict[str, Any]:
        text = raw_bytes.decode("utf-8", errors="replace")
        ext = os.path.splitext(filename or "")[1].lower()
        parsed_pairs: List[Dict[str, str]] = []
        if ext == ".csv":
            reader = csv.DictReader(io.StringIO(text))
            for row in reader:
                parsed_pairs.extend(_extract_pairs_from_llm(json.dumps(row, ensure_ascii=False)))
        elif ext == ".json":
            parsed_pairs.extend(_extract_pairs_from_llm(text))
        else:
            for ln in text.splitlines():
                ln = ln.strip()
                if not ln:
                    continue
                try:
                    obj = json.loads(ln)
                    if isinstance(obj, dict) and isinstance(obj.get("messages"), list):
                        u_msg = next((m.get("content") for m in obj["messages"] if m.get("role") == "user"), "")
                        a_msg = next((m.get("content") for m in obj["messages"] if m.get("role") == "assistant"), "")
                        if u_msg and a_msg:
                            parsed_pairs.append({"instruction": str(u_msg).strip(), "response": str(a_msg).strip()})
                            continue
                    parsed_pairs.extend(_extract_pairs_from_llm(ln))
                except Exception:
                    continue

        with self._lock:
            ds = read_json(_ds_file(ds_id), None)
            if not isinstance(ds, dict):
                raise ValueError("Датасет не найден")
            seen = {_norm_key(it.get("instruction", "")) for it in (ds.get("items") or [])}
            added = 0
            for p in parsed_pairs:
                nk = _norm_key(p["instruction"])
                if nk not in seen:
                    seen.add(nk)
                    ds.setdefault("items", []).append({
                        "id": "ex_" + uuid.uuid4().hex[:8],
                        "instruction": p["instruction"],
                        "response": p["response"],
                        "source": "file",
                        "ts": time.time(),
                    })
                    added += 1
            saved = self._save_dataset(ds)
            return {"dataset": saved, "added": added}

    def export_calibration_text(self, ds_id: str) -> str:
        ds = self.get_dataset(ds_id)
        if not ds:
            raise ValueError("Датасет не найден")
        blocks = []
        for it in (ds.get("items") or [])[:400]:
            blocks.append(f"### Задача:\n{it.get('instruction', '')}\n\n### Ответ:\n{it.get('response', '')}\n")
        return "\n".join(blocks).strip()

    def get_jsonl_bytes(self, ds_id: str) -> tuple[str, bytes]:
        ds = self.get_dataset(ds_id)
        if not ds:
            raise ValueError("Датасет не найден")
        path = self._sync_jsonl(ds)
        with open(path, "rb") as fh:
            data = fh.read()
        fname = re.sub(r"[^a-zA-Z0-9._-]+", "_", ds.get("name") or ds_id) + ".jsonl"
        return fname, data

    def get_gen_state(self) -> Dict[str, Any]:
        with self._lock:
            snap = dict(self._gen_state)
            snap["log"] = list(self._gen_state.get("log", []))
            return snap

    def stop_generation(self) -> Dict[str, Any]:
        with self._lock:
            if self._gen_token:
                self._gen_token.cancel()
            return {"ok": True}

    def start_synthetic_generation(self, params: Dict[str, Any]) -> Dict[str, Any]:
        ds_id = str(params.get("dataset_id") or "").strip()
        ds = self.get_dataset(ds_id)
        if not ds:
            raise ValueError("Сначала создайте или выберите датасет")
        cfg = load_config()
        provider = str(params.get("provider") or cfg.get("provider") or "ollama").strip().lower()
        model = str(params.get("model") or cfg.get("model") or "").strip()
        if not model:
            raise ValueError("Выберите модель-учителя для генерации примеров")
        topic = str(params.get("topic") or ds.get("topic") or "").strip()
        source_text = str(params.get("source_text") or "").strip()
        if not topic and not source_text:
            raise ValueError("Укажите тему генерации или вставьте исходный текст/код")
        count = max(3, min(120, int(params.get("count") or 15)))
        lang = str(params.get("lang") or "ru").strip().lower()
        style = str(params.get("style") or "").strip()

        with self._lock:
            if self._gen_state["running"]:
                raise RuntimeError("Генерация датасета уже выполняется")
            self._gen_token = CancelToken()
            self._gen_state = {
                "running": True,
                "dataset_id": ds_id,
                "progress": 5,
                "generated": 0,
                "target": count,
                "status": f"Запуск учителя {model}...",
                "log": [f"Учитель: {provider}/{model} · цель: {count} примеров"],
                "error": None,
            }

        event_bus.spawn_process("TRAIN", f"DATA · {model[:14]}", f"Генерация датасета ({count} примеров)", "DATASET STUDIO", progress=10, proc_id="dataset_studio_job")
        threading.Thread(
            target=self._gen_worker,
            args=(ds_id, provider, model, topic, source_text, count, lang, style, self._gen_token),
            daemon=True,
        ).start()
        return {"ok": True, "dataset_id": ds_id}

    def _gen_worker(
        self,
        ds_id: str,
        provider: str,
        model: str,
        topic: str,
        source_text: str,
        count: int,
        lang: str,
        style: str,
        token: CancelToken,
    ) -> None:
        cfg = load_config()
        batch_size = 5
        generated = 0
        attempts = 0
        max_attempts = max(4, (count // batch_size + 3) * 2)
        lang_hint = "на русском языке" if lang == "ru" else "in English"

        chunks = [source_text[i:i + 2600] for i in range(0, len(source_text), 2600)] if source_text else [""]

        try:
            while generated < count and attempts < max_attempts and not token.is_cancelled():
                attempts += 1
                need = min(batch_size, count - generated)
                chunk = chunks[(attempts - 1) % len(chunks)]

                with self._lock:
                    cur_ds = read_json(_ds_file(ds_id), {})
                    existing_qs = [str(it.get("instruction", ""))[:90] for it in (cur_ds.get("items") or [])[:12]]

                avoid_txt = ("\nНе повторяй эти уже созданные вопросы:\n- " + "\n- ".join(existing_qs)) if existing_qs else ""
                src_block = f"\n\nОпирайся строго на этот исходный материал (документ/код):\n\"\"\"\n{chunk}\n\"\"\"" if chunk else ""

                sys_msg = (
                    f"Ты — генератор высококачественных обучающих датасетов для QLoRA {lang_hint}. "
                    "Возвращай ТОЛЬКО валидный JSON-массив объектов формата "
                    '[{"instruction": "разнообразный реальный вопрос/задача", "response": "подробный, точный, образцовый ответ"}]. '
                    "Никакого текста вне JSON."
                )
                usr_msg = (
                    f"Сгенерируй ровно {need} разнообразных обучающих пар {lang_hint}.\n"
                    f"Тема: {topic or 'по исходному материалу'}\n"
                    f"Стиль и требования: {style or 'высокая точность, практические примеры, без воды'}."
                    f"{src_block}{avoid_txt}"
                )

                with self._lock:
                    self._gen_state["status"] = f"Батч {attempts}: генерация {need} примеров ({generated}/{count})..."
                    self._gen_state["log"].append(f"[Батч {attempts}] Запрос {need} примеров у {model}...")
                    self._gen_state["log"] = self._gen_state["log"][-50:]

                res = stream_chat(
                    provider,
                    model,
                    [{"role": "system", "content": sys_msg}, {"role": "user", "content": usr_msg}],
                    temperature=0.75,
                    num_ctx=max(4096, int(cfg.get("num_ctx", 4096))),
                    cancel_token=token,
                    cfg=cfg,
                )
                if token.is_cancelled():
                    break

                pairs = _extract_pairs_from_llm(res.get("content", ""))
                batch_added = 0
                with self._lock:
                    ds = read_json(_ds_file(ds_id), None)
                    if not isinstance(ds, dict):
                        break
                    seen = {_norm_key(it.get("instruction", "")) for it in (ds.get("items") or [])}
                    for p in pairs:
                        if generated >= count:
                            break
                        nk = _norm_key(p["instruction"])
                        if nk in seen or any(mk in p["response"].lower() for mk in REFUSAL_MARKERS):
                            continue
                        seen.add(nk)
                        ds.setdefault("items", []).insert(0, {
                            "id": "ex_" + uuid.uuid4().hex[:8],
                            "instruction": p["instruction"],
                            "response": p["response"],
                            "source": f"ai:{model}",
                            "ts": time.time(),
                        })
                        generated += 1
                        batch_added += 1
                    self._save_dataset(ds)
                    pct = min(98, int(round(generated / max(1, count) * 100)))
                    self._gen_state["generated"] = generated
                    self._gen_state["progress"] = pct
                    self._gen_state["log"].append(f"[Батч {attempts}] Добавлено +{batch_added} (всего {generated}/{count})")
                    self._gen_state["log"] = self._gen_state["log"][-50:]
                event_bus.update_process("dataset_studio_job", progress=pct, desc=f"Сгенерировано {generated}/{count}")

            stopped = token.is_cancelled()
            final_msg = f"Остановлено ({generated}/{count})" if stopped else f"Готово: добавлено {generated} примеров"
            with self._lock:
                self._gen_state["running"] = False
                self._gen_state["progress"] = 100 if not stopped else self._gen_state["progress"]
                self._gen_state["status"] = final_msg
            event_bus.update_process("dataset_studio_job", progress=100, status="DONE", desc=final_msg)
        except Exception as exc:
            with self._lock:
                self._gen_state["running"] = False
                self._gen_state["status"] = f"Ошибка: {exc}"
                self._gen_state["error"] = str(exc)
                self._gen_state["log"].append(f"[ERROR] {exc}")
            event_bus.update_process("dataset_studio_job", progress=100, status="ERROR", desc=str(exc)[:120])


dataset_studio = DatasetStudio()
