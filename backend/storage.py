import difflib
import json
import os
import threading
import time
import uuid
from typing import Any, Dict, List, Optional

from backend.config import (
    ARTIFACTS_DIR,
    AUDIT_FILE,
    RULES_DIR,
    SESSIONS_DIR,
    SKILLS_DIR,
    SNAPSHOTS_DIR,
    atomic_write_json,
    ensure_dirs,
    now_ts,
    read_json,
)

_store_lock = threading.RLock()


def _session_path(session_id: str) -> str:
    safe_id = "".join(c for c in session_id if c.isalnum() or c in ("-", "_"))
    return os.path.join(SESSIONS_DIR, f"{safe_id}.json")


def list_sessions() -> List[Dict[str, Any]]:
    ensure_dirs()
    out = []
    with _store_lock:
        for fname in os.listdir(SESSIONS_DIR):
            if not fname.endswith(".json"):
                continue
            data = read_json(os.path.join(SESSIONS_DIR, fname))
            if isinstance(data, dict) and data.get("id"):
                out.append({
                    "id": data["id"],
                    "title": data.get("title", "Новая сессия"),
                    "workspace": data.get("workspace", ""),
                    "created_at": data.get("created_at", 0),
                    "updated_at": data.get("updated_at", 0),
                    "message_count": len(data.get("messages", [])),
                })
    return sorted(out, key=lambda x: x.get("updated_at", 0), reverse=True)


def create_session(title: str = "Новая сессия", workspace: str = "") -> Dict[str, Any]:
    ensure_dirs()
    sid = "sess_" + uuid.uuid4().hex[:8]
    ts = now_ts()
    session = {
        "id": sid,
        "title": title[:80],
        "workspace": workspace,
        "created_at": ts,
        "updated_at": ts,
        "summary": "",
        "messages": [],
        "steps": [],
        "checkpoints": [],
        "artifacts": [],
    }
    with _store_lock:
        atomic_write_json(_session_path(sid), session)
    return session


def get_session(session_id: str) -> Optional[Dict[str, Any]]:
    ensure_dirs()
    with _store_lock:
        return read_json(_session_path(session_id))


def get_or_create_session(session_id: Optional[str], workspace: str = "") -> Dict[str, Any]:
    if session_id:
        existing = get_session(session_id)
        if existing:
            return existing
    existing_list = list_sessions()
    if existing_list and not session_id:
        loaded = get_session(existing_list[0]["id"])
        if loaded:
            return loaded
    return create_session("Основная сессия", workspace)


def save_session(session: Dict[str, Any]) -> Dict[str, Any]:
    ensure_dirs()
    session["updated_at"] = now_ts()
    with _store_lock:
        atomic_write_json(_session_path(session["id"]), session)
    return session


def delete_session(session_id: str) -> bool:
    path = _session_path(session_id)
    with _store_lock:
        if os.path.isfile(path):
            os.remove(path)
            return True
    return False


def append_message(session_id: str, role: str, content: str, tool_calls: Optional[List[Dict[str, Any]]] = None, meta: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    with _store_lock:
        session = get_session(session_id)
        if not session:
            session = create_session("Сессия")
            session["id"] = session_id
        msg = {
            "id": "msg_" + uuid.uuid4().hex[:8],
            "role": role,
            "content": content,
            "tool_calls": tool_calls or [],
            "meta": meta or {},
            "ts": now_ts(),
        }
        session["messages"].append(msg)
        if role == "user" and len(session["messages"]) == 1:
            session["title"] = content.strip().splitlines()[0][:52] or "Новая сессия"
        save_session(session)
        return msg


def set_session_steps(session_id: str, steps: List[Dict[str, str]]) -> List[Dict[str, str]]:
    with _store_lock:
        session = get_session(session_id)
        if not session:
            return steps
        session["steps"] = steps
        save_session(session)
        return steps


def record_checkpoint(
    session_id: str,
    abs_path: str,
    rel_path: str,
    before_text: Optional[str],
    after_text: str,
    action: str = "edit",
) -> Dict[str, Any]:
    ensure_dirs()
    cp_id = "cp_" + uuid.uuid4().hex[:8]
    before_lines = (before_text or "").splitlines(keepends=True)
    after_lines = after_text.splitlines(keepends=True)
    diff_lines = list(
        difflib.unified_diff(
            before_lines,
            after_lines,
            fromfile=f"a/{rel_path}",
            tofile=f"b/{rel_path}",
            n=3,
        )
    )
    added = sum(1 for ln in diff_lines if ln.startswith("+") and not ln.startswith("+++"))
    removed = sum(1 for ln in diff_lines if ln.startswith("-") and not ln.startswith("---"))
    diff_text = "".join(diff_lines)

    snap_payload = {
        "id": cp_id,
        "session_id": session_id,
        "abs_path": abs_path,
        "rel_path": rel_path,
        "action": action,
        "existed_before": before_text is not None,
        "before_text": before_text,
        "after_text": after_text,
        "diff": diff_text,
        "added": added,
        "removed": removed,
        "rolled_back": False,
        "ts": now_ts(),
    }
    snap_file = os.path.join(SNAPSHOTS_DIR, f"{cp_id}.json")
    with _store_lock:
        atomic_write_json(snap_file, snap_payload)
        session = get_session(session_id)
        if session is not None:
            meta = {k: v for k, v in snap_payload.items() if k not in ("before_text", "after_text")}
            session.setdefault("checkpoints", []).append(meta)
            save_session(session)
    return {k: v for k, v in snap_payload.items() if k not in ("before_text", "after_text")}


def rollback_checkpoint(cp_id: str) -> Dict[str, Any]:
    snap_file = os.path.join(SNAPSHOTS_DIR, f"{cp_id}.json")
    with _store_lock:
        snap = read_json(snap_file)
        if not snap:
            raise FileNotFoundError(f"Чекпоинт {cp_id} не найден")
        abs_path = snap["abs_path"]
        if snap.get("existed_before"):
            os.makedirs(os.path.dirname(abs_path), exist_ok=True)
            with open(abs_path, "w", encoding="utf-8", newline="") as handle:
                handle.write(snap.get("before_text") or "")
        else:
            if os.path.isfile(abs_path):
                os.remove(abs_path)
        snap["rolled_back"] = True
        atomic_write_json(snap_file, snap)
        session = get_session(snap["session_id"])
        if session:
            for item in session.get("checkpoints", []):
                if item.get("id") == cp_id:
                    item["rolled_back"] = True
            save_session(session)
        return {"ok": True, "id": cp_id, "rel_path": snap["rel_path"], "restored": snap.get("existed_before")}


def save_artifact(session_id: str, title: str, kind: str, content: str, summary: str = "") -> Dict[str, Any]:
    ensure_dirs()
    art_id = "art_" + uuid.uuid4().hex[:8]
    ext = ".html" if kind == "html" else ".md"
    filename = f"{art_id}{ext}"
    full_path = os.path.join(ARTIFACTS_DIR, filename)
    with open(full_path, "w", encoding="utf-8", newline="") as handle:
        handle.write(content)
    record = {
        "id": art_id,
        "session_id": session_id,
        "title": title[:90],
        "kind": kind,
        "summary": summary[:300],
        "filename": filename,
        "path": full_path,
        "ts": now_ts(),
    }
    with _store_lock:
        session = get_session(session_id)
        if session is not None:
            session.setdefault("artifacts", []).append(record)
            save_session(session)
    return record


def read_artifact(art_id: str) -> Optional[Dict[str, Any]]:
    ensure_dirs()
    for ext, kind in ((".html", "html"), (".md", "markdown")):
        path = os.path.join(ARTIFACTS_DIR, f"{art_id}{ext}")
        if os.path.isfile(path):
            with open(path, "r", encoding="utf-8", errors="replace") as handle:
                return {"id": art_id, "kind": kind, "path": path, "content": handle.read()}
    return None


def _list_custom_docs(directory: str) -> List[Dict[str, Any]]:
    ensure_dirs()
    items = []
    for fname in sorted(os.listdir(directory)):
        if not fname.endswith(".json"):
            continue
        data = read_json(os.path.join(directory, fname))
        if isinstance(data, dict) and data.get("id"):
            items.append(data)
    return items


def list_rules() -> List[Dict[str, Any]]:
    items = _list_custom_docs(RULES_DIR)
    if not items:
        default_rule = {
            "id": "rule_clean_code",
            "name": "Чистый код и точность",
            "enabled": True,
            "content": "Пиши чистый, модульный и самодокументируемый код. Проверяй изменения тестами перед завершением.",
            "source": "local",
        }
        save_rule(default_rule)
        items = [default_rule]
    return items


def save_rule(rule: Dict[str, Any]) -> Dict[str, Any]:
    ensure_dirs()
    rid = rule.get("id") or ("rule_" + uuid.uuid4().hex[:8])
    obj = {
        "id": rid,
        "name": str(rule.get("name", "Правило"))[:80],
        "enabled": bool(rule.get("enabled", True)),
        "content": str(rule.get("content", "")),
        "source": rule.get("source", "local"),
        "updated_at": now_ts(),
    }
    atomic_write_json(os.path.join(RULES_DIR, f"{rid}.json"), obj)
    return obj


def delete_rule(rule_id: str) -> bool:
    path = os.path.join(RULES_DIR, f"{rule_id}.json")
    if os.path.isfile(path):
        os.remove(path)
        return True
    return False


def list_skills() -> List[Dict[str, Any]]:
    items = _list_custom_docs(SKILLS_DIR)
    if not items:
        starter = {
            "id": "skill_code_review",
            "name": "architect-review",
            "description": "Глубокий аудит архитектуры, безопасности и производительности",
            "enabled": True,
            "content": "При анализе кода проверяй граничные случаи, обработку ошибок, утечки ресурсов и безопасность путей.",
            "source": "local",
        }
        save_skill(starter)
        items = [starter]
    external_root = os.path.join(os.path.expanduser("~"), ".gemini", "config", "skills")
    if os.path.isdir(external_root):
        for entry in sorted(os.listdir(external_root)):
            skill_md = os.path.join(external_root, entry, "SKILL.md")
            if os.path.isfile(skill_md):
                items.append({
                    "id": "ext_" + entry,
                    "name": entry,
                    "description": "Внешний skill из ~/.gemini/config/skills",
                    "enabled": False,
                    "content": "",
                    "path": skill_md,
                    "source": "gemini",
                })
    return items


def save_skill(skill: Dict[str, Any]) -> Dict[str, Any]:
    ensure_dirs()
    sid = skill.get("id") or ("skill_" + uuid.uuid4().hex[:8])
    obj = {
        "id": sid,
        "name": str(skill.get("name", "custom-skill"))[:80],
        "description": str(skill.get("description", ""))[:200],
        "enabled": bool(skill.get("enabled", True)),
        "content": str(skill.get("content", "")),
        "source": "local",
        "updated_at": now_ts(),
    }
    atomic_write_json(os.path.join(SKILLS_DIR, f"{sid}.json"), obj)
    return obj


def delete_skill(skill_id: str) -> bool:
    path = os.path.join(SKILLS_DIR, f"{skill_id}.json")
    if os.path.isfile(path):
        os.remove(path)
        return True
    return False


def append_audit(session_id: str, tool: str, args: Dict[str, Any], status: str, summary: str) -> None:
    ensure_dirs()
    rec = {
        "ts": now_ts(),
        "session_id": session_id,
        "tool": tool,
        "args": json.dumps(args, ensure_ascii=False)[:400],
        "status": status,
        "summary": str(summary)[:300],
    }
    with _store_lock:
        try:
            with open(AUDIT_FILE, "a", encoding="utf-8") as handle:
                handle.write(json.dumps(rec, ensure_ascii=False) + "\n")
        except OSError:
            pass


def read_audit(limit: int = 120) -> List[Dict[str, Any]]:
    rows = []
    if not os.path.isfile(AUDIT_FILE):
        return rows
    try:
        with open(AUDIT_FILE, "r", encoding="utf-8") as handle:
            for line in handle:
                try:
                    rows.append(json.loads(line))
                except ValueError:
                    continue
    except OSError:
        return []
    return rows[-limit:][::-1]
