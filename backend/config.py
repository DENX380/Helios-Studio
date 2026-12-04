import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Dict

IS_FROZEN = bool(getattr(sys, "frozen", False))
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000) if os.name == "nt" else 0
RESOURCE_DIR = getattr(sys, "_MEIPASS", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
APP_DIR = os.path.dirname(os.path.abspath(sys.executable)) if IS_FROZEN else RESOURCE_DIR
DATA_DIR = os.path.join(APP_DIR, "data")
SESSIONS_DIR = os.path.join(DATA_DIR, "sessions")
ARTIFACTS_DIR = os.path.join(DATA_DIR, "artifacts")
SNAPSHOTS_DIR = os.path.join(DATA_DIR, "snapshots")
SKILLS_DIR = os.path.join(DATA_DIR, "skills")
RULES_DIR = os.path.join(DATA_DIR, "rules")
CONFIG_FILE = os.path.join(DATA_DIR, "config.json")
AUDIT_FILE = os.path.join(DATA_DIR, "audit.jsonl")

def _detect_default_lab_dir() -> str:
    env_dir = (os.environ.get("HELIOS_LAB_DIR") or "").strip()
    if env_dir and os.path.isdir(env_dir):
        return env_dir
    candidates = [
        os.path.join(APP_DIR, "lab"),
        os.path.join(os.path.dirname(APP_DIR), "PythonProject5"),
        os.path.join(os.path.expanduser("~"), "Documents", "PythonProject5"),
    ]
    for path in candidates:
        if os.path.isdir(path) and os.path.isfile(os.path.join(path, "agent_core.py")):
            return path
    return ""


def _detect_default_workspace() -> str:
    parent = os.path.dirname(APP_DIR)
    if parent and os.path.isdir(parent):
        return parent
    return APP_DIR


DEFAULT_LAB_DIR = _detect_default_lab_dir()
DEFAULT_WORKSPACE = _detect_default_workspace()

DEFAULT_CONFIG: Dict[str, Any] = {
    "workspace": DEFAULT_WORKSPACE,
    "lab_dir": DEFAULT_LAB_DIR,
    "theme": "helios",
    "mode": "BUILD",
    "provider": "ollama",
    "model": "",
    "temperature": 0.4,
    "max_steps": 14,
    "num_ctx": 4096,
    "fast_no_think": True,
    "access_policy": {
        "default": {"level": "workspace_safe"},
        "models": {},
    },
    "system_prompt": (
        "Ты — HELIOS, автономный футуристичный ИИ-инженер уровня Antigravity. "
        "Отвечай на языке пользователя чётко, структурно и по делу. "
        "Используй доступные инструменты для исследования проекта, редактирования кода, запуска проверок и создания артефактов. "
        "Перед правкой файла всегда сначала читай его. Не выдумывай результаты инструментов."
    ),
    "providers": {
        "ollama": {
            "base_url": "http://127.0.0.1:11434"
        },
        "llama_engine": {
            "base_url": "http://127.0.0.1:8750/v1",
            "api_key": "",
            "models": ["local-big-model"]
        },
        "openai": {
            "base_url": "https://api.openai.com/v1",
            "api_key": "",
            "models": ["gpt-4o", "gpt-4.1", "o3-mini"]
        },
        "openrouter": {
            "base_url": "https://openrouter.ai/api/v1",
            "api_key": "",
            "models": ["anthropic/claude-sonnet-4", "google/gemini-2.5-pro", "deepseek/deepseek-r1"]
        },
        "gemini": {
            "base_url": "https://generativelanguage.googleapis.com/v1beta",
            "api_key": "",
            "models": ["gemini-2.5-pro", "gemini-2.5-flash"]
        },
        "anthropic": {
            "base_url": "https://api.anthropic.com/v1",
            "api_key": "",
            "models": ["claude-sonnet-4-20250514", "claude-3-7-sonnet-20250219"]
        }
    },
    "mcp_servers": []
}

_cfg_lock = threading.RLock()


def ensure_dirs() -> None:
    for path in (DATA_DIR, SESSIONS_DIR, ARTIFACTS_DIR, SNAPSHOTS_DIR, SKILLS_DIR, RULES_DIR):
        os.makedirs(path, exist_ok=True)


def atomic_write_json(path: str, data: Any) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(dir=parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(data, handle, ensure_ascii=False, indent=2)
        for attempt in range(8):
            try:
                os.replace(tmp_path, path)
                return
            except PermissionError:
                time.sleep(0.04 * (attempt + 1))
        os.replace(tmp_path, path)
    except Exception:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise


def read_json(path: str, default: Any = None) -> Any:
    try:
        with open(path, "r", encoding="utf-8") as handle:
            return json.load(handle)
    except Exception:
        return default


def deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def load_config() -> Dict[str, Any]:
    ensure_dirs()
    with _cfg_lock:
        saved = read_json(CONFIG_FILE, {})
        if not isinstance(saved, dict):
            saved = {}
        merged = deep_merge(DEFAULT_CONFIG, saved)
        if not os.path.isdir(merged.get("workspace", "")):
            merged["workspace"] = APP_DIR
        return merged


def save_config(patch: Dict[str, Any]) -> Dict[str, Any]:
    ensure_dirs()
    with _cfg_lock:
        current = load_config()
        updated = deep_merge(current, patch)
        atomic_write_json(CONFIG_FILE, updated)
        return updated


def replace_access_policy(default_policy: Dict[str, Any], model_overrides: Dict[str, Any]) -> Dict[str, Any]:
    ensure_dirs()
    with _cfg_lock:
        current = load_config()
        current["access_policy"] = {
            "default": dict(default_policy),
            "models": dict(model_overrides),
        }
        atomic_write_json(CONFIG_FILE, current)
        return current


def now_ts() -> float:
    return time.time()
