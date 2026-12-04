import json
import threading
import time
from typing import Any, Callable, Dict, List, Optional

import httpx

from backend.config import load_config


class CancelToken:
    def __init__(self) -> None:
        self._ev = threading.Event()
        self._lock = threading.Lock()
        self._closers: List[Callable[[], None]] = []

    def is_cancelled(self) -> bool:
        return self._ev.is_set()

    def register(self, closer: Callable[[], None]) -> None:
        call_now = False
        with self._lock:
            if self._ev.is_set():
                call_now = True
            else:
                self._closers.append(closer)
        if call_now:
            try:
                closer()
            except Exception:
                pass

    def unregister(self, closer: Callable[[], None]) -> None:
        with self._lock:
            self._closers = [c for c in self._closers if c is not closer]

    def cancel(self) -> None:
        with self._lock:
            self._ev.set()
            closers = list(self._closers)
            self._closers.clear()
        for closer in closers:
            try:
                closer()
            except Exception:
                pass


def _ollama_url(cfg: Dict[str, Any]) -> str:
    return cfg.get("providers", {}).get("ollama", {}).get("base_url", "http://127.0.0.1:11434").rstrip("/")


def list_ollama_models(cfg: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
    cfg = cfg or load_config()
    url = _ollama_url(cfg) + "/api/tags"
    try:
        with httpx.Client(timeout=4.0) as client:
            resp = client.get(url)
            resp.raise_for_status()
            data = resp.json()
            models = data.get("models", [])
            return [
                {
                    "name": m.get("name") or m.get("model", ""),
                    "size": m.get("size", 0),
                    "size_gb": round(m.get("size", 0) / 1e9, 2),
                    "modified_at": m.get("modified_at", ""),
                }
                for m in models
            ]
    except Exception:
        return []


def ollama_ps(cfg: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
    cfg = cfg or load_config()
    url = _ollama_url(cfg) + "/api/ps"
    try:
        with httpx.Client(timeout=3.0) as client:
            resp = client.get(url)
            resp.raise_for_status()
            return resp.json().get("models", [])
    except Exception:
        return []


def unload_ollama_model(model: str, cfg: Optional[Dict[str, Any]] = None) -> bool:
    cfg = cfg or load_config()
    url = _ollama_url(cfg) + "/api/generate"
    try:
        with httpx.Client(timeout=15.0) as client:
            client.post(url, json={"model": model, "keep_alive": 0})
            return True
    except Exception:
        return False


def unload_all_ollama_models(cfg: Optional[Dict[str, Any]] = None) -> int:
    cfg = cfg or load_config()
    loaded = ollama_ps(cfg)
    count = 0
    for item in loaded:
        name = item.get("name") or item.get("model")
        if name and unload_ollama_model(name, cfg):
            count += 1
    return count


def _ensure_big_engine_stopped_for_ollama() -> None:
    try:
        from backend.big_models_engine import big_models_engine
        st = big_models_engine.get_state()
        if st.get("running"):
            big_models_engine.stop_server()
            time.sleep(0.4)
    except Exception:
        pass


def list_all_provider_models(cfg: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    cfg = cfg or load_config()
    ollama_models = list_ollama_models(cfg)
    provs = cfg.get("providers", {})
    big_models = list(provs.get("llama_engine", {}).get("models", ["local-big-model"]))
    try:
        from backend.big_models_engine import big_models_engine
        for prof in big_models_engine.list_profiles():
            slug = prof.get("slug")
            if slug and slug not in big_models:
                big_models.append(slug)
    except Exception:
        pass
    return {
        "ollama": [m["name"] for m in ollama_models],
        "ollama_detailed": ollama_models,
        "llama_engine": big_models,
        "openai": provs.get("openai", {}).get("models", []),
        "openrouter": provs.get("openrouter", {}).get("models", []),
        "gemini": provs.get("gemini", {}).get("models", []),
        "anthropic": provs.get("anthropic", {}).get("models", []),
    }


def _is_cancelled(cancel_token: Optional[CancelToken], cancel_check: Optional[Callable[[], bool]]) -> bool:
    if cancel_token and cancel_token.is_cancelled():
        return True
    if cancel_check and cancel_check():
        return True
    return False


def stream_chat(
    provider: str,
    model: str,
    messages: List[Dict[str, str]],
    temperature: float = 0.4,
    num_ctx: int = 4096,
    on_token: Optional[Callable[[str, float], None]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
    cancel_token: Optional[CancelToken] = None,
    cfg: Optional[Dict[str, Any]] = None,
    extra_options: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    cfg = cfg or load_config()
    prov = (provider or "ollama").lower()
    if prov == "ollama":
        return _stream_ollama(cfg, model, messages, temperature, num_ctx, on_token, cancel_check, cancel_token, extra_options)
    if prov in ("openai", "openrouter", "llama_engine"):
        return _stream_openai_compat(cfg, prov, model, messages, temperature, on_token, cancel_check, cancel_token)
    if prov == "gemini":
        return _stream_gemini(cfg, model, messages, temperature, on_token, cancel_check, cancel_token)
    if prov == "anthropic":
        return _stream_anthropic(cfg, model, messages, temperature, on_token, cancel_check, cancel_token)
    raise RuntimeError(f"Неизвестный провайдер: {provider}")


def _stream_ollama(
    cfg: Dict[str, Any],
    model: str,
    messages: List[Dict[str, str]],
    temperature: float,
    num_ctx: int,
    on_token: Optional[Callable[[str, float], None]],
    cancel_check: Optional[Callable[[], bool]],
    cancel_token: Optional[CancelToken],
    extra_options: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    _ensure_big_engine_stopped_for_ollama()
    url = _ollama_url(cfg) + "/api/chat"
    opts: Dict[str, Any] = {"temperature": temperature, "num_ctx": num_ctx}
    if isinstance(extra_options, dict):
        for k, v in extra_options.items():
            if v is not None:
                opts[k] = v
    payload: Dict[str, Any] = {
        "model": model,
        "messages": messages,
        "stream": True,
        "options": opts,
    }
    if cfg.get("fast_no_think", True):
        payload["think"] = False
    chunks: List[str] = []
    started = time.time()
    token_est = 0
    eval_count = 0
    eval_duration = 0
    cancelled = False

    client = httpx.Client(timeout=httpx.Timeout(300.0, connect=10.0))
    if cancel_token:
        cancel_token.register(client.close)
    try:
        with client.stream("POST", url, json=payload) as resp:
            if resp.status_code >= 400:
                detail = resp.read().decode("utf-8", errors="replace")[:400]
                raise RuntimeError(f"Ollama HTTP {resp.status_code}: {detail}")
            for line in resp.iter_lines():
                if _is_cancelled(cancel_token, cancel_check):
                    cancelled = True
                    break
                if not line:
                    continue
                try:
                    data = json.loads(line)
                except ValueError:
                    continue
                msg_obj = data.get("message") or {}
                delta = msg_obj.get("content", "")
                thinking_delta = msg_obj.get("thinking", "")
                if delta:
                    chunks.append(delta)
                    token_est += max(1, len(delta) // 3)
                    elapsed = max(0.05, time.time() - started)
                    tps = round(token_est / elapsed, 1)
                    if on_token:
                        on_token(delta, tps)
                elif thinking_delta:
                    token_est += max(1, len(thinking_delta) // 3)
                    elapsed = max(0.05, time.time() - started)
                    tps = round(token_est / elapsed, 1)
                    if on_token:
                        on_token("", tps)
                if data.get("done"):
                    eval_count = data.get("eval_count", token_est)
                    eval_duration = data.get("eval_duration", 0)
                    break
    except Exception:
        if _is_cancelled(cancel_token, cancel_check):
            cancelled = True
        else:
            raise
    finally:
        if cancel_token:
            cancel_token.unregister(client.close)
        try:
            client.close()
        except Exception:
            pass

    elapsed = max(0.05, time.time() - started)
    final_tps = round((eval_count / (eval_duration / 1e9)) if eval_duration else (token_est / elapsed), 1)
    return {
        "content": "".join(chunks),
        "tokens": eval_count or token_est,
        "tps": final_tps,
        "duration": round(elapsed, 2),
        "cancelled": cancelled,
    }


def _stream_openai_compat(
    cfg: Dict[str, Any],
    prov: str,
    model: str,
    messages: List[Dict[str, str]],
    temperature: float,
    on_token: Optional[Callable[[str, float], None]],
    cancel_check: Optional[Callable[[], bool]],
    cancel_token: Optional[CancelToken],
) -> Dict[str, Any]:
    pcfg = cfg.get("providers", {}).get(prov, {})
    base_url = pcfg.get("base_url", "https://api.openai.com/v1").rstrip("/")
    api_key = (pcfg.get("api_key") or "").strip()
    if not api_key and "127.0.0.1" not in base_url and "localhost" not in base_url:
        raise RuntimeError(f"Не указан API-ключ для {prov}. Задайте его в разделе Настройки -> Модели и API.")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    if prov == "openrouter":
        headers["HTTP-Referer"] = "http://localhost"
        headers["X-Title"] = "HELIOS Atomic Studio"

    effective_messages = list(messages)
    effective_temp = temperature
    effective_model = model
    if prov == "llama_engine":
        try:
            from backend.big_models_engine import big_models_engine
            prof = big_models_engine.get_profile(model)
            if prof:
                big_models_engine.ensure_profile_running(prof["slug"], cancel_token=cancel_token)
                effective_model = "local-big-model"
                if prof.get("temperature") is not None:
                    effective_temp = float(prof["temperature"])
                baked_sys = (prof.get("system_prompt") or "").strip()
                if baked_sys:
                    if effective_messages and effective_messages[0].get("role") == "system":
                        effective_messages[0] = {
                            "role": "system",
                            "content": baked_sys + "\n\n" + effective_messages[0].get("content", ""),
                        }
                    else:
                        effective_messages.insert(0, {"role": "system", "content": baked_sys})
        except Exception:
            raise

    payload: Dict[str, Any] = {
        "model": effective_model,
        "messages": effective_messages,
        "temperature": effective_temp,
        "stream": True,
    }
    if prov == "llama_engine" and cfg.get("fast_no_think", True):
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    chunks: List[str] = []
    started = time.time()
    token_est = 0
    cancelled = False

    client = httpx.Client(timeout=httpx.Timeout(240.0, connect=15.0))
    if cancel_token:
        cancel_token.register(client.close)
    try:
        with client.stream("POST", f"{base_url}/chat/completions", headers=headers, json=payload) as resp:
            if resp.status_code >= 400:
                detail = resp.read().decode("utf-8", errors="replace")[:400]
                raise RuntimeError(f"{prov} HTTP {resp.status_code}: {detail}")
            for line in resp.iter_lines():
                if _is_cancelled(cancel_token, cancel_check):
                    cancelled = True
                    break
                if not line or not line.startswith("data:"):
                    continue
                body = line[5:].strip()
                if body == "[DONE]":
                    break
                try:
                    data = json.loads(body)
                except ValueError:
                    continue
                choices = data.get("choices") or []
                if not choices:
                    continue
                delta_obj = choices[0].get("delta") or {}
                delta = delta_obj.get("content") or ""
                reasoning_delta = delta_obj.get("reasoning_content") or ""
                if delta:
                    chunks.append(delta)
                    token_est += max(1, len(delta) // 3)
                    elapsed = max(0.05, time.time() - started)
                    if on_token:
                        on_token(delta, round(token_est / elapsed, 1))
                elif reasoning_delta:
                    token_est += max(1, len(reasoning_delta) // 3)
                    elapsed = max(0.05, time.time() - started)
                    if on_token:
                        on_token("", round(token_est / elapsed, 1))
    except Exception:
        if _is_cancelled(cancel_token, cancel_check):
            cancelled = True
        else:
            raise
    finally:
        if cancel_token:
            cancel_token.unregister(client.close)
        try:
            client.close()
        except Exception:
            pass

    elapsed = max(0.05, time.time() - started)
    return {
        "content": "".join(chunks),
        "tokens": token_est,
        "tps": round(token_est / elapsed, 1),
        "duration": round(elapsed, 2),
        "cancelled": cancelled,
    }


def _stream_gemini(
    cfg: Dict[str, Any],
    model: str,
    messages: List[Dict[str, str]],
    temperature: float,
    on_token: Optional[Callable[[str, float], None]],
    cancel_check: Optional[Callable[[], bool]],
    cancel_token: Optional[CancelToken],
) -> Dict[str, Any]:
    pcfg = cfg.get("providers", {}).get("gemini", {})
    base_url = pcfg.get("base_url", "https://generativelanguage.googleapis.com/v1beta").rstrip("/")
    api_key = (pcfg.get("api_key") or "").strip()
    if not api_key:
        raise RuntimeError("Не указан Gemini API-ключ. Задайте его в разделе Настройки -> Модели и API.")

    system_parts = [m["content"] for m in messages if m["role"] == "system"]
    contents = []
    for m in messages:
        if m["role"] == "system":
            continue
        role = "model" if m["role"] == "assistant" else "user"
        contents.append({"role": role, "parts": [{"text": m["content"]}]})

    payload: Dict[str, Any] = {
        "contents": contents,
        "generationConfig": {"temperature": temperature},
    }
    if system_parts:
        payload["systemInstruction"] = {"parts": [{"text": "\n\n".join(system_parts)}]}

    url = f"{base_url}/models/{model}:streamGenerateContent?alt=sse&key={api_key}"
    chunks: List[str] = []
    started = time.time()
    token_est = 0
    cancelled = False

    client = httpx.Client(timeout=httpx.Timeout(240.0, connect=15.0))
    if cancel_token:
        cancel_token.register(client.close)
    try:
        with client.stream("POST", url, json=payload) as resp:
            if resp.status_code >= 400:
                detail = resp.read().decode("utf-8", errors="replace")[:400]
                raise RuntimeError(f"Gemini HTTP {resp.status_code}: {detail}")
            for line in resp.iter_lines():
                if _is_cancelled(cancel_token, cancel_check):
                    cancelled = True
                    break
                if not line or not line.startswith("data:"):
                    continue
                body = line[5:].strip()
                try:
                    data = json.loads(body)
                except ValueError:
                    continue
                cands = data.get("candidates") or []
                if not cands:
                    continue
                parts = ((cands[0].get("content") or {}).get("parts")) or []
                for part in parts:
                    delta = part.get("text", "")
                    if delta:
                        chunks.append(delta)
                        token_est += max(1, len(delta) // 3)
                        elapsed = max(0.05, time.time() - started)
                        if on_token:
                            on_token(delta, round(token_est / elapsed, 1))
    except Exception:
        if _is_cancelled(cancel_token, cancel_check):
            cancelled = True
        else:
            raise
    finally:
        if cancel_token:
            cancel_token.unregister(client.close)
        try:
            client.close()
        except Exception:
            pass

    elapsed = max(0.05, time.time() - started)
    return {
        "content": "".join(chunks),
        "tokens": token_est,
        "tps": round(token_est / elapsed, 1),
        "duration": round(elapsed, 2),
        "cancelled": cancelled,
    }


def _stream_anthropic(
    cfg: Dict[str, Any],
    model: str,
    messages: List[Dict[str, str]],
    temperature: float,
    on_token: Optional[Callable[[str, float], None]],
    cancel_check: Optional[Callable[[], bool]],
    cancel_token: Optional[CancelToken],
) -> Dict[str, Any]:
    pcfg = cfg.get("providers", {}).get("anthropic", {})
    base_url = pcfg.get("base_url", "https://api.anthropic.com/v1").rstrip("/")
    api_key = (pcfg.get("api_key") or "").strip()
    if not api_key:
        raise RuntimeError("Не указан Anthropic API-ключ. Задайте его в разделе Настройки -> Модели и API.")

    system_text = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
    conv = [{"role": m["role"], "content": m["content"]} for m in messages if m["role"] != "system"]

    headers = {
        "x-api-key": api_key,
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
    }
    payload: Dict[str, Any] = {
        "model": model,
        "max_tokens": 4096,
        "temperature": temperature,
        "messages": conv,
        "stream": True,
    }
    if system_text:
        payload["system"] = system_text

    chunks: List[str] = []
    started = time.time()
    token_est = 0
    cancelled = False

    client = httpx.Client(timeout=httpx.Timeout(240.0, connect=15.0))
    if cancel_token:
        cancel_token.register(client.close)
    try:
        with client.stream("POST", f"{base_url}/messages", headers=headers, json=payload) as resp:
            if resp.status_code >= 400:
                detail = resp.read().decode("utf-8", errors="replace")[:400]
                raise RuntimeError(f"Anthropic HTTP {resp.status_code}: {detail}")
            for line in resp.iter_lines():
                if _is_cancelled(cancel_token, cancel_check):
                    cancelled = True
                    break
                if not line or not line.startswith("data:"):
                    continue
                body = line[5:].strip()
                try:
                    data = json.loads(body)
                except ValueError:
                    continue
                if data.get("type") == "content_block_delta":
                    delta = (data.get("delta") or {}).get("text", "")
                    if delta:
                        chunks.append(delta)
                        token_est += max(1, len(delta) // 3)
                        elapsed = max(0.05, time.time() - started)
                        if on_token:
                            on_token(delta, round(token_est / elapsed, 1))
    except Exception:
        if _is_cancelled(cancel_token, cancel_check):
            cancelled = True
        else:
            raise
    finally:
        if cancel_token:
            cancel_token.unregister(client.close)
        try:
            client.close()
        except Exception:
            pass

    elapsed = max(0.05, time.time() - started)
    return {
        "content": "".join(chunks),
        "tokens": token_est,
        "tps": round(token_est / elapsed, 1),
        "duration": round(elapsed, 2),
        "cancelled": cancelled,
    }
