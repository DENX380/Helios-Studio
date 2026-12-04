import base64
import json
import math
import os
import random
import re
import shutil
import struct
import subprocess
import tempfile
import time
import uuid
import wave
from typing import Any, Dict, List, Optional
from urllib.parse import quote

import httpx

from backend.config import DATA_DIR, NO_WINDOW, atomic_write_json, load_config, read_json, save_config
from backend.event_bus import event_bus

MEDIA_OUT_DIR = os.path.join(DATA_DIR, "media_outputs")
MEDIA_GALLERY_FILE = os.path.join(MEDIA_OUT_DIR, "gallery.json")

DEFAULT_MEDIA_SERVICES: Dict[str, Dict[str, Any]] = {
    "voicestudio": {
        "name": "VoiceStudio (OmniVoice)",
        "category": "voice",
        "url": "http://127.0.0.1:3900",
        "api_key": "",
        "free_badge": "OPEN-SOURCE · ЛОКАЛЬНО",
        "desc": "Бесплатная студия озвучки и клонирования голоса с OpenAI-совместимым API (/v1/audio/speech, /v1/audio/voices).",
        "docs_url": "https://github.com/omnivoice/voicestudio",
    },
    "kokoro_tts": {
        "name": "Kokoro / Piper / OpenAI-TTS",
        "category": "voice",
        "url": "http://127.0.0.1:8880",
        "api_key": "",
        "free_badge": "OPEN-SOURCE · ЛОКАЛЬНО",
        "desc": "Сверхбыстрая бесплатная нейроозвучка (Kokoro-FastAPI, OpenedAI Speech, AllTalk, Piper HTTP).",
        "docs_url": "https://github.com/remsky/Kokoro-FastAPI",
    },
    "free_tts": {
        "name": "Онлайн-озвучка TTS (RU / EN)",
        "category": "voice",
        "url": "https://translate.google.com",
        "api_key": "",
        "free_badge": "БЕСПЛАТНО · БЕЗ УСТАНОВКИ",
        "desc": "Бесплатная озвучка текста на русском и английском сразу из коробки — используется автоматически, если VoiceStudio/Kokoro не запущены.",
        "docs_url": "",
    },
    "system_tts": {
        "name": "Голос ОС (Офлайн SAPI)",
        "category": "voice",
        "url": "local://system-tts",
        "api_key": "",
        "free_badge": "ВСТРОЕНО · 100% ОФЛАЙН",
        "desc": "Встроенный синтезатор речи операционной системы — работает всегда, даже без интернета и внешних программ.",
        "docs_url": "",
    },
    "music_server": {
        "name": "ACE-Step / AudioCraft / MusicGen",
        "category": "music",
        "url": "http://127.0.0.1:7865",
        "api_key": "",
        "free_badge": "OPEN-SOURCE · ЛОКАЛЬНО",
        "desc": "Генерация нейросетевой бесплатной музыки и вокала (AudioCraft/MusicGen, ACE-Step, Stable Audio Open).",
        "docs_url": "https://github.com/ace-step/ACE-Step",
    },
    "helios_synth": {
        "name": "HELIOS Синтезатор музыки и SFX",
        "category": "music",
        "url": "local://helios-synth",
        "api_key": "",
        "free_badge": "ВСТРОЕНО · 100% ОФЛАЙН",
        "desc": "Встроенный стерео-синтезатор музыки (synthwave, lofi, ambient, piano, chiptune, techno, cinematic) и звуковых эффектов (дождь, лазер, взрыв, звонок).",
        "docs_url": "",
    },
    "comfyui": {
        "name": "ComfyUI (Изображения / Видео / Аудио)",
        "category": "image_video",
        "url": "http://127.0.0.1:8188",
        "api_key": "",
        "free_badge": "OPEN-SOURCE · ЛОКАЛЬНО",
        "desc": "Главный бесплатный нодовый движок для FLUX, SDXL, Wan 2.1/2.2, LTX-Video и ACE-Step.",
        "docs_url": "https://github.com/comfyanonymous/ComfyUI",
    },
    "sd_webui": {
        "name": "SD WebUI Forge / Automatic1111",
        "category": "image",
        "url": "http://127.0.0.1:7860",
        "api_key": "",
        "free_badge": "OPEN-SOURCE · ЛОКАЛЬНО",
        "desc": "Популярный бесплатный генератор изображений (SDXL, FLUX, Pony, LoRA) с API /sdapi/v1/txt2img (запуск с --api).",
        "docs_url": "https://github.com/lllyasviel/stable-diffusion-webui-forge",
    },
    "fooocus": {
        "name": "Fooocus API",
        "category": "image",
        "url": "http://127.0.0.1:8888",
        "api_key": "",
        "free_badge": "OPEN-SOURCE · ЛОКАЛЬНО",
        "desc": "Простая бесплатная генерация изображений уровня Midjourney на SDXL.",
        "docs_url": "https://github.com/lllyasviel/Fooocus",
    },
    "video_server": {
        "name": "Wan2GP / LTX-Video / FramePack",
        "category": "video",
        "url": "http://127.0.0.1:7862",
        "api_key": "",
        "free_badge": "OPEN-SOURCE · ЛОКАЛЬНО",
        "desc": "Локальная генерация видео (Wan 2.1/2.2, LTX-Video, FramePack для GPU от 6–8 ГБ VRAM) или через ComfyUI.",
        "docs_url": "https://github.com/deepbeepmeep/Wan2GP",
    },
    "pollinations": {
        "name": "Pollinations.ai (FLUX / Turbo)",
        "category": "image",
        "url": "https://image.pollinations.ai",
        "api_key": "",
        "free_badge": "БЕСПЛАТНО · БЕЗ КЛЮЧА",
        "desc": "Бесплатная облачная генерация изображений FLUX без регистрации и API-ключей — работает сразу из коробки.",
        "docs_url": "https://pollinations.ai",
    },
}

BUILTIN_ALWAYS_READY = {"pollinations", "free_tts", "system_tts", "helios_synth"}


def _ensure_media_dir() -> None:
    os.makedirs(MEDIA_OUT_DIR, exist_ok=True)


def get_media_config() -> Dict[str, Dict[str, Any]]:
    cfg = load_config()
    saved = cfg.get("media_services") if isinstance(cfg.get("media_services"), dict) else {}
    out: Dict[str, Dict[str, Any]] = {}
    for key, base in DEFAULT_MEDIA_SERVICES.items():
        merged = dict(base)
        if isinstance(saved.get(key), dict):
            for f in ("url", "api_key", "default_model", "default_voice", "workflow_json"):
                if f in saved[key] and saved[key][f] is not None:
                    merged[f] = saved[key][f]
        merged["id"] = key
        out[key] = merged
    return out


def save_media_config(patch: Dict[str, Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    cfg = load_config()
    cur = dict(cfg.get("media_services") or {})
    for key, val in (patch or {}).items():
        if key in DEFAULT_MEDIA_SERVICES and isinstance(val, dict):
            prev = dict(cur.get(key) or {})
            for f in ("url", "api_key", "default_model", "default_voice", "workflow_json"):
                if f in val:
                    prev[f] = str(val[f] or "").strip()
            cur[key] = prev
    save_config({"media_services": cur})
    return get_media_config()


def list_gallery(limit: int = 40) -> List[Dict[str, Any]]:
    _ensure_media_dir()
    items = read_json(MEDIA_GALLERY_FILE, [])
    if not isinstance(items, list):
        return []
    valid = []
    for it in items:
        fn = it.get("filename")
        if fn and os.path.isfile(os.path.join(MEDIA_OUT_DIR, fn)):
            valid.append(it)
    return valid[:limit]


def _record_gallery_item(
    kind: str,
    engine: str,
    prompt: str,
    filename: str,
    meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    _ensure_media_dir()
    full = os.path.join(MEDIA_OUT_DIR, filename)
    size_kb = round(os.path.getsize(full) / 1024.0, 1) if os.path.isfile(full) else 0.0
    rec = {
        "id": uuid.uuid4().hex[:8],
        "kind": kind,
        "engine": engine,
        "prompt": (prompt or "")[:300],
        "filename": filename,
        "url": f"/api/media/file/{filename}",
        "path": full,
        "size_kb": size_kb,
        "meta": meta or {},
        "created_at": time.time(),
    }
    items = list_gallery(limit=80)
    items.insert(0, rec)
    atomic_write_json(MEDIA_GALLERY_FILE, items[:80])
    return rec


def delete_gallery_item(item_id: str) -> bool:
    items = list_gallery(limit=100)
    kept = []
    deleted = False
    for it in items:
        if it.get("id") == item_id:
            deleted = True
            fp = os.path.join(MEDIA_OUT_DIR, it.get("filename", ""))
            if os.path.isfile(fp):
                try:
                    os.remove(fp)
                except OSError:
                    pass
        else:
            kept.append(it)
    if deleted:
        atomic_write_json(MEDIA_GALLERY_FILE, kept)
    return deleted


def _auth_headers(svc: Dict[str, Any]) -> Dict[str, str]:
    key = (svc.get("api_key") or "").strip()
    if key:
        return {"Authorization": f"Bearer {key}"}
    return {}


def probe_service(key: str, svc: Dict[str, Any]) -> Dict[str, Any]:
    if key == "pollinations":
        return {"online": True, "detail": "Готов (бесплатный облачный API FLUX)"}
    if key == "free_tts":
        return {"online": True, "detail": "Готов (бесплатная онлайн-озвучка RU/EN)"}
    if key == "system_tts":
        return {"online": True, "detail": "Готов (встроенный синтезатор ОС, офлайн)"}
    if key == "helios_synth":
        return {"online": True, "detail": "Готов (встроенный синтезатор музыки и SFX)"}

    url = (svc.get("url") or "").rstrip("/")
    if not url:
        return {"online": False, "detail": "URL не задан"}

    headers = _auth_headers(svc)
    probes = {
        "voicestudio": [("/health", "VoiceStudio активен"), ("/v1/models", "VoiceStudio API активен")],
        "kokoro_tts": [("/v1/audio/voices", "OpenAI-TTS активен"), ("/health", "TTS-сервер активен"), ("/", "Сервер отвечает")],
        "comfyui": [("/system_stats", "ComfyUI активен"), ("/", "ComfyUI отвечает")],
        "sd_webui": [("/sdapi/v1/sd-models", "SD WebUI API активен"), ("/", "Веб-интерфейс (добавьте --api)")],
        "fooocus": [("/ping", "Fooocus API активен"), ("/", "Fooocus отвечает")],
        "music_server": [("/health", "Музыкальный ИИ активен"), ("/config", "Gradio API активен"), ("/", "Сервер отвечает")],
        "video_server": [("/health", "Видео ИИ активен"), ("/config", "Gradio API активен"), ("/", "Сервер отвечает")],
    }
    checks = probes.get(key, [("/health", "Онлайн"), ("/", "Онлайн")])
    with httpx.Client(timeout=1.6, follow_redirects=True) as client:
        for ep, ok_label in checks:
            try:
                r = client.get(url + ep, headers=headers)
                if r.status_code < 500:
                    extra = ""
                    if key == "sd_webui" and ep == "/sdapi/v1/sd-models" and r.status_code == 200:
                        try:
                            models = r.json()
                            if isinstance(models, list):
                                extra = f" ({len(models)} чекпоинтов)"
                        except Exception:
                            pass
                    return {"online": True, "detail": ok_label + extra, "status_code": r.status_code}
            except Exception:
                continue
    return {"online": False, "detail": "Не запущен"}


def get_media_state(check_services: bool = True) -> Dict[str, Any]:
    svcs = get_media_config()
    statuses: Dict[str, Dict[str, Any]] = {}
    for k, svc in svcs.items():
        if check_services or k in BUILTIN_ALWAYS_READY:
            st = probe_service(k, svc)
        else:
            st = {"online": False, "detail": "Не проверено"}
        statuses[k] = {**svc, **st}
    return {
        "services": statuses,
        "gallery": list_gallery(limit=40),
        "output_dir": MEDIA_OUT_DIR,
    }


def _detect_lang(text: str, voice_hint: str = "") -> str:
    vh = (voice_hint or "").lower()
    if vh.startswith("ru"):
        return "ru"
    if vh.startswith("en"):
        return "en"
    if vh.startswith("de"):
        return "de"
    if vh.startswith("fr"):
        return "fr"
    if vh.startswith("es"):
        return "es"
    cyr = sum(1 for ch in text if "\u0400" <= ch <= "\u04ff")
    lat = sum(1 for ch in text if ("a" <= ch.lower() <= "z"))
    return "ru" if cyr >= lat else "en"


def _list_windows_sapi_voices() -> List[Dict[str, str]]:
    if os.name != "nt":
        return [{"id": "auto", "name": "Авто (голос ОС)"}]
    ps = (
        "Add-Type -AssemblyName System.Speech; "
        "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
        "$s.GetInstalledVoices() | ForEach-Object { Write-Output ($_.VoiceInfo.Name + '|' + $_.VoiceInfo.Culture.Name) }; "
        "$s.Dispose();"
    )
    enc = base64.b64encode(ps.encode("utf-16le")).decode("ascii")
    try:
        r = subprocess.run(
            ["powershell", "-NoProfile", "-EncodedCommand", enc],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=6,
            creationflags=NO_WINDOW,
        )
        out = [{"id": "auto", "name": "Авто (по языку текста)"}]
        for ln in (r.stdout or "").splitlines():
            if "|" in ln:
                nm, cul = ln.split("|", 1)
                nm = nm.strip()
                cul = cul.strip()
                if nm:
                    out.append({"id": nm, "name": f"{nm} ({cul})"})
        return out
    except Exception:
        return [{"id": "auto", "name": "Авто (голос ОС)"}]


def fetch_voice_catalog(engine: str = "auto") -> Dict[str, Any]:
    eng = (engine or "auto").strip().lower()
    svcs = get_media_config()

    if eng == "auto":
        for cand in ("voicestudio", "kokoro_tts"):
            if probe_service(cand, svcs[cand]).get("online"):
                eng = cand
                break
        else:
            eng = "free_tts"

    if eng == "free_tts":
        return {
            "ok": True,
            "engine": eng,
            "voices": [
                {"id": "auto", "name": "Авто (RU / EN по тексту)"},
                {"id": "ru", "name": "Русский (Google TTS)"},
                {"id": "en", "name": "English (Google TTS)"},
                {"id": "de", "name": "Deutsch (Google TTS)"},
                {"id": "fr", "name": "Français (Google TTS)"},
            ],
            "models": ["google-tts-free"],
        }

    if eng == "system_tts":
        return {
            "ok": True,
            "engine": eng,
            "voices": _list_windows_sapi_voices(),
            "models": ["system-sapi-offline"],
        }

    svc = svcs.get(eng)
    if not svc:
        raise ValueError(f"Неизвестный голосовой движок: {eng}")
    base = (svc.get("url") or "").rstrip("/")
    headers = _auth_headers(svc)
    voices: List[Dict[str, str]] = []
    models: List[str] = []

    with httpx.Client(timeout=4.0) as client:
        for ep in ("/v1/audio/voices", "/api/voices", "/voices"):
            try:
                r = client.get(base + ep, headers=headers)
                if r.status_code == 200:
                    data = r.json()
                    raw_list = data.get("voices") if isinstance(data, dict) else (data if isinstance(data, list) else [])
                    for item in raw_list:
                        if isinstance(item, str):
                            voices.append({"id": item, "name": item})
                        elif isinstance(item, dict):
                            vid = str(item.get("id") or item.get("voice_id") or item.get("name") or "")
                            vname = str(item.get("name") or item.get("label") or vid)
                            if vid:
                                voices.append({"id": vid, "name": vname})
                    if voices:
                        break
            except Exception:
                continue

        try:
            mr = client.get(base + "/v1/models", headers=headers)
            if mr.status_code == 200:
                mdata = mr.json()
                mlist = mdata.get("data") if isinstance(mdata, dict) else (mdata if isinstance(mdata, list) else [])
                for m in mlist:
                    mid = m.get("id") if isinstance(m, dict) else str(m)
                    if mid:
                        models.append(str(mid))
        except Exception:
            pass

    if not voices:
        voices = [
            {"id": "alloy", "name": "alloy (универсальный)"},
            {"id": "nova", "name": "nova (мягкий)"},
            {"id": "echo", "name": "echo (глубокий)"},
            {"id": "af_heart", "name": "af_heart (Kokoro)"},
        ]
    if not models:
        models = ["tts-1", "kokoro"]
    return {"ok": True, "engine": eng, "voices": voices, "models": models}


def _split_tts_chunks(text: str, max_len: int = 175) -> List[str]:
    clean = re.sub(r"\s+", " ", text).strip()
    if len(clean) <= max_len:
        return [clean] if clean else []
    sentences = re.split(r"(?<=[.!?;:\n])\s+", clean)
    chunks: List[str] = []
    buf = ""
    for sent in sentences:
        if not sent:
            continue
        if len(buf) + len(sent) + 1 <= max_len:
            buf = (buf + " " + sent).strip()
        else:
            if buf:
                chunks.append(buf)
            if len(sent) <= max_len:
                buf = sent
            else:
                words = sent.split(" ")
                cur = ""
                for w in words:
                    if len(cur) + len(w) + 1 <= max_len:
                        cur = (cur + " " + w).strip()
                    else:
                        if cur:
                            chunks.append(cur)
                        cur = w[:max_len]
                buf = cur
    if buf:
        chunks.append(buf)
    return chunks


def _synth_free_online_tts(text: str, voice: str = "auto", speed: float = 1.0) -> tuple[bytes, str]:
    lang = _detect_lang(text, voice)
    chunks = _split_tts_chunks(text[:2400], max_len=175)
    parts: List[bytes] = []
    slow_flag = "0.5" if speed < 0.8 else "1"
    headers = {"User-Agent": "Mozilla/5.0"}
    with httpx.Client(timeout=15.0, follow_redirects=True) as client:
        for ch in chunks:
            url = f"https://translate.google.com/translate_tts?ie=UTF-8&client=tw-ob&tl={quote(lang)}&ttsspeed={slow_flag}&q={quote(ch)}"
            r = client.get(url, headers=headers)
            if r.status_code != 200 or len(r.content) < 128:
                raise RuntimeError(f"Онлайн TTS HTTP {r.status_code}")
            parts.append(r.content)
    return b"".join(parts), "mp3"


def _synth_system_offline_tts(text: str, voice: str = "auto", speed: float = 1.0) -> tuple[bytes, str]:
    lang = _detect_lang(text, voice)
    tmp_dir = tempfile.mkdtemp(prefix="helios_tts_")
    txt_path = os.path.join(tmp_dir, "in.txt")
    wav_path = os.path.join(tmp_dir, "out.wav")
    try:
        with open(txt_path, "w", encoding="utf-8") as fh:
            fh.write(text[:4000])

        if os.name == "nt":
            rate = max(-8, min(8, int(round((speed - 1.0) * 6))))
            want_voice = "" if (not voice or voice.lower() in ("auto", "alloy", "nova", "echo", "af_heart", "ru", "en")) else voice
            txt_esc = txt_path.replace("'", "''")
            wav_esc = wav_path.replace("'", "''")
            v_esc = want_voice.replace("'", "''")
            lang_prefix = "ru" if lang == "ru" else "en"
            ps = (
                "Add-Type -AssemblyName System.Speech; "
                "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
                f"$t = [System.IO.File]::ReadAllText('{txt_esc}', [System.Text.Encoding]::UTF8); "
                f"$want = '{v_esc}'; "
                "$picked = $false; "
                "if ($want -ne '') { try { $s.SelectVoice($want); $picked = $true } catch {} }; "
                "if (-not $picked) { "
                f"  foreach ($v in $s.GetInstalledVoices()) {{ if ($v.VoiceInfo.Culture.Name -like '{lang_prefix}*') {{ $s.SelectVoice($v.VoiceInfo.Name); break }} }} "
                "}; "
                f"$s.Rate = {rate}; "
                f"$s.SetOutputToWaveFile('{wav_esc}'); "
                "$s.Speak($t); "
                "$s.Dispose();"
            )
            enc = base64.b64encode(ps.encode("utf-16le")).decode("ascii")
            res = subprocess.run(
                ["powershell", "-NoProfile", "-EncodedCommand", enc],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=60,
                creationflags=NO_WINDOW,
            )
            if res.returncode != 0 or not os.path.isfile(wav_path) or os.path.getsize(wav_path) < 128:
                raise RuntimeError((res.stderr or res.stdout or "SAPI не создал WAV").strip()[:220])
            with open(wav_path, "rb") as fh:
                return fh.read(), "wav"

        espeak = shutil.which("espeak-ng") or shutil.which("espeak")
        if espeak:
            wpm = max(90, min(320, int(165 * speed)))
            subprocess.run([espeak, "-v", lang, "-s", str(wpm), "-w", wav_path, "-f", txt_path], check=True, timeout=60)
            with open(wav_path, "rb") as fh:
                return fh.read(), "wav"

        say_bin = shutil.which("say")
        if say_bin:
            aiff_path = os.path.join(tmp_dir, "out.aiff")
            subprocess.run([say_bin, "-o", aiff_path, "-f", txt_path], check=True, timeout=60)
            with open(aiff_path, "rb") as fh:
                return fh.read(), "aiff"

        raise RuntimeError("Встроенный системный TTS не найден в ОС")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def generate_voice(params: Dict[str, Any]) -> Dict[str, Any]:
    text = str(params.get("text") or "").strip()
    if not text:
        raise ValueError("Введите текст для озвучки")
    req_engine = str(params.get("engine") or "auto").strip().lower()
    svcs = get_media_config()

    engine = req_engine
    if engine == "auto":
        for cand in ("voicestudio", "kokoro_tts"):
            if probe_service(cand, svcs[cand]).get("online"):
                engine = cand
                break
        else:
            engine = "free_tts"

    svc = svcs.get(engine)
    if not svc:
        raise ValueError(f"Неизвестный движок озвучки: {engine}")

    voice = str(params.get("voice") or svc.get("default_voice") or "auto").strip()
    model = str(params.get("model") or svc.get("default_model") or "tts-1").strip()
    fmt = str(params.get("format") or "wav").strip().lower()
    if fmt not in ("wav", "mp3", "opus", "flac"):
        fmt = "wav"
    speed = max(0.5, min(2.0, float(params.get("speed") or 1.0)))

    proc = event_bus.spawn_process("ARTIFACT", f"TTS · {engine}", f"Озвучка ({voice}): {text[:60]}", "VOICE SYNTH")

    try:
        audio_bytes = b""
        used_engine_name = svc["name"]
        used_ext = fmt

        if engine in ("voicestudio", "kokoro_tts"):
            base = (svc.get("url") or "").rstrip("/")
            headers = {"Content-Type": "application/json", **_auth_headers(svc)}
            api_voice = "alloy" if voice == "auto" else voice
            payload = {
                "model": model,
                "input": text,
                "voice": api_voice,
                "response_format": fmt,
                "speed": speed,
            }
            try:
                with httpx.Client(timeout=180.0) as client:
                    r = client.post(base + "/v1/audio/speech", json=payload, headers=headers)
                    if r.status_code >= 400:
                        raise RuntimeError(f"HTTP {r.status_code}: {r.text[:260]}")
                    audio_bytes = r.content
                    if not audio_bytes or len(audio_bytes) < 64:
                        raise RuntimeError("Пустой аудиофайл")
            except Exception as local_exc:
                if req_engine == "auto":
                    engine = "free_tts"
                else:
                    raise RuntimeError(f"{svc['name']} @ {base} не отвечает ({local_exc}). Запустите VoiceStudio или выберите движок «Авто» / «Голос ОС».")

        if engine == "free_tts":
            try:
                audio_bytes, used_ext = _synth_free_online_tts(text, voice=voice, speed=speed)
                used_engine_name = svcs["free_tts"]["name"]
            except Exception:
                audio_bytes, used_ext = _synth_system_offline_tts(text, voice=voice, speed=speed)
                used_engine_name = svcs["system_tts"]["name"]
                engine = "system_tts"

        elif engine == "system_tts":
            audio_bytes, used_ext = _synth_system_offline_tts(text, voice=voice, speed=speed)
            used_engine_name = svcs["system_tts"]["name"]

        _ensure_media_dir()
        fname = f"voice_{engine}_{uuid.uuid4().hex[:8]}.{used_ext}"
        with open(os.path.join(MEDIA_OUT_DIR, fname), "wb") as fh:
            fh.write(audio_bytes)
        rec = _record_gallery_item("audio", used_engine_name, text, fname, {"voice": voice, "model": model, "speed": speed})
        event_bus.update_process(proc["id"], progress=100, status="DONE", code=f"Сохранено: {fname} ({rec['size_kb']} КБ)")
        return {"ok": True, "item": rec}
    except Exception as exc:
        event_bus.update_process(proc["id"], progress=100, status="ERROR", code=str(exc))
        raise RuntimeError(f"Ошибка озвучки ({svc['name']}): {exc}")


def _midi_to_hz(note: float) -> float:
    return 440.0 * (2.0 ** ((note - 69.0) / 12.0))


def _synthesize_offline_music_or_sfx(prompt: str, duration: int = 12, seed: int = 42) -> bytes:
    low = (prompt or "").lower()
    sr = 22050
    dur = max(3, min(45, int(duration or 12)))
    n_samples = sr * dur
    rng = random.Random(seed)
    left = [0.0] * n_samples
    right = [0.0] * n_samples

    is_sfx = any(w in low for w in ("sfx", "эффект", "дожд", "rain", "лазер", "laser", "взрыв", "explosion", "гром", "thunder", "ветер", "wind", "океан", "море", "ocean", "звонок", "chime", "bell", "уведомлен", "выстрел"))

    if is_sfx:
        if any(w in low for w in ("дожд", "rain", "ветер", "wind", "океан", "море", "ocean")):
            lp_l = lp_r = 0.0
            swell_hz = 0.18 if any(w in low for w in ("океан", "море", "ocean", "ветер", "wind")) else 0.45
            alpha = 0.14 if any(w in low for w in ("океан", "море", "ocean")) else 0.28
            for i in range(n_samples):
                t = i / sr
                env = min(1.0, t * 2.5) * min(1.0, (dur - t) * 2.5)
                swell = 0.55 + 0.45 * math.sin(2.0 * math.pi * swell_hz * t)
                lp_l += alpha * (rng.uniform(-1.0, 1.0) - lp_l)
                lp_r += alpha * (rng.uniform(-1.0, 1.0) - lp_r)
                left[i] = lp_l * swell * env * 0.85
                right[i] = lp_r * (1.1 - 0.2 * swell) * env * 0.85
        elif any(w in low for w in ("лазер", "laser", "выстрел")):
            shots = max(1, min(6, dur // 2))
            for k in range(shots):
                start = int((k * dur / shots) * sr)
                slen = min(int(0.45 * sr), n_samples - start)
                phase = 0.0
                for j in range(slen):
                    u = j / max(1, slen)
                    freq = 1650.0 * (0.08 ** u) + 95.0
                    phase += 2.0 * math.pi * freq / sr
                    amp = (1.0 - u) ** 1.4
                    val = (math.sin(phase) * 0.7 + (1.0 if math.sin(phase * 2.0) > 0 else -1.0) * 0.25) * amp
                    left[start + j] += val * 0.75
                    right[start + j] += val * 0.7
        elif any(w in low for w in ("взрыв", "explosion", "гром", "thunder")):
            lp = 0.0
            for i in range(n_samples):
                t = i / sr
                decay = math.exp(-t * (1.4 if "гром" in low or "thunder" in low else 2.2))
                sub = math.sin(2.0 * math.pi * (68.0 * math.exp(-t * 1.6) + 28.0) * t) * decay
                lp += 0.09 * (rng.uniform(-1.0, 1.0) - lp)
                val = sub * 0.65 + lp * decay * 1.4
                left[i] = val
                right[i] = val * 0.96
        else:
            notes = [72, 76, 79, 84]
            for idx, m in enumerate(notes):
                st = int(idx * 0.16 * sr)
                hz = _midi_to_hz(m)
                for j in range(min(int(2.2 * sr), n_samples - st)):
                    t = j / sr
                    env = math.exp(-t * 2.4) * min(1.0, t * 80.0)
                    val = (math.sin(2.0 * math.pi * hz * t) + 0.35 * math.sin(4.0 * math.pi * hz * t)) * env * 0.35
                    left[st + j] += val * (0.85 if idx % 2 == 0 else 0.55)
                    right[st + j] += val * (0.55 if idx % 2 == 0 else 0.85)
    else:
        bpm_match = re.search(r"(\d{2,3})\s*(?:bpm|уд)", low)
        if any(w in low for w in ("lofi", "лоуфай", "чилл", "chill", "спокой", "relax", "sleep")):
            genre = "lofi"
            bpm = 82
        elif any(w in low for w in ("ambient", "эмбиент", "космос", "space", "атмосфер", "медитац")):
            genre = "ambient"
            bpm = 68
        elif any(w in low for w in ("piano", "пианино", "рояль", "фортепиан", "классик")):
            genre = "piano"
            bpm = 88
        elif any(w in low for w in ("8bit", "8-bit", "8-бит", "chiptune", "чиптюн", "пиксел", "игр", "arcade")):
            genre = "chiptune"
            bpm = 132
        elif any(w in low for w in ("techno", "техно", "edm", "клуб", "house", "хаус", "драйв", "энерг", "phonk", "фонк")):
            genre = "techno"
            bpm = 128
        elif any(w in low for w in ("cinematic", "эпич", "кино", "оркестр", "epic")):
            genre = "cinematic"
            bpm = 96
        else:
            genre = "synthwave"
            bpm = 114
        if bpm_match:
            bpm = max(60, min(175, int(bpm_match.group(1))))

        is_major = any(w in low for w in ("весел", "радост", "солнеч", "happy", "bright", "major", "мажор", "позитив"))
        root = rng.choice([57, 60, 62, 64])
        if is_major:
            prog = [
                [root, root + 4, root + 7],
                [root + 7, root + 11, root + 14],
                [root + 9, root + 12, root + 16],
                [root + 5, root + 9, root + 12],
            ]
        else:
            prog = [
                [root, root + 3, root + 7],
                [root - 4, root, root + 3],
                [root - 2, root + 2, root + 5],
                [root - 5, root - 2, root + 2],
            ]

        step_sec = 60.0 / bpm / 2.0
        beat_sec = 60.0 / bpm
        bar_sec = beat_sec * 4.0
        has_drums = genre not in ("ambient", "piano")
        arp_pattern = [0, 1, 2, 1, 2, 0, 2, 1]

        bar_samples = max(1, int(bar_sec * sr))
        total_bars = int(math.ceil(dur / bar_sec))
        for bar_idx in range(total_bars):
            chord = prog[bar_idx % len(prog)]
            bar_start = int(bar_idx * bar_sec * sr)
            bar_end = min(n_samples, bar_start + bar_samples)
            freqs = [_midi_to_hz(m) for m in chord]
            bass_hz = _midi_to_hz(chord[0] - 12)

            for i in range(bar_start, bar_end):
                t = i / sr
                bt = (i - bar_start) / sr
                pad_env = min(1.0, bt * 3.0) * min(1.0, (bar_sec - bt) * 3.0 + 0.15)
                pad_l = 0.0
                pad_r = 0.0
                for idx_f, hz in enumerate(freqs):
                    if genre == "piano":
                        p_env = math.exp(-bt * 1.9) * min(1.0, bt * 90.0)
                        s = (math.sin(2.0 * math.pi * hz * t) + 0.35 * math.sin(4.0 * math.pi * hz * t) + 0.12 * math.sin(6.0 * math.pi * hz * t)) * p_env
                    elif genre == "chiptune":
                        s = (1.0 if math.sin(2.0 * math.pi * hz * t) >= 0 else -1.0) * 0.45 * pad_env
                    else:
                        s1 = math.sin(2.0 * math.pi * hz * t)
                        s2 = math.sin(2.0 * math.pi * (hz * 1.004) * t)
                        s = (s1 + 0.55 * s2) * 0.42 * pad_env
                    pan = 0.35 + 0.3 * (idx_f / 2.0)
                    pad_l += s * (1.0 - pan)
                    pad_r += s * pan

                bass_pulse = 0.5 + 0.5 * math.sin(2.0 * math.pi * (bpm / 60.0) * bt) if genre in ("synthwave", "techno") else 1.0
                bass_s = math.sin(2.0 * math.pi * bass_hz * t) * 0.32 * bass_pulse * pad_env
                if genre in ("synthwave", "techno"):
                    bass_s += math.sin(4.0 * math.pi * bass_hz * t) * 0.12 * bass_pulse * pad_env

                step_idx = int(bt / step_sec)
                st_local = bt - step_idx * step_sec
                arp_m = chord[arp_pattern[step_idx % len(arp_pattern)]] + (12 if genre != "ambient" else 0)
                arp_hz = _midi_to_hz(arp_m)
                arp_env = math.exp(-st_local * (9.0 if genre in ("chiptune", "techno") else 5.5)) * min(1.0, st_local * 120.0)
                if genre == "chiptune":
                    arp_s = (1.0 if math.sin(2.0 * math.pi * arp_hz * t) >= 0 else -1.0) * 0.22 * arp_env
                elif genre == "ambient":
                    arp_s = math.sin(2.0 * math.pi * arp_hz * t) * 0.16 * math.exp(-st_local * 2.2)
                else:
                    arp_s = (math.sin(2.0 * math.pi * arp_hz * t) + 0.28 * math.sin(4.0 * math.pi * arp_hz * t)) * 0.24 * arp_env

                drum = 0.0
                if has_drums:
                    b_pos = bt % beat_sec
                    beat_num = int(bt / beat_sec) % 4
                    if (genre == "techno") or (beat_num in (0, 2)):
                        if b_pos < 0.14:
                            k_freq = 125.0 * math.exp(-b_pos * 26.0) + 42.0
                            drum += math.sin(2.0 * math.pi * k_freq * b_pos) * math.exp(-b_pos * 18.0) * 0.48
                    if beat_num in (1, 3) and b_pos < 0.12:
                        drum += rng.uniform(-1.0, 1.0) * math.exp(-b_pos * 28.0) * (0.22 if genre == "lofi" else 0.32)
                    if st_local < 0.035:
                        drum += rng.uniform(-1.0, 1.0) * math.exp(-st_local * 90.0) * 0.10

                left[i] = pad_l * 0.42 + bass_s + arp_s * 0.72 + drum
                right[i] = pad_r * 0.42 + bass_s + arp_s * 0.52 + drum

        delay_samp = int(0.24 * sr)
        for i in range(delay_samp, n_samples):
            left[i] += right[i - delay_samp] * 0.22
            right[i] += left[i - delay_samp] * 0.20

    fade = min(int(0.45 * sr), n_samples // 5)
    for i in range(fade):
        g = i / max(1, fade)
        left[i] *= g
        right[i] *= g
        left[n_samples - 1 - i] *= g
        right[n_samples - 1 - i] *= g

    peak = max(1e-6, max(max(abs(x) for x in left), max(abs(x) for x in right)))
    scale = 29000.0 / peak
    pcm = bytearray()
    for l_val, r_val in zip(left, right):
        il = max(-32767, min(32767, int(l_val * scale)))
        ir = max(-32767, min(32767, int(r_val * scale)))
        pcm += struct.pack("<hh", il, ir)

    tmp_wav = os.path.join(tempfile.gettempdir(), f"hsynth_{uuid.uuid4().hex[:8]}.wav")
    try:
        with wave.open(tmp_wav, "wb") as wf:
            wf.setnchannels(2)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(bytes(pcm))
        with open(tmp_wav, "rb") as fh:
            return fh.read()
    finally:
        if os.path.isfile(tmp_wav):
            try:
                os.remove(tmp_wav)
            except OSError:
                pass


def _comfy_pick_checkpoint(client: httpx.Client, base: str, preferred: str = "") -> str:
    if preferred:
        return preferred
    try:
        r = client.get(base + "/object_info/CheckpointLoaderSimple")
        if r.status_code == 200:
            info = r.json()
            names = info.get("CheckpointLoaderSimple", {}).get("input", {}).get("required", {}).get("ckpt_name", [[]])[0]
            if isinstance(names, list) and names:
                return str(names[0])
    except Exception:
        pass
    return "v1-5-pruned-emaonly.safetensors"


def _comfy_run_and_download(
    base: str,
    workflow: Dict[str, Any],
    media_key: str = "images",
    timeout_sec: int = 240,
) -> tuple[bytes, str]:
    client_id = uuid.uuid4().hex
    with httpx.Client(timeout=30.0) as client:
        r = client.post(base + "/prompt", json={"prompt": workflow, "client_id": client_id})
        if r.status_code >= 400:
            raise RuntimeError(f"ComfyUI HTTP {r.status_code}: {r.text[:260]}")
        prompt_id = r.json().get("prompt_id")
        if not prompt_id:
            raise RuntimeError("ComfyUI не вернул prompt_id")

        deadline = time.time() + timeout_sec
        while time.time() < deadline:
            time.sleep(1.0)
            hr = client.get(base + f"/history/{prompt_id}")
            if hr.status_code != 200:
                continue
            hdata = hr.json()
            entry = hdata.get(prompt_id)
            if not entry:
                continue
            outputs = entry.get("outputs") or {}
            for _node_id, node_out in outputs.items():
                for candidate_key in (media_key, "gifs", "videos", "audio", "images"):
                    arr = node_out.get(candidate_key)
                    if isinstance(arr, list) and arr:
                        meta = arr[0]
                        fn = meta.get("filename")
                        sub = meta.get("subfolder", "")
                        ftype = meta.get("type", "output")
                        if fn:
                            vr = client.get(base + "/view", params={"filename": fn, "subfolder": sub, "type": ftype})
                            vr.raise_for_status()
                            return vr.content, fn
            status_obj = entry.get("status") or {}
            if status_obj.get("status_str") == "error":
                raise RuntimeError("ComfyUI сообщил об ошибке выполнения графа")
        raise RuntimeError(f"Таймаут ожидания ComfyUI ({timeout_sec} с)")


def generate_image(params: Dict[str, Any]) -> Dict[str, Any]:
    prompt = str(params.get("prompt") or "").strip()
    if not prompt:
        raise ValueError("Введите описание изображения (промпт)")
    neg = str(params.get("negative_prompt") or "blurry, low quality, deformed, watermark").strip()
    engine = str(params.get("engine") or "auto").strip().lower()
    width = max(256, min(1536, int(params.get("width") or 768)))
    height = max(256, min(1536, int(params.get("height") or 768)))
    steps = max(4, min(50, int(params.get("steps") or 20)))
    seed = int(params.get("seed") if params.get("seed") not in (None, "", -1) else random.randint(1, 2_000_000_000))
    model_name = str(params.get("model") or "").strip()

    svcs = get_media_config()
    if engine == "auto":
        for cand in ("comfyui", "sd_webui", "fooocus", "pollinations"):
            if probe_service(cand, svcs[cand]).get("online"):
                engine = cand
                break

    svc = svcs.get(engine)
    if not svc:
        raise ValueError(f"Неизвестный движок изображений: {engine}")
    base = (svc.get("url") or "").rstrip("/")
    proc = event_bus.spawn_process("ARTIFACT", f"IMG · {engine}", f"Генерация изображения: {prompt[:60]}", "IMAGE GEN")

    try:
        img_bytes: bytes = b""
        ext = "png"

        if engine == "pollinations":
            pol_model = model_name or "flux"
            url = f"{base}/prompt/{quote(prompt)}?width={width}&height={height}&seed={seed}&model={quote(pol_model)}&nologo=true"
            with httpx.Client(timeout=90.0, follow_redirects=True) as client:
                r = client.get(url)
                if r.status_code >= 400:
                    raise RuntimeError(f"Pollinations HTTP {r.status_code}")
                ctype = (r.headers.get("content-type") or "").lower()
                if "jpeg" in ctype or "jpg" in ctype:
                    ext = "jpg"
                elif "webp" in ctype:
                    ext = "webp"
                img_bytes = r.content

        elif engine == "sd_webui":
            payload = {
                "prompt": prompt,
                "negative_prompt": neg,
                "width": width,
                "height": height,
                "steps": steps,
                "seed": seed,
            }
            with httpx.Client(timeout=240.0) as client:
                r = client.post(base + "/sdapi/v1/txt2img", json=payload, headers=_auth_headers(svc))
                if r.status_code >= 400:
                    raise RuntimeError(f"SD WebUI HTTP {r.status_code}: {r.text[:240]}")
                imgs = r.json().get("images") or []
                if not imgs:
                    raise RuntimeError("SD WebUI не вернул изображение")
                img_bytes = base64.b64decode(imgs[0].split(",", 1)[-1])

        elif engine == "fooocus":
            payload = {
                "prompt": prompt,
                "negative_prompt": neg,
                "image_seed": seed,
                "async_process": False,
            }
            with httpx.Client(timeout=240.0) as client:
                r = client.post(base + "/v1/generation/text-to-image", json=payload, headers=_auth_headers(svc))
                if r.status_code >= 400:
                    raise RuntimeError(f"Fooocus HTTP {r.status_code}: {r.text[:240]}")
                arr = r.json()
                first = arr[0] if isinstance(arr, list) and arr else {}
                if first.get("base64"):
                    img_bytes = base64.b64decode(first["base64"])
                elif first.get("url"):
                    ir = client.get(first["url"])
                    ir.raise_for_status()
                    img_bytes = ir.content
                else:
                    raise RuntimeError("Fooocus не вернул файл изображения")

        elif engine == "comfyui":
            with httpx.Client(timeout=15.0) as client:
                ckpt = _comfy_pick_checkpoint(client, base, model_name)
            workflow = {
                "3": {
                    "class_type": "KSampler",
                    "inputs": {
                        "seed": seed,
                        "steps": steps,
                        "cfg": 7.0,
                        "sampler_name": "euler",
                        "scheduler": "normal",
                        "denoise": 1.0,
                        "model": ["4", 0],
                        "positive": ["6", 0],
                        "negative": ["7", 0],
                        "latent_image": ["5", 0],
                    },
                },
                "4": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": ckpt}},
                "5": {"class_type": "EmptyLatentImage", "inputs": {"width": width, "height": height, "batch_size": 1}},
                "6": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt, "clip": ["4", 1]}},
                "7": {"class_type": "CLIPTextEncode", "inputs": {"text": neg, "clip": ["4", 1]}},
                "8": {"class_type": "VAEDecode", "inputs": {"samples": ["3", 0], "vae": ["4", 2]}},
                "9": {"class_type": "SaveImage", "inputs": {"filename_prefix": "HELIOS", "images": ["8", 0]}},
            }
            img_bytes, remote_fn = _comfy_run_and_download(base, workflow, media_key="images")
            if "." in remote_fn:
                ext = remote_fn.rsplit(".", 1)[-1].lower()

        if not img_bytes or len(img_bytes) < 128:
            raise RuntimeError("Получен пустой ответ изображения")

        _ensure_media_dir()
        fname = f"img_{engine}_{uuid.uuid4().hex[:8]}.{ext}"
        with open(os.path.join(MEDIA_OUT_DIR, fname), "wb") as fh:
            fh.write(img_bytes)
        rec = _record_gallery_item("image", svc["name"], prompt, fname, {"width": width, "height": height, "seed": seed})
        event_bus.update_process(proc["id"], progress=100, status="DONE", code=f"Сохранено: {fname} ({rec['size_kb']} КБ)")
        return {"ok": True, "item": rec}
    except Exception as exc:
        event_bus.update_process(proc["id"], progress=100, status="ERROR", code=str(exc))
        raise RuntimeError(f"Ошибка генерации изображения ({svc['name']}): {exc}")


def _substitute_workflow_tokens(raw_json: str, values: Dict[str, Any]) -> Dict[str, Any]:
    txt = raw_json
    for k, v in values.items():
        placeholder = "{{" + k + "}}"
        if isinstance(v, (int, float)):
            txt = txt.replace(f'"{placeholder}"', str(v)).replace(placeholder, str(v))
        else:
            escaped = json.dumps(str(v), ensure_ascii=False)[1:-1]
            txt = txt.replace(placeholder, escaped)
    return json.loads(txt)


def generate_music(params: Dict[str, Any]) -> Dict[str, Any]:
    prompt = str(params.get("prompt") or "").strip()
    if not prompt:
        raise ValueError("Введите описание музыки или звукового эффекта")
    req_engine = str(params.get("engine") or "auto").strip().lower()
    duration = max(3, min(120, int(params.get("duration") or 12)))
    seed = int(params.get("seed") if params.get("seed") not in (None, "", -1) else random.randint(1, 2_000_000_000))
    custom_wf = str(params.get("workflow_json") or "").strip()

    svcs = get_media_config()
    engine = req_engine
    if engine == "auto":
        if probe_service("music_server", svcs["music_server"]).get("online"):
            engine = "music_server"
        elif custom_wf and probe_service("comfyui", svcs["comfyui"]).get("online"):
            engine = "comfyui"
        else:
            engine = "helios_synth"

    svc = svcs.get(engine)
    if not svc:
        raise ValueError(f"Неизвестный музыкальный движок: {engine}")
    base = (svc.get("url") or "").rstrip("/")
    proc = event_bus.spawn_process("ARTIFACT", f"MUSIC · {engine}", f"Музыка/SFX ({duration}с): {prompt[:50]}", "AUDIO GEN")

    try:
        audio_bytes = b""
        ext = "wav"
        used_name = svc["name"]

        if engine == "helios_synth":
            audio_bytes = _synthesize_offline_music_or_sfx(prompt, duration=duration, seed=seed)
            ext = "wav"
        elif engine == "comfyui":
            wf_str = custom_wf or str(svc.get("workflow_json") or "").strip()
            if not wf_str:
                raise RuntimeError("Для генерации музыки через ComfyUI вставьте API-граф (JSON с {{PROMPT}} и {{DURATION}}) или выберите движок «Авто» / «Встроенный синтезатор».")
            wf = _substitute_workflow_tokens(wf_str, {"PROMPT": prompt, "DURATION": duration, "SEED": seed})
            audio_bytes, remote_fn = _comfy_run_and_download(base, wf, media_key="audio", timeout_sec=300)
            if "." in remote_fn:
                ext = remote_fn.rsplit(".", 1)[-1].lower()
        else:
            payload = {"prompt": prompt, "duration": duration, "seed": seed, "lyrics": str(params.get("lyrics") or "")}
            headers = {"Content-Type": "application/json", **_auth_headers(svc)}
            last_err = "Сервер не отвечает"
            with httpx.Client(timeout=300.0) as client:
                for ep in ("/api/generate", "/generate", "/v1/audio/generations"):
                    try:
                        r = client.post(base + ep, json=payload, headers=headers)
                        if r.status_code == 404:
                            continue
                        if r.status_code >= 400:
                            last_err = f"HTTP {r.status_code}: {r.text[:200]}"
                            continue
                        ctype = (r.headers.get("content-type") or "").lower()
                        if "audio" in ctype or "octet-stream" in ctype:
                            audio_bytes = r.content
                            if "mpeg" in ctype or "mp3" in ctype:
                                ext = "mp3"
                            elif "flac" in ctype:
                                ext = "flac"
                            break
                        data = r.json()
                        if data.get("audio_base64"):
                            audio_bytes = base64.b64decode(data["audio_base64"])
                            break
                        if data.get("audio_url") or data.get("url"):
                            au = data.get("audio_url") or data.get("url")
                            if au.startswith("/"):
                                au = base + au
                            ar = client.get(au, headers=_auth_headers(svc))
                            ar.raise_for_status()
                            audio_bytes = ar.content
                            break
                    except Exception as exc:
                        last_err = str(exc)
            if not audio_bytes:
                if req_engine == "auto":
                    audio_bytes = _synthesize_offline_music_or_sfx(prompt, duration=duration, seed=seed)
                    used_name = svcs["helios_synth"]["name"]
                    engine = "helios_synth"
                else:
                    raise RuntimeError(f"Не удалось получить аудио от {base} ({last_err}). Запустите ACE-Step / MusicGen или выберите движок «Авто» / «Встроенный синтезатор».")

        _ensure_media_dir()
        fname = f"music_{engine}_{uuid.uuid4().hex[:8]}.{ext}"
        with open(os.path.join(MEDIA_OUT_DIR, fname), "wb") as fh:
            fh.write(audio_bytes)
        rec = _record_gallery_item("audio", used_name, prompt, fname, {"duration": duration, "seed": seed})
        event_bus.update_process(proc["id"], progress=100, status="DONE", code=f"Сохранено: {fname} ({rec['size_kb']} КБ)")
        return {"ok": True, "item": rec}
    except Exception as exc:
        event_bus.update_process(proc["id"], progress=100, status="ERROR", code=str(exc))
        raise RuntimeError(f"Ошибка генерации музыки ({svc['name']}): {exc}")


def generate_video(params: Dict[str, Any]) -> Dict[str, Any]:
    prompt = str(params.get("prompt") or "").strip()
    if not prompt:
        raise ValueError("Введите описание сцены для видео")
    neg = str(params.get("negative_prompt") or "blurry, flickering, distorted, low quality").strip()
    engine = str(params.get("engine") or "comfyui").strip().lower()
    width = max(256, min(1280, int(params.get("width") or 512)))
    height = max(256, min(1280, int(params.get("height") or 512)))
    frames = max(9, min(161, int(params.get("frames") or 33)))
    seed = int(params.get("seed") if params.get("seed") not in (None, "", -1) else random.randint(1, 2_000_000_000))
    custom_wf = str(params.get("workflow_json") or "").strip()

    svcs = get_media_config()
    svc = svcs.get(engine)
    if not svc:
        raise ValueError(f"Неизвестный видео-движок: {engine}")
    base = (svc.get("url") or "").rstrip("/")
    proc = event_bus.spawn_process("ARTIFACT", f"VIDEO · {engine}", f"Видео ({frames} к.): {prompt[:50]}", "VIDEO GEN")

    try:
        vid_bytes = b""
        ext = "mp4"
        if engine == "comfyui":
            wf_str = custom_wf or str(svc.get("workflow_json") or "").strip()
            if not wf_str:
                raise RuntimeError("Вставьте API-граф ComfyUI (JSON для Wan 2.1 / LTX-Video / CogVideoX с метками {{PROMPT}}, {{WIDTH}}, {{HEIGHT}}, {{FRAMES}}, {{SEED}}) в поле графа ниже.")
            wf = _substitute_workflow_tokens(
                wf_str,
                {"PROMPT": prompt, "NEGATIVE": neg, "WIDTH": width, "HEIGHT": height, "FRAMES": frames, "SEED": seed},
            )
            vid_bytes, remote_fn = _comfy_run_and_download(base, wf, media_key="gifs", timeout_sec=600)
            if "." in remote_fn:
                ext = remote_fn.rsplit(".", 1)[-1].lower()
        else:
            payload = {"prompt": prompt, "negative_prompt": neg, "width": width, "height": height, "frames": frames, "seed": seed}
            headers = {"Content-Type": "application/json", **_auth_headers(svc)}
            last_err = "Сервер не отвечает"
            with httpx.Client(timeout=600.0) as client:
                for ep in ("/api/generate", "/generate", "/v1/videos/generations"):
                    try:
                        r = client.post(base + ep, json=payload, headers=headers)
                        if r.status_code == 404:
                            continue
                        if r.status_code >= 400:
                            last_err = f"HTTP {r.status_code}: {r.text[:200]}"
                            continue
                        ctype = (r.headers.get("content-type") or "").lower()
                        if "video" in ctype or "octet-stream" in ctype:
                            vid_bytes = r.content
                            if "webm" in ctype:
                                ext = "webm"
                            break
                        data = r.json()
                        if data.get("video_base64"):
                            vid_bytes = base64.b64decode(data["video_base64"])
                            break
                        if data.get("video_url") or data.get("url"):
                            vu = data.get("video_url") or data.get("url")
                            if vu.startswith("/"):
                                vu = base + vu
                            vr = client.get(vu, headers=_auth_headers(svc))
                            vr.raise_for_status()
                            vid_bytes = vr.content
                            break
                    except Exception as exc:
                        last_err = str(exc)
            if not vid_bytes:
                raise RuntimeError(f"Не удалось получить видео от {base} ({last_err}). Убедитесь, что Wan2GP / LTX-Video / ComfyUI запущен.")

        _ensure_media_dir()
        fname = f"video_{engine}_{uuid.uuid4().hex[:8]}.{ext}"
        with open(os.path.join(MEDIA_OUT_DIR, fname), "wb") as fh:
            fh.write(vid_bytes)
        rec = _record_gallery_item("video", svc["name"], prompt, fname, {"width": width, "height": height, "frames": frames, "seed": seed})
        event_bus.update_process(proc["id"], progress=100, status="DONE", code=f"Сохранено: {fname} ({rec['size_kb']} КБ)")
        return {"ok": True, "item": rec}
    except Exception as exc:
        event_bus.update_process(proc["id"], progress=100, status="ERROR", code=str(exc))
        raise RuntimeError(f"Ошибка генерации видео ({svc['name']}): {exc}")
