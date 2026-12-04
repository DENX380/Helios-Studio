import json
import os
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
import uuid
from typing import Any, Dict, List, Optional

import httpx

from backend.config import DATA_DIR, DEFAULT_LAB_DIR, NO_WINDOW, atomic_write_json, load_config, read_json
from backend.event_bus import event_bus
from backend.providers import CancelToken, list_ollama_models, unload_all_ollama_models

OLLAMA_BASE_DIR = os.path.join(os.path.expanduser("~"), "AppData", "Local", "Programs", "Ollama")
OLLAMA_EXE = os.path.join(OLLAMA_BASE_DIR, "ollama.exe")
OLLAMA_LIB_DIR = os.path.join(OLLAMA_BASE_DIR, "lib", "ollama")
GGUF_OUT_DIR = os.path.join(DATA_DIR, "gguf")
OFFLOAD_DIR = os.path.join(DATA_DIR, "disk_offload")
SAVED_MODELS_DIR = os.path.join(DATA_DIR, "saved_models")
PROFILES_FILE = os.path.join(DATA_DIR, "big_profiles.json")
BIG_ENGINE_PORT = 8750

CYR_TRANS = {
    "а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "е": "e", "ё": "e",
    "ж": "zh", "з": "z", "и": "i", "й": "y", "к": "k", "л": "l", "м": "m",
    "н": "n", "о": "o", "п": "p", "р": "r", "с": "s", "т": "t", "у": "u",
    "ф": "f", "х": "h", "ц": "ts", "ч": "ch", "ш": "sh", "щ": "sch",
    "ъ": "", "ы": "y", "ь": "", "э": "e", "ю": "yu", "я": "ya",
}


def sanitize_model_slug(name: str) -> str:
    low = (name or "").strip().lower()
    mapped = "".join(CYR_TRANS.get(ch, ch) for ch in low)
    slug = re.sub(r"[^a-z0-9._-]+", "-", mapped).strip("-._")
    if not slug:
        slug = f"helios-model-{uuid.uuid4().hex[:6]}"
    return slug[:48]


def summarize_config_badges(params: Dict[str, Any]) -> List[str]:
    badges: List[str] = []
    backend = str(params.get("backend", "vulkan")).upper()
    badges.append(backend)
    ctx = int(params.get("ctx_size", 4096) or 4096)
    badges.append(f"{ctx // 1024}K" if ctx >= 1024 and ctx % 1024 == 0 else str(ctx))
    kv_k = str(params.get("kv_k", "q8_0")).upper()
    if kv_k != "F16":
        badges.append(f"KV {kv_k.split('_')[0]}")
    if str(params.get("flash_attn", "on")).lower() == "on":
        badges.append("FA")
    if params.get("cpu_moe"):
        n_moe = int(params.get("n_cpu_moe", 0) or 0)
        badges.append(f"MoE:{n_moe}" if n_moe > 0 else "MoE RAM")
    spec = str(params.get("spec_type", "none")).lower()
    if spec != "none":
        badges.append("Speculative")
    lm = str(params.get("load_mode", "auto")).lower()
    if lm in ("mmap", "dio", "mmap+mlock"):
        badges.append(lm.upper())
    if params.get("rpc_nodes"):
        badges.append(f"RPC×{len(params['rpc_nodes'])}")
    return badges


def build_ollama_modelfile(
    from_target: str,
    params: Dict[str, Any],
    system_prompt: str = "",
    temperature: Optional[float] = None,
    sampling: Optional[Dict[str, Any]] = None,
) -> str:
    lines = [f"FROM {from_target}"]
    ctx = max(512, min(131072, int(params.get("ctx_size", 4096) or 4096)))
    lines.append(f"PARAMETER num_ctx {ctx}")
    backend = str(params.get("backend", "vulkan")).lower()
    ngl = int(params.get("ngl", 99) if params.get("ngl") is not None else 99)
    if backend == "cpu":
        lines.append("PARAMETER num_gpu 0")
    elif 0 <= ngl < 99:
        lines.append(f"PARAMETER num_gpu {ngl}")
    threads = int(params.get("threads", 0) or 0)
    if threads > 0:
        lines.append(f"PARAMETER num_thread {threads}")
    if temperature is not None:
        lines.append(f"PARAMETER temperature {round(float(temperature), 2)}")
    if isinstance(sampling, dict):
        for key in ("top_p", "min_p", "repeat_penalty", "top_k"):
            if sampling.get(key) is not None:
                val = int(sampling[key]) if key == "top_k" else round(float(sampling[key]), 3)
                lines.append(f"PARAMETER {key} {val}")
    sys_clean = (system_prompt or "").strip()
    if sys_clean:
        escaped = sys_clean.replace('"""', '\\"\\"\\"')
        lines.append(f'SYSTEM """{escaped}"""')
    return "\n".join(lines) + "\n"


def _quote_win_arg(arg: str) -> str:
    if any(ch in arg for ch in (' ', '\t', '&', '|', '(', ')', '^', '"')):
        return '"' + arg.replace('"', '\\"') + '"'
    return arg


def write_portable_bundle(slug: str, profile: Dict[str, Any], modelfile_text: str) -> Dict[str, str]:
    bundle_dir = os.path.join(SAVED_MODELS_DIR, slug)
    os.makedirs(bundle_dir, exist_ok=True)
    cmd, cwd, _ = build_llama_server_command(profile["params"], BIG_ENGINE_PORT)
    bins = find_llama_binaries()
    path_parts = [p for p in (bins.get("lib_dir"), cwd) if p]
    cmd_line = " ".join(_quote_win_arg(c) for c in cmd)

    bat_path = os.path.join(bundle_dir, f"Launch_{slug}.bat")
    bat_content = "\r\n".join([
        "@echo off",
        "chcp 65001 >nul",
        f"title HELIOS Model: {profile['name']}",
        f'set "PATH={";".join(path_parts)};%PATH%"',
        f'cd /d "{cwd}"',
        f"echo Starting {profile['name']} on http://127.0.0.1:{BIG_ENGINE_PORT}/v1 ...",
        cmd_line,
        "if errorlevel 1 pause",
        "",
    ])
    with open(bat_path, "w", encoding="utf-8") as fh:
        fh.write(bat_content)

    mf_path = os.path.join(bundle_dir, "Modelfile")
    with open(mf_path, "w", encoding="utf-8") as fh:
        fh.write(modelfile_text)

    manifest_path = os.path.join(bundle_dir, f"{slug}.helios.json")
    atomic_write_json(manifest_path, profile)
    return {
        "bundle_dir": bundle_dir,
        "bat_path": bat_path,
        "modelfile_path": mf_path,
        "manifest_path": manifest_path,
    }

QUANT_TYPES = [
    {"id": "Q4_K_M", "label": "Q4_K_M — Золотой стандарт (~4.8 bpw, баланс качества и размера)"},
    {"id": "IQ4_XS", "label": "IQ4_XS — I-Quant 4-bit (~4.25 bpw, компактнее на ~12%)"},
    {"id": "Q3_K_M", "label": "Q3_K_M — Среднее 3-bit сжатие (~3.9 bpw)"},
    {"id": "IQ3_XXS", "label": "IQ3_XXS — Сильное I-Quant сжатие (~3.06 bpw, для 14B–32B)"},
    {"id": "Q2_K", "label": "Q2_K — Экстремальное 2-bit сжатие (~2.6 bpw)"},
    {"id": "IQ2_XXS", "label": "IQ2_XXS — Ультра 2-bit (~2.06 bpw, 32B -> ~10 ГБ)"},
]

HF_CATALOG: List[Dict[str, Any]] = [
    {
        "id": "qwen25_coder_7b",
        "title": "Qwen 2.5 Coder 7B (Q4_K_M)",
        "repo": "Qwen/Qwen2.5-Coder-7B-Instruct-GGUF:Q4_K_M",
        "size_hint": "~4.7 ГБ",
        "preset": "balanced_auto",
        "tag": "КОД · 8 ГБ GPU",
        "desc": "Помещается целиком в 8 ГБ видеопамяти. Быстрая и точная модель для программирования.",
    },
    {
        "id": "qwen3_8b",
        "title": "Qwen 3 8B (Q4_K_M)",
        "repo": "unsloth/Qwen3-8B-GGUF:Q4_K_M",
        "size_hint": "~5.0 ГБ",
        "preset": "balanced_auto",
        "tag": "УНИВЕРСАЛЬНАЯ · 8 ГБ",
        "desc": "Отличный русский язык, инструменты и рассуждение. Полностью влезает на GPU.",
    },
    {
        "id": "qwen25_coder_14b",
        "title": "Qwen 2.5 Coder 14B (IQ4_XS)",
        "repo": "unsloth/Qwen2.5-Coder-14B-Instruct-GGUF:IQ4_XS",
        "size_hint": "~8.1 ГБ",
        "preset": "hybrid_gpu_ram",
        "tag": "ГИБРИД GPU+RAM",
        "desc": "Тяжёлая 14B модель для сложной архитектуры — распределяется между GPU и ОЗУ.",
    },
    {
        "id": "qwen3_30b_moe",
        "title": "Qwen 3 30B-A3B MoE (IQ4_XS)",
        "repo": "unsloth/Qwen3-30B-A3B-GGUF:IQ4_XS",
        "size_hint": "~16.4 ГБ",
        "preset": "moe_8gb",
        "tag": "MoE 30B · 32 ГБ RAM",
        "desc": "30B знаний при скорости 3B! Эксперты хранятся в ОЗУ, Attention на видеокарте.",
    },
    {
        "id": "gemma3_12b",
        "title": "Gemma 3 12B (Q4_K_M)",
        "repo": "unsloth/gemma-3-12b-it-GGUF:Q4_K_M",
        "size_hint": "~7.3 ГБ",
        "preset": "hybrid_gpu_ram",
        "tag": "ТЕКСТ + КОД · 12B",
        "desc": "Сбалансированная 12B модель с сильным русским языком в гибридном режиме.",
    },
    {
        "id": "qwen3_32b_iq3",
        "title": "Qwen 3 32B (IQ3_XXS)",
        "repo": "unsloth/Qwen3-32B-GGUF:IQ3_XXS",
        "size_hint": "~13.8 ГБ",
        "preset": "nvme_mmap",
        "tag": "32B СЖАТАЯ I-QUANT",
        "desc": "Плотная 32B модель, сжатая до 3 бит — запуск через гибрид + SSD mmap.",
    },
]

BIG_PRESETS: Dict[str, Dict[str, Any]] = {
    "balanced_auto": {
        "title": "Авто-оптимум (Рекомендуется)",
        "badge": "БЫСТРЫЙ СТАРТ",
        "desc": "GPU Vulkan (без вылетов cuBLAS), сжатие KV Q8 и автоподбор слоёв под вашу видеокарту",
        "when": "Для любых моделей 4B–12B на каждый день",
        "backend": "vulkan",
        "ngl": 99,
        "cpu_moe": False,
        "n_cpu_moe": 0,
        "flash_attn": "on",
        "kv_k": "q8_0",
        "kv_v": "q8_0",
        "ctx_size": 4096,
        "load_mode": "auto",
        "fit": "on",
        "spec_type": "none",
    },
    "moe_8gb": {
        "title": "MoE-офлоад (30B на 8 ГБ)",
        "badge": "ДЛЯ MoE-МОДЕЛЕЙ",
        "desc": "Attention + KV-кэш на GPU, эксперты MoE в ОЗУ (Qwen3-30B-A3B, Mixtral, DeepSeek)",
        "when": "Когда у модели в названии есть MoE / A3B / 8x7B",
        "backend": "vulkan",
        "ngl": 99,
        "cpu_moe": True,
        "n_cpu_moe": 0,
        "flash_attn": "on",
        "kv_k": "q8_0",
        "kv_v": "q8_0",
        "ctx_size": 8192,
        "load_mode": "mmap",
        "fit": "on",
        "spec_type": "none",
    },
    "hybrid_gpu_ram": {
        "title": "Гибрид GPU + ОЗУ",
        "badge": "МОДЕЛИ 12B–32B",
        "desc": "Делит слои плотной тяжёлой модели между видеокартой и оперативной памятью (--fit on)",
        "when": "Когда файл модели больше свободной VRAM",
        "backend": "vulkan",
        "ngl": 24,
        "cpu_moe": False,
        "n_cpu_moe": 0,
        "flash_attn": "on",
        "kv_k": "q8_0",
        "kv_v": "q8_0",
        "ctx_size": 4096,
        "load_mode": "mmap",
        "fit": "on",
        "spec_type": "none",
    },
    "kv_compressed": {
        "title": "Длинный контекст (16K)",
        "badge": "ЭКОНОМИЯ VRAM ×4",
        "desc": "KV-кэш в Q4_0 + Flash Attention — влезает в 4 раза больше текста и кода на 8 ГБ GPU",
        "when": "Для чтения больших файлов и длинных диалогов",
        "backend": "vulkan",
        "ngl": 99,
        "cpu_moe": False,
        "n_cpu_moe": 0,
        "flash_attn": "on",
        "kv_k": "q4_0",
        "kv_v": "q4_0",
        "ctx_size": 16384,
        "load_mode": "auto",
        "fit": "on",
        "spec_type": "none",
    },
    "speculative_ngram": {
        "title": "Ускорение (Speculative)",
        "badge": "×1.5–2 СКОРОСТЬ",
        "desc": "Предсказывает повторяющиеся фрагменты кода (ngram-simple) без потери качества",
        "when": "Для ускорения рефакторинга и генерации кода",
        "backend": "vulkan",
        "ngl": 99,
        "cpu_moe": False,
        "n_cpu_moe": 0,
        "flash_attn": "on",
        "kv_k": "q8_0",
        "kv_v": "q8_0",
        "ctx_size": 4096,
        "load_mode": "auto",
        "fit": "on",
        "spec_type": "ngram-simple",
        "spec_draft_n_max": 6,
    },
    "nvme_mmap": {
        "title": "Стриминг с SSD (mmap)",
        "badge": "МОДЕЛЬ > ОЗУ",
        "desc": "Подгружает слои напрямую с диска по мере генерации, экономя RAM и VRAM",
        "when": "Когда модель огромная (30B–70B) и не лезет в ОЗУ",
        "backend": "vulkan",
        "ngl": 16,
        "cpu_moe": False,
        "n_cpu_moe": 0,
        "flash_attn": "on",
        "kv_k": "q4_0",
        "kv_v": "q4_0",
        "ctx_size": 2048,
        "load_mode": "mmap",
        "fit": "on",
        "spec_type": "none",
    },
}


def find_llama_binaries() -> Dict[str, Optional[str]]:
    from backend.imatrix_manager import find_imatrix_exe

    server_exe = os.path.join(OLLAMA_LIB_DIR, "llama-server.exe")
    quant_exe = os.path.join(OLLAMA_LIB_DIR, "llama-quantize.exe")
    cuda_v12 = os.path.join(OLLAMA_LIB_DIR, "cuda_v12")
    cuda_v13 = os.path.join(OLLAMA_LIB_DIR, "cuda_v13")
    cuda_dir = cuda_v12 if os.path.isdir(cuda_v12) else (cuda_v13 if os.path.isdir(cuda_v13) else None)
    vulkan_dir = os.path.join(OLLAMA_LIB_DIR, "vulkan")
    return {
        "lib_dir": OLLAMA_LIB_DIR if os.path.isdir(OLLAMA_LIB_DIR) else None,
        "llama_server": server_exe if os.path.isfile(server_exe) else None,
        "llama_quantize": quant_exe if os.path.isfile(quant_exe) else None,
        "llama_imatrix": find_imatrix_exe(),
        "cuda_dir": cuda_dir,
        "vulkan_dir": vulkan_dir if os.path.isdir(vulkan_dir) else None,
    }


_HW_MEM_CACHE: Dict[str, Any] = {"ts": 0.0, "val": (8.0, 16.0)}


def _quick_vram_ram_gb() -> tuple[float, float]:
    now = time.time()
    if now - _HW_MEM_CACHE["ts"] < 60.0 and _HW_MEM_CACHE["ts"] > 0.0:
        return _HW_MEM_CACHE["val"]
    vram_gb = 8.0
    ram_gb = 16.0
    try:
        import psutil
        ram_gb = round(psutil.virtual_memory().total / (1024 ** 3), 1)
    except Exception:
        pass
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
            text=True,
            timeout=2.5,
            stderr=subprocess.DEVNULL,
            creationflags=NO_WINDOW,
        ).strip()
        if out:
            vram_gb = round(float(out.splitlines()[0].strip()) / 1024.0, 1)
    except Exception:
        pass
    _HW_MEM_CACHE["ts"] = now
    _HW_MEM_CACHE["val"] = (vram_gb, ram_gb)
    return vram_gb, ram_gb


def _classify_model_fit(name: str, size_gb: float, vram_gb: float, ram_gb: float) -> Dict[str, Any]:
    low = name.lower()
    is_moe = any(k in low for k in ("moe", "a3b", "a22b", "8x7b", "8x22b", "mixtral", "30b-a", "gpt-oss"))
    if size_gb <= max(2.0, vram_gb - 1.6):
        return {
            "fit_level": "ideal",
            "fit_badge": "Влезет в GPU",
            "suggested_preset": "balanced_auto",
            "is_moe": is_moe,
        }
    if is_moe and size_gb <= ram_gb * 0.72:
        return {
            "fit_level": "moe",
            "fit_badge": "MoE: GPU + ОЗУ",
            "suggested_preset": "moe_8gb",
            "is_moe": True,
        }
    if size_gb <= vram_gb + ram_gb * 0.45:
        return {
            "fit_level": "hybrid",
            "fit_badge": "Гибрид GPU + ОЗУ",
            "suggested_preset": "hybrid_gpu_ram",
            "is_moe": is_moe,
        }
    return {
        "fit_level": "heavy",
        "fit_badge": "SSD mmap / сжатие",
        "suggested_preset": "nvme_mmap",
        "is_moe": is_moe,
    }


def _extract_blob_from_manifest(man: Dict[str, Any], blobs_root: str) -> Optional[str]:
    layers = man.get("layers") or []
    model_layer = next((l for l in layers if "model" in str(l.get("mediaType", ""))), None)
    if model_layer:
        digest = str(model_layer.get("digest", "")).replace(":", "-")
        blob_path = os.path.normpath(os.path.join(blobs_root, digest))
        if os.path.isfile(blob_path):
            return blob_path
    sub_manifests = man.get("manifests") or []
    gguf_entry = next((m for m in sub_manifests if m.get("format") == "gguf" or m.get("runner") == "llamacpp"), None)
    if gguf_entry:
        sub_digest = str(gguf_entry.get("digest", "")).replace(":", "-")
        sub_path = os.path.normpath(os.path.join(blobs_root, sub_digest))
        if os.path.isfile(sub_path):
            try:
                with open(sub_path, "r", encoding="utf-8") as fh:
                    sub_man = json.load(fh)
                return _extract_blob_from_manifest(sub_man, blobs_root)
            except Exception:
                return None
    return None


def discover_local_ggufs() -> List[Dict[str, Any]]:
    os.makedirs(GGUF_OUT_DIR, exist_ok=True)
    vram_gb, ram_gb = _quick_vram_ram_gb()
    found: List[Dict[str, Any]] = []
    seen_paths = set()

    cfg = load_config()
    lab_dir = cfg.get("lab_dir") or DEFAULT_LAB_DIR

    ollama_roots = []
    env_ollama = os.environ.get("OLLAMA_MODELS")
    if env_ollama:
        ollama_roots.append(env_ollama)
    ollama_roots.append(os.path.join(os.path.expanduser("~"), ".ollama", "models"))
    for drv in ("D:\\", "E:\\"):
        if os.path.isdir(os.path.join(drv, "blobs")) and (
            os.path.isdir(os.path.join(drv, "manifests")) or os.path.isdir(os.path.join(drv, "manifests-v2"))
        ):
            ollama_roots.append(drv)

    for root in ollama_roots:
        blobs_root = os.path.join(root, "blobs")
        if not os.path.isdir(blobs_root):
            continue
        for man_dir_name in ("manifests-v2", "manifests"):
            man_root = os.path.join(root, man_dir_name)
            if not os.path.isdir(man_root):
                continue
            for cur, _, files in os.walk(man_root):
                for fname in files:
                    fpath = os.path.join(cur, fname)
                    try:
                        with open(fpath, "r", encoding="utf-8") as fh:
                            man = json.load(fh)
                        blob_path = _extract_blob_from_manifest(man, blobs_root)
                        if not blob_path or blob_path in seen_paths:
                            continue
                        seen_paths.add(blob_path)
                        rel = os.path.relpath(fpath, man_root).replace("\\", "/")
                        parts = rel.split("/")
                        label_name = f"{parts[-2]}:{parts[-1]}" if len(parts) >= 2 else rel
                        size_gb = round(os.path.getsize(blob_path) / (1024 ** 3), 2)
                        fit = _classify_model_fit(label_name, size_gb, vram_gb, ram_gb)
                        found.append({
                            "label": f"[Ollama] {label_name} ({size_gb} ГБ)",
                            "name": label_name,
                            "path": blob_path,
                            "size_gb": size_gb,
                            "source": "ollama",
                            "source_label": "Ollama",
                            **fit,
                        })
                    except Exception:
                        continue

    scan_dirs = [
        (GGUF_OUT_DIR, "GGUF / HF", True),
        (os.path.join(lab_dir, "data", "merged"), "Lab Merged", True),
        (os.path.join(lab_dir, "data", "mixer"), "Lab Mixer", True),
        (os.path.join(os.path.expanduser("~"), "Downloads"), "Загрузки", False),
    ]
    for base, src_label, recursive in scan_dirs:
        if not os.path.isdir(base):
            continue
        if recursive:
            walker = os.walk(base)
        else:
            try:
                walker = [(base, [], os.listdir(base))]
            except OSError:
                walker = []
        for cur, _, files in walker:
            for fname in sorted(files):
                if not fname.lower().endswith(".gguf"):
                    continue
                full = os.path.normpath(os.path.join(cur, fname))
                if full in seen_paths or not os.path.isfile(full):
                    continue
                seen_paths.add(full)
                size_gb = round(os.path.getsize(full) / (1024 ** 3), 2)
                fit = _classify_model_fit(fname, size_gb, vram_gb, ram_gb)
                found.append({
                    "label": f"[{src_label}] {fname} ({size_gb} ГБ)",
                    "name": fname,
                    "path": full,
                    "size_gb": size_gb,
                    "source": "local_gguf",
                    "source_label": src_label,
                    **fit,
                })

    return sorted(found, key=lambda x: x["size_gb"])


def _resolve_hf_gguf_file(repo_spec: str) -> Dict[str, Any]:
    spec = repo_spec.strip()
    if ":" in spec:
        repo_id, quant_pref = spec.split(":", 1)
    else:
        repo_id, quant_pref = spec, "Q4_K_M"
    repo_id = repo_id.strip().strip("/")
    quant_pref = quant_pref.strip()

    api_url = f"https://huggingface.co/api/models/{repo_id}"
    with httpx.Client(timeout=20.0, follow_redirects=True) as client:
        r = client.get(api_url)
        if r.status_code == 404:
            raise RuntimeError(f"Репозиторий не найден на Hugging Face: {repo_id}")
        r.raise_for_status()
        meta = r.json()

    siblings = meta.get("siblings") or []
    ggufs = [
        s.get("rfilename", "")
        for s in siblings
        if str(s.get("rfilename", "")).lower().endswith(".gguf")
        and "mmproj" not in str(s.get("rfilename", "")).lower()
        and "-00002-of-" not in str(s.get("rfilename", "")).lower()
        and "-00003-of-" not in str(s.get("rfilename", "")).lower()
    ]
    if not ggufs:
        raise RuntimeError(f"В репозитории {repo_id} не найдены .gguf файлы")

    chosen = None
    qp_low = quant_pref.lower()
    for g in ggufs:
        if qp_low in g.lower() and "-00001-of-" not in g.lower():
            chosen = g
            break
    if not chosen:
        for g in ggufs:
            if qp_low in g.lower():
                chosen = g
                break
    if not chosen:
        for fallback in ("q4_k_m", "iq4_xs", "q4_k_s", "q4_0", "q3_k_m"):
            chosen = next((g for g in ggufs if fallback in g.lower()), None)
            if chosen:
                break
    if not chosen:
        chosen = ggufs[0]

    url = f"https://huggingface.co/{repo_id}/resolve/main/{chosen}"
    safe_name = os.path.basename(chosen)
    return {"repo_id": repo_id, "filename": safe_name, "rfilename": chosen, "url": url}


def build_llama_server_command(params: Dict[str, Any], port: int = BIG_ENGINE_PORT) -> tuple[List[str], str, Dict[str, str]]:
    bins = find_llama_binaries()
    exe = bins["llama_server"]
    if not exe:
        raise RuntimeError("llama-server.exe не найден в папке Ollama")

    backend = str(params.get("backend", "vulkan")).lower()
    if backend == "vulkan" and bins["vulkan_dir"]:
        cwd = bins["vulkan_dir"]
    elif backend == "cuda" and bins["cuda_dir"]:
        cwd = bins["cuda_dir"]
    else:
        cwd = bins["lib_dir"] or os.path.dirname(exe)

    env = os.environ.copy()
    path_parts = [bins["lib_dir"] or ""]
    if backend == "vulkan" and bins["vulkan_dir"]:
        path_parts.append(bins["vulkan_dir"])
    elif backend == "cuda" and bins["cuda_dir"]:
        path_parts.append(bins["cuda_dir"])
    env["PATH"] = ";".join([p for p in path_parts if p]) + ";" + env.get("PATH", "")

    cmd: List[str] = [
        exe,
        "--host", "127.0.0.1",
        "--port", str(port),
        "--no-webui",
    ]

    model_path = str(params.get("model_path", "")).strip()
    hf_repo = str(params.get("hf_repo", "")).strip()
    if model_path:
        cmd += ["-m", model_path]
    elif hf_repo:
        cmd += ["-m", os.path.join(GGUF_OUT_DIR, f"{hf_repo.split('/')[-1].replace(':', '_')}.gguf")]
    else:
        raise RuntimeError("Выберите локальную модель или скачайте GGUF из каталога Hugging Face")

    ctx_size = max(512, min(131072, int(params.get("ctx_size", 4096) or 4096)))
    cmd += ["-c", str(ctx_size)]

    ngl = int(params.get("ngl", 99) if params.get("ngl") is not None else 99)
    if backend == "cpu":
        cmd += ["-ngl", "0"]
    else:
        cmd += ["-ngl", str(max(0, min(200, ngl)))]

    if params.get("cpu_moe"):
        n_cpu_moe = int(params.get("n_cpu_moe", 0) or 0)
        if n_cpu_moe > 0:
            cmd += ["--n-cpu-moe", str(n_cpu_moe)]
        else:
            cmd += ["--cpu-moe"]

    override_tensor = str(params.get("override_tensor", "")).strip()
    if override_tensor:
        for rule in [r.strip() for r in override_tensor.split(";") if r.strip()]:
            cmd += ["-ot", rule]

    fa = str(params.get("flash_attn", "on")).lower()
    if fa in ("on", "off", "auto"):
        cmd += ["--flash-attn", fa]

    kv_k = str(params.get("kv_k", "q8_0")).lower()
    kv_v = str(params.get("kv_v", "q8_0")).lower()
    if kv_k and kv_k != "f16":
        cmd += ["-ctk", kv_k]
    if kv_v and kv_v != "f16":
        cmd += ["-ctv", kv_v]

    load_mode = str(params.get("load_mode", "auto")).lower()
    if load_mode in ("auto", "mmap", "mmap+mlock", "none", "dio"):
        cmd += ["--load-mode", load_mode]

    fit = str(params.get("fit", "on")).lower()
    if fit in ("on", "off"):
        cmd += ["--fit", fit]

    spec_type = str(params.get("spec_type", "none")).lower()
    draft_path = str(params.get("draft_model_path", "")).strip()
    draft_n = max(1, min(16, int(params.get("spec_draft_n_max", 4) or 4)))
    if spec_type == "ngram-simple":
        cmd += ["--spec-type", "ngram-simple", "--spec-draft-n-max", str(draft_n)]
    elif spec_type == "draft-simple" and draft_path:
        cmd += ["--spec-type", "draft-simple", "--spec-draft-model", draft_path, "--spec-draft-n-max", str(draft_n)]

    rpc_nodes = [n.strip() for n in (params.get("rpc_nodes") or []) if str(n).strip()]
    if rpc_nodes:
        cmd += ["--rpc", ",".join(rpc_nodes)]

    threads = int(params.get("threads", 0) or 0)
    if threads > 0:
        cmd += ["-t", str(threads)]

    return cmd, cwd, env


class BigModelsEngine:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._proc: Optional[subprocess.Popen] = None
        self._port = BIG_ENGINE_PORT
        self._logs: List[str] = []
        self._active_params: Dict[str, Any] = {}
        self._active_model_name = ""
        self._active_profile_slug = ""
        self._status = "stopped"
        self._error = ""
        self._started_at = 0.0

        self._hf_state: Dict[str, Any] = {
            "running": False,
            "repo": "",
            "filename": "",
            "progress": 0,
            "downloaded_gb": 0.0,
            "total_gb": 0.0,
            "speed_mb_s": 0.0,
            "status": "Готов к загрузке",
            "output_path": "",
            "error": None,
        }
        self._hf_token: Optional[CancelToken] = None

        self._quant_proc: Optional[subprocess.Popen] = None
        self._quant_state: Dict[str, Any] = {
            "running": False,
            "progress": 0,
            "status": "Ожидание",
            "output_path": "",
            "log": [],
            "error": None,
        }

        self._offload_state: Dict[str, Any] = {
            "running": False,
            "model": "",
            "status": "Ожидание",
            "output": "",
            "tps": 0.0,
            "duration": 0.0,
            "error": None,
        }
        self._offload_token: Optional[CancelToken] = None

    def get_state(self) -> Dict[str, Any]:
        with self._lock:
            alive = self._proc is not None and self._proc.poll() is None
            if not alive and self._status in ("starting", "running"):
                self._status = "stopped"
            return {
                "status": self._status,
                "running": alive,
                "port": self._port,
                "base_url": f"http://127.0.0.1:{self._port}/v1",
                "active_model_name": self._active_model_name,
                "active_profile_slug": self._active_profile_slug,
                "active_params": dict(self._active_params),
                "logs": list(self._logs[-80:]),
                "error": self._error,
                "binaries": find_llama_binaries(),
                "presets": BIG_PRESETS,
                "hf_catalog": HF_CATALOG,
                "quant_types": QUANT_TYPES,
                "hf_download": dict(self._hf_state),
                "quant": dict(self._quant_state),
                "offload": dict(self._offload_state),
                "ggufs": discover_local_ggufs(),
                "profiles": self.list_profiles(),
            }

    def start_hf_download(self, repo_spec: str, auto_launch_params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        spec = (repo_spec or "").strip()
        if not spec:
            raise RuntimeError("Укажите репозиторий Hugging Face (например unsloth/Qwen3-8B-GGUF:Q4_K_M)")
        with self._lock:
            if self._hf_state["running"]:
                raise RuntimeError("Загрузка GGUF с Hugging Face уже идёт")
            self._hf_token = CancelToken()
            self._hf_state = {
                "running": True,
                "repo": spec,
                "filename": "",
                "progress": 2,
                "downloaded_gb": 0.0,
                "total_gb": 0.0,
                "speed_mb_s": 0.0,
                "status": f"Поиск файла GGUF в {spec}...",
                "output_path": "",
                "error": None,
            }
        threading.Thread(
            target=self._hf_download_worker,
            args=(spec, auto_launch_params, self._hf_token),
            daemon=True,
        ).start()
        return {"ok": True, "repo": spec}

    def stop_hf_download(self) -> Dict[str, Any]:
        with self._lock:
            tok = self._hf_token
        if tok:
            tok.cancel()
            return {"ok": True}
        return {"ok": False}

    def _hf_download_worker(self, spec: str, auto_launch_params: Optional[Dict[str, Any]], token: CancelToken) -> None:
        proc_id = "big_hf_download"
        event_bus.spawn_process("SWARM", f"HF · {spec.split('/')[-1][:16]}", f"Скачивание GGUF: {spec}", "HUGGING FACE", progress=4, proc_id=proc_id)
        part_path = ""
        try:
            info = _resolve_hf_gguf_file(spec)
            os.makedirs(GGUF_OUT_DIR, exist_ok=True)
            out_path = os.path.join(GGUF_OUT_DIR, info["filename"])
            part_path = out_path + ".part"

            if os.path.isfile(out_path) and os.path.getsize(out_path) > 50_000_000:
                with self._lock:
                    self._hf_state.update(
                        running=False,
                        filename=info["filename"],
                        progress=100,
                        status=f"Уже скачано: {info['filename']}",
                        output_path=out_path,
                        error=None,
                    )
                event_bus.update_process(proc_id, progress=100, status="DONE", desc=f"Готово: {info['filename']}")
                if auto_launch_params:
                    p2 = dict(auto_launch_params)
                    p2["model_path"] = out_path
                    p2["hf_repo"] = ""
                    self.start_server(p2)
                return

            with self._lock:
                self._hf_state.update(filename=info["filename"], status=f"Скачивание {info['filename']}...")

            client = httpx.Client(timeout=httpx.Timeout(600.0, connect=20.0), follow_redirects=True)
            token.register(client.close)
            try:
                resume_bytes = os.path.getsize(part_path) if os.path.isfile(part_path) else 0
                headers = {"Range": f"bytes={resume_bytes}-"} if resume_bytes > 0 else {}
                with client.stream("GET", info["url"], headers=headers) as resp:
                    if resp.status_code == 416:
                        resume_bytes = 0
                        headers = {}
                    resp.raise_for_status()
                    is_partial = resp.status_code == 206
                    if not is_partial:
                        resume_bytes = 0
                    content_len = int(resp.headers.get("content-length") or 0)
                    total_bytes = resume_bytes + content_len if content_len > 0 else 0
                    downloaded = resume_bytes
                    t0 = time.perf_counter()
                    last_emit = 0.0
                    mode = "ab" if is_partial else "wb"
                    with open(part_path, mode) as fh:
                        for chunk in resp.iter_bytes(chunk_size=1024 * 512):
                            if token.is_cancelled():
                                raise RuntimeError("Загрузка отменена пользователем")
                            if not chunk:
                                continue
                            fh.write(chunk)
                            downloaded += len(chunk)
                            now = time.perf_counter()
                            if now - last_emit >= 0.35:
                                last_emit = now
                                dt = max(0.1, now - t0)
                                speed = round(((downloaded - resume_bytes) / (1024 * 1024)) / dt, 1)
                                pct = min(99, int(downloaded / total_bytes * 100)) if total_bytes > 0 else 50
                                dl_gb = round(downloaded / (1024 ** 3), 2)
                                tot_gb = round(total_bytes / (1024 ** 3), 2) if total_bytes > 0 else 0.0
                                msg = f"{info['filename']} — {dl_gb} / {tot_gb} ГБ ({speed} МБ/с)"
                                with self._lock:
                                    self._hf_state.update(progress=pct, downloaded_gb=dl_gb, total_gb=tot_gb, speed_mb_s=speed, status=msg)
                                event_bus.update_process(proc_id, progress=pct, desc=msg)
            finally:
                token.unregister(client.close)
                try:
                    client.close()
                except Exception:
                    pass

            os.replace(part_path, out_path)
            size_gb = round(os.path.getsize(out_path) / (1024 ** 3), 2)
            with self._lock:
                self._hf_state.update(
                    running=False,
                    progress=100,
                    downloaded_gb=size_gb,
                    total_gb=size_gb,
                    status=f"Скачано: {info['filename']} ({size_gb} ГБ)",
                    output_path=out_path,
                    error=None,
                )
            event_bus.update_process(proc_id, progress=100, status="DONE", desc=f"Скачано {info['filename']}")
            if auto_launch_params:
                p2 = dict(auto_launch_params)
                p2["model_path"] = out_path
                p2["hf_repo"] = ""
                self.start_server(p2)
        except Exception as exc:
            err = str(exc)
            with self._lock:
                self._hf_state.update(running=False, status=f"Ошибка: {err}", error=err)
            event_bus.update_process(proc_id, progress=100, status="ERROR", desc=err[:120])

    def start_server(self, params: Dict[str, Any]) -> Dict[str, Any]:
        model_path = str(params.get("model_path", "")).strip()
        hf_repo = str(params.get("hf_repo", "")).strip()
        if not model_path and hf_repo:
            self.start_hf_download(hf_repo, auto_launch_params=params)
            return {"ok": True, "downloading": True, "repo": hf_repo, "port": self._port}

        if not os.path.isfile(model_path):
            raise FileNotFoundError(f"Файл модели не найден: {model_path}")

        self.stop_server()
        unload_all_ollama_models()

        cmd, cwd, env = build_llama_server_command(params, self._port)
        nice_name = str(params.get("model_label") or os.path.basename(model_path))
        with self._lock:
            self._logs = [f"$ {' '.join(cmd)}"]
            self._active_params = dict(params)
            self._active_model_name = nice_name
            self._active_profile_slug = str(params.get("profile_slug") or "")
            self._status = "starting"
            self._error = ""
            self._started_at = time.time()

        proc = subprocess.Popen(
            cmd,
            cwd=cwd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=NO_WINDOW,
        )
        with self._lock:
            self._proc = proc

        event_bus.spawn_process(
            "SWARM",
            f"BIG · {nice_name[:18]}",
            f"Загрузка модели ({params.get('backend', 'vulkan').upper()}, ctx {params.get('ctx_size', 4096)})",
            "BIG MODELS ENGINE",
            code=f"$ {' '.join(cmd)}",
            progress=25,
            status="RUNNING",
            proc_id="big_llama_server",
        )

        threading.Thread(target=self._watch_server_output, args=(proc,), daemon=True).start()
        threading.Thread(target=self._poll_server_ready, args=(proc,), daemon=True).start()
        return {"ok": True, "command": " ".join(cmd), "port": self._port}

    def _watch_server_output(self, proc: subprocess.Popen) -> None:
        if not proc.stdout:
            return
        for raw_line in proc.stdout:
            line = raw_line.rstrip()
            if not line:
                continue
            with self._lock:
                self._logs.append(line)
                if len(self._logs) > 250:
                    self._logs = self._logs[-200:]
        rc = proc.wait()
        with self._lock:
            if self._proc is proc:
                if self._status != "stopped":
                    self._status = "error" if rc != 0 else "stopped"
                    if rc != 0:
                        hex_rc = hex(rc & 0xFFFFFFFF)
                        if hex_rc == "0xc000001d":
                            self._error = "Сбой CUDA cuBLASLt (0xc000001d Illegal Instruction на этом процессоре). Переключите ускоритель на Vulkan GPU — он работает стабильно на большинстве GPU (NVIDIA / AMD / Intel)."
                        else:
                            self._error = f"Сервер завершился с кодом {rc} ({hex_rc}). Смотрите вкладку «Лог движка»."
                self._proc = None
        event_bus.update_process("big_llama_server", progress=100, status="ERROR" if rc != 0 else "DONE", desc=self._error or f"Остановлен (код {rc})")

    def _poll_server_ready(self, proc: subprocess.Popen) -> None:
        url = f"http://127.0.0.1:{self._port}/health"
        deadline = time.time() + 240.0
        while time.time() < deadline:
            if proc.poll() is not None:
                return
            try:
                with httpx.Client(timeout=2.0) as client:
                    r = client.get(url)
                    if r.status_code == 200:
                        with self._lock:
                            if self._proc is proc:
                                self._status = "running"
                        event_bus.update_process(
                            "big_llama_server",
                            progress=100,
                            status="DONE",
                            desc=f"Готов на порту {self._port} (OpenAI API)",
                            code="\n".join(self._logs[-20:]),
                        )
                        return
            except Exception:
                pass
            time.sleep(0.8)

    def stop_server(self) -> Dict[str, Any]:
        with self._lock:
            proc = self._proc
            self._proc = None
            self._status = "stopped"
        if proc and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=3)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        event_bus.remove_process("big_llama_server")
        return {"ok": True}

    def test_chat(self, prompt: str, fast_mode: bool = True) -> Dict[str, Any]:
        with self._lock:
            if self._status != "running":
                raise RuntimeError("Движок больших моделей ещё не запущен (или загружает веса с диска)")
        t0 = time.perf_counter()
        payload: Dict[str, Any] = {
            "model": "local-big-model",
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.4,
            "max_tokens": 512,
        }
        if fast_mode:
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        with httpx.Client(timeout=180.0) as client:
            r = client.post(f"http://127.0.0.1:{self._port}/v1/chat/completions", json=payload)
            r.raise_for_status()
            data = r.json()
        dt = max(0.05, time.perf_counter() - t0)
        msg_obj = ((data.get("choices") or [{}])[0]).get("message") or {}
        text = (msg_obj.get("content") or "").strip()
        reasoning = (msg_obj.get("reasoning_content") or "").strip()
        if not text and reasoning:
            text = f"[Ход мыслей]\n{reasoning}"
        usage = data.get("usage") or {}
        comp_toks = usage.get("completion_tokens") or max(1, len(text) // 3)
        timings = data.get("timings") or {}
        tps = round(timings.get("predicted_per_second") or (comp_toks / dt), 1)
        return {"content": text, "tokens": comp_toks, "duration": round(dt, 2), "tps": tps}

    def start_quantize(self, params: Dict[str, Any]) -> Dict[str, Any]:
        bins = find_llama_binaries()
        q_exe = bins["llama_quantize"]
        if not q_exe:
            raise RuntimeError("llama-quantize.exe не найден")
        src = str(params.get("input_path", "")).strip()
        if not src or not os.path.isfile(src):
            raise FileNotFoundError(f"Входной GGUF не найден: {src}")
        q_type = str(params.get("quant_type", "Q4_K_M")).upper()
        os.makedirs(GGUF_OUT_DIR, exist_ok=True)
        out_name = str(params.get("output_name", "")).strip()
        if not out_name:
            base = re.sub(r"[^A-Za-z0-9_.-]+", "_", os.path.splitext(os.path.basename(src))[0])[:28]
            out_name = f"{base}_{q_type.lower()}_{uuid.uuid4().hex[:4]}.gguf"
        if not out_name.lower().endswith(".gguf"):
            out_name += ".gguf"
        out_path = os.path.join(GGUF_OUT_DIR, out_name)

        cmd = [q_exe]
        if params.get("allow_requantize", True):
            cmd.append("--allow-requantize")
        if params.get("leave_output_tensor", True):
            cmd.append("--leave-output-tensor")
        imatrix = str(params.get("imatrix_path", "")).strip()
        if imatrix and os.path.isfile(imatrix):
            cmd += ["--imatrix", imatrix]
        target_bpw = str(params.get("target_bpw", "")).strip()
        if target_bpw:
            cmd += ["--target-bpw", target_bpw]
        target_size = str(params.get("target_size", "")).strip()
        if target_size:
            cmd += ["--target-size", target_size]
        cmd += [src, out_path, q_type]

        with self._lock:
            if self._quant_state["running"]:
                raise RuntimeError("Квантизация уже выполняется")
            self._quant_state = {
                "running": True,
                "progress": 5,
                "status": f"Сжатие в {q_type}...",
                "output_path": out_path,
                "log": [f"$ {' '.join(cmd)}"],
                "error": None,
            }

        env = os.environ.copy()
        env["PATH"] = f"{bins['lib_dir']};" + env.get("PATH", "")
        proc = subprocess.Popen(cmd, cwd=bins["lib_dir"], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace", creationflags=NO_WINDOW)
        with self._lock:
            self._quant_proc = proc

        event_bus.spawn_process("TRAIN", f"QUANT · {q_type}", f"Квантизация GGUF -> {out_name}", "LLAMA-QUANTIZE", progress=10, proc_id="big_quant_job")
        threading.Thread(target=self._watch_quant, args=(proc, out_path), daemon=True).start()
        return {"ok": True, "output_path": out_path}

    def _watch_quant(self, proc: subprocess.Popen, out_path: str) -> None:
        if proc.stdout:
            for ln in proc.stdout:
                txt = ln.rstrip()
                if not txt:
                    continue
                with self._lock:
                    self._quant_state["log"].append(txt)
                    self._quant_state["log"] = self._quant_state["log"][-60:]
                    if "[" in txt and "/" in txt:
                        self._quant_state["progress"] = min(95, self._quant_state["progress"] + 2)
        rc = proc.wait()
        ok = rc == 0 and os.path.isfile(out_path)
        size_gb = round(os.path.getsize(out_path) / (1024 ** 3), 2) if ok else 0.0
        with self._lock:
            self._quant_proc = None
            self._quant_state.update(
                running=False,
                progress=100 if ok else 0,
                status=f"Готово: {os.path.basename(out_path)} ({size_gb} ГБ)" if ok else f"Ошибка квантизации (код {rc})",
                error=None if ok else f"Код возврата {rc}",
            )
        event_bus.update_process("big_quant_job", progress=100, status="DONE" if ok else "ERROR", desc=self._quant_state["status"])

    def stop_quantize(self) -> Dict[str, Any]:
        with self._lock:
            p = self._quant_proc
        if p and p.poll() is None:
            p.terminate()
            return {"ok": True}
        return {"ok": False}

    def check_rpc_nodes(self, nodes: List[str]) -> List[Dict[str, Any]]:
        results = []
        for raw in nodes:
            addr = str(raw).strip()
            if not addr:
                continue
            host, _, port_s = addr.partition(":")
            port = int(port_s) if port_s.isdigit() else 50052
            t0 = time.perf_counter()
            ok = False
            err = ""
            try:
                with socket.create_connection((host, port), timeout=1.8):
                    ok = True
            except Exception as exc:
                err = str(exc)
            results.append({
                "node": f"{host}:{port}",
                "online": ok,
                "latency_ms": round((time.perf_counter() - t0) * 1000, 1) if ok else None,
                "error": err,
            })
        return results

    def start_hf_disk_offload(self, model_id: str, prompt: str, max_vram_gb: float = 4.0, max_ram_gb: float = 12.0, load_4bit: bool = True) -> Dict[str, Any]:
        with self._lock:
            if self._offload_state["running"]:
                raise RuntimeError("Послойный стриминг уже выполняется")
            self._offload_token = CancelToken()
            self._offload_state = {
                "running": True,
                "model": model_id,
                "status": "Освобождение VRAM и распределение слоёв GPU / RAM / SSD...",
                "output": "",
                "tps": 0.0,
                "duration": 0.0,
                "error": None,
            }
        threading.Thread(
            target=self._run_hf_offload_worker,
            args=(model_id, prompt, max_vram_gb, max_ram_gb, load_4bit, self._offload_token),
            daemon=True,
        ).start()
        return {"ok": True}

    def _run_hf_offload_worker(self, model_id: str, prompt: str, max_vram_gb: float, max_ram_gb: float, load_4bit: bool, token: CancelToken) -> None:
        proc_id = "big_disk_offload"
        event_bus.spawn_process("MERGE", f"OFFLOAD · {model_id.split('/')[-1][:14]}", f"Disk+RAM стриминг ({max_vram_gb}ГБ VRAM / {max_ram_gb}ГБ RAM)", "HF DISK OFFLOAD", progress=15, proc_id=proc_id)
        os.makedirs(OFFLOAD_DIR, exist_ok=True)
        model = None
        try:
            self.stop_server()
            unload_all_ollama_models()

            if getattr(sys, "frozen", False):
                cfg = load_config()
                lab_dir = cfg.get("lab_dir") or DEFAULT_LAB_DIR
                venv_sp = os.path.join(lab_dir, ".venv", "Lib", "site-packages")
                if os.path.isdir(venv_sp) and venv_sp not in sys.path:
                    sys.path.append(venv_sp)
                torch_lib = os.path.join(venv_sp, "torch", "lib")
                if os.path.isdir(torch_lib) and hasattr(os, "add_dll_directory"):
                    try:
                        os.add_dll_directory(torch_lib)
                    except OSError:
                        pass

            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

            tok = AutoTokenizer.from_pretrained(model_id)
            max_mem: Dict[Any, str] = {"cpu": f"{max(2, int(max_ram_gb))}GiB"}
            if torch.cuda.is_available() and max_vram_gb > 0:
                max_mem[0] = f"{max(1, int(max_vram_gb))}GiB"

            base_kwargs: Dict[str, Any] = {
                "device_map": "auto",
                "max_memory": max_mem,
                "offload_folder": OFFLOAD_DIR,
                "offload_state_dict": True,
                "low_cpu_mem_usage": True,
            }

            event_bus.update_process(proc_id, progress=40, desc="Распределение слоёв GPU / RAM / NVMe...")
            if load_4bit and torch.cuda.is_available():
                try:
                    q_kwargs = dict(base_kwargs)
                    q_kwargs["quantization_config"] = BitsAndBytesConfig(
                        load_in_8bit=True,
                        llm_int8_enable_fp32_cpu_offload=True,
                    )
                    model = AutoModelForCausalLM.from_pretrained(model_id, **q_kwargs)
                except Exception:
                    fp_kwargs = dict(base_kwargs)
                    fp_kwargs["torch_dtype"] = torch.float16
                    model = AutoModelForCausalLM.from_pretrained(model_id, **fp_kwargs)
            else:
                fp_kwargs = dict(base_kwargs)
                fp_kwargs["torch_dtype"] = torch.float16 if torch.cuda.is_available() else torch.float32
                model = AutoModelForCausalLM.from_pretrained(model_id, **fp_kwargs)

            if token.is_cancelled():
                raise RuntimeError("Остановлено пользователем")

            event_bus.update_process(proc_id, progress=72, desc="Послойная генерация ответа...")
            t0 = time.perf_counter()
            if hasattr(tok, "apply_chat_template"):
                text_in = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
            else:
                text_in = prompt
            inputs = tok(text_in, return_tensors="pt")
            first_dev = next(model.parameters()).device
            inputs = {k: v.to(first_dev) for k, v in inputs.items()}
            with torch.no_grad():
                out_ids = model.generate(**inputs, max_new_tokens=160, do_sample=True, temperature=0.5)
            gen_ids = out_ids[0][inputs["input_ids"].shape[1]:]
            reply = tok.decode(gen_ids, skip_special_tokens=True).strip()
            dt = max(0.05, time.perf_counter() - t0)
            tps = round(len(gen_ids) / dt, 2)

            with self._lock:
                self._offload_state.update(running=False, status=f"Готово ({tps} ток/с · {round(dt, 1)} с)", output=reply, tps=tps, duration=round(dt, 2), error=None)
            event_bus.update_process(proc_id, progress=100, status="DONE", desc=f"Offload готово ({tps} ток/с)", code=reply[:3000])
        except Exception as exc:
            with self._lock:
                self._offload_state.update(running=False, status=f"Ошибка: {exc}", error=str(exc))
            event_bus.update_process(proc_id, progress=100, status="ERROR", code=str(exc))
        finally:
            try:
                del model
                import gc
                import torch
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass

    def _load_profiles(self) -> List[Dict[str, Any]]:
        data = read_json(PROFILES_FILE, [])
        return data if isinstance(data, list) else []

    def _save_profiles(self, items: List[Dict[str, Any]]) -> None:
        os.makedirs(DATA_DIR, exist_ok=True)
        atomic_write_json(PROFILES_FILE, items)

    def list_profiles(self) -> List[Dict[str, Any]]:
        with self._lock:
            items = self._load_profiles()
        out = []
        for p in items:
            item = dict(p)
            mpath = str((item.get("params") or {}).get("model_path", ""))
            item["file_exists"] = bool(mpath and os.path.isfile(mpath))
            out.append(item)
        return sorted(out, key=lambda x: x.get("updated_at", 0), reverse=True)

    def get_profile(self, key: str) -> Optional[Dict[str, Any]]:
        k = (key or "").strip().lower()
        if not k:
            return None
        for p in self.list_profiles():
            if str(p.get("id", "")).lower() == k or str(p.get("slug", "")).lower() == k or str(p.get("name", "")).lower() == k:
                return p
        return None

    def bake_and_save_model(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        raw_name = str(payload.get("name") or "").strip()
        params = dict(payload.get("params") or {})
        model_path = str(params.get("model_path") or "").strip()
        if not model_path or not os.path.isfile(model_path):
            raise FileNotFoundError(f"Сначала выберите существующую локальную модель (не найдено: {model_path})")

        display_name = raw_name or str(params.get("model_label") or os.path.splitext(os.path.basename(model_path))[0])
        slug = sanitize_model_slug(display_name)
        notes = str(payload.get("notes") or "").strip()
        system_prompt = str(payload.get("system_prompt") or "").strip()
        temp_raw = payload.get("temperature")
        temperature = float(temp_raw) if temp_raw not in (None, "") else 0.4
        save_profile = bool(payload.get("save_profile", True))
        bake_ollama = bool(payload.get("bake_ollama", True))
        export_bundle = bool(payload.get("export_bundle", True))
        preset_key = str(payload.get("preset") or "")
        fast_mode = bool(payload.get("fast_mode", True))

        source_label = str(params.get("model_label") or os.path.basename(model_path))
        size_gb = round(os.path.getsize(model_path) / (1024 ** 3), 2)

        ollama_installed = {m["name"].lower(): m["name"] for m in list_ollama_models()}
        from_target = f'"{model_path}"'
        matched_ollama_src = ""
        src_cand = str(payload.get("source_ollama_name") or source_label).strip().lower()
        if src_cand in ollama_installed:
            matched_ollama_src = ollama_installed[src_cand]
            from_target = matched_ollama_src
        elif (src_cand + ":latest") in ollama_installed:
            matched_ollama_src = ollama_installed[src_cand + ":latest"]
            from_target = matched_ollama_src
        else:
            for g in discover_local_ggufs():
                if os.path.normcase(g["path"]) == os.path.normcase(model_path):
                    gn = g["name"].lower()
                    if gn in ollama_installed:
                        matched_ollama_src = ollama_installed[gn]
                        from_target = matched_ollama_src
                        break
                    if (gn + ":latest") in ollama_installed:
                        matched_ollama_src = ollama_installed[gn + ":latest"]
                        from_target = matched_ollama_src
                        break

        modelfile_text = build_ollama_modelfile(from_target, params, system_prompt, temperature)
        now = time.time()
        existing = self.get_profile(slug)
        prof_id = existing["id"] if existing else f"prof_{uuid.uuid4().hex[:8]}"

        profile: Dict[str, Any] = {
            "id": prof_id,
            "slug": slug,
            "name": display_name,
            "notes": notes,
            "source_name": source_label,
            "source_ollama": matched_ollama_src,
            "size_gb": size_gb,
            "preset": preset_key,
            "badges": summarize_config_badges(params),
            "params": params,
            "system_prompt": system_prompt,
            "temperature": temperature,
            "fast_mode": fast_mode,
            "ollama_name": "",
            "ollama_error": "",
            "bundle_dir": "",
            "bat_path": "",
            "modelfile_path": "",
            "manifest_path": "",
            "created_at": existing["created_at"] if existing else now,
            "updated_at": now,
        }

        proc_id = f"bake_{slug[:16]}"
        event_bus.spawn_process("MERGE", f"BAKE · {slug[:16]}", f"Вшивание конфигурации в модель {display_name}", "MODEL BAKE", progress=25, proc_id=proc_id)

        temp_mf_path = ""
        if export_bundle:
            paths = write_portable_bundle(slug, profile, modelfile_text)
            profile.update(paths)
            temp_mf_path = paths["modelfile_path"]
        elif bake_ollama:
            os.makedirs(SAVED_MODELS_DIR, exist_ok=True)
            temp_mf_path = os.path.join(SAVED_MODELS_DIR, f".tmp_{slug}_Modelfile")
            with open(temp_mf_path, "w", encoding="utf-8") as fh:
                fh.write(modelfile_text)

        if bake_ollama:
            if not os.path.isfile(OLLAMA_EXE):
                profile["ollama_error"] = "ollama.exe не найден на ПК"
            else:
                event_bus.update_process(proc_id, progress=65, desc=f"ollama create {slug}...")
                cfg = load_config()
                ollama_url = cfg.get("providers", {}).get("ollama", {}).get("base_url", "http://127.0.0.1:11434")
                env = os.environ.copy()
                env["OLLAMA_HOST"] = ollama_url.replace("http://", "").replace("https://", "")
                try:
                    res = subprocess.run(
                        [OLLAMA_EXE, "create", slug, "-f", temp_mf_path],
                        env=env,
                        capture_output=True,
                        text=True,
                        encoding="utf-8",
                        errors="replace",
                        timeout=300,
                        creationflags=NO_WINDOW,
                    )
                    if res.returncode == 0:
                        profile["ollama_name"] = f"{slug}:latest"
                        profile["ollama_error"] = ""
                    else:
                        profile["ollama_error"] = ((res.stderr or res.stdout or "").strip())[-300:] or f"Код возврата {res.returncode}"
                except Exception as exc:
                    profile["ollama_error"] = str(exc)[:240]
            if not export_bundle and temp_mf_path and os.path.isfile(temp_mf_path):
                try:
                    os.remove(temp_mf_path)
                except OSError:
                    pass

        if export_bundle and profile.get("manifest_path"):
            atomic_write_json(profile["manifest_path"], profile)

        if save_profile:
            with self._lock:
                items = [p for p in self._load_profiles() if p.get("slug") != slug and p.get("id") != prof_id]
                items.insert(0, profile)
                self._save_profiles(items)

        summary_parts = []
        if save_profile:
            summary_parts.append("профиль HELIOS")
        if profile["ollama_name"]:
            summary_parts.append(f"Ollama ({profile['ollama_name']})")
        if profile["bat_path"]:
            summary_parts.append("портативный .bat")
        event_bus.update_process(
            proc_id,
            progress=100,
            status="DONE",
            desc=f"Сохранено: {', '.join(summary_parts) or display_name}",
            code=modelfile_text,
        )
        return {"ok": True, "profile": profile, "modelfile": modelfile_text}

    def launch_profile(self, key: str) -> Dict[str, Any]:
        prof = self.get_profile(key)
        if not prof:
            raise FileNotFoundError(f"Сохранённая сборка не найдена: {key}")
        params = dict(prof.get("params") or {})
        params["model_label"] = prof["name"]
        params["profile_slug"] = prof["slug"]
        return self.start_server(params)

    def ensure_profile_running(self, key: str, cancel_token: Optional[CancelToken] = None) -> Dict[str, Any]:
        prof = self.get_profile(key)
        if not prof:
            raise FileNotFoundError(f"Сохранённая сборка не найдена: {key}")
        with self._lock:
            alive = self._proc is not None and self._proc.poll() is None
            if alive and self._status == "running" and self._active_profile_slug == prof["slug"]:
                return prof
        self.launch_profile(prof["slug"])
        deadline = time.time() + 240.0
        while time.time() < deadline:
            if cancel_token and cancel_token.is_cancelled():
                self.stop_server()
                raise RuntimeError("Остановлено пользователем")
            st = self.get_state()
            if st["status"] == "running":
                return prof
            if st["status"] == "error":
                raise RuntimeError(st.get("error") or "Ошибка запуска сохранённой модели")
            time.sleep(0.4)
        raise RuntimeError("Таймаут загрузки сохранённой модели")

    def delete_profile(self, key: str, remove_ollama: bool = False, remove_bundle: bool = False) -> Dict[str, Any]:
        prof = self.get_profile(key)
        if not prof:
            raise FileNotFoundError(f"Сохранённая сборка не найдена: {key}")
        with self._lock:
            items = [p for p in self._load_profiles() if p.get("id") != prof["id"]]
            self._save_profiles(items)
        if remove_ollama and prof.get("ollama_name") and os.path.isfile(OLLAMA_EXE):
            cfg = load_config()
            ollama_url = cfg.get("providers", {}).get("ollama", {}).get("base_url", "http://127.0.0.1:11434")
            env = os.environ.copy()
            env["OLLAMA_HOST"] = ollama_url.replace("http://", "").replace("https://", "")
            try:
                subprocess.run([OLLAMA_EXE, "rm", prof["ollama_name"]], env=env, capture_output=True, timeout=30, creationflags=NO_WINDOW)
            except Exception:
                pass
        if remove_bundle and prof.get("bundle_dir") and os.path.isdir(prof["bundle_dir"]):
            try:
                shutil.rmtree(prof["bundle_dir"], ignore_errors=True)
            except Exception:
                pass
        return {"ok": True, "deleted": prof["slug"]}


big_models_engine = BigModelsEngine()
