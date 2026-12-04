import os
import struct
import time
from typing import Any, Dict, List, Optional

import httpx

from backend.big_models_engine import big_models_engine
from backend.config import load_config
from backend.providers import _ollama_url, ollama_ps

GGUF_SCALAR_SIZES = {
    0: 1,
    1: 1,
    2: 2,
    3: 2,
    4: 4,
    5: 4,
    6: 4,
    7: 1,
    10: 8,
    11: 8,
    12: 8,
}

GGUF_FILE_TYPES = {
    0: "F32",
    1: "F16",
    2: "Q4_0",
    3: "Q4_1",
    7: "Q8_0",
    8: "Q5_0",
    9: "Q5_1",
    10: "Q2_K",
    11: "Q3_K_S",
    12: "Q3_K_M",
    13: "Q3_K_L",
    14: "Q4_K_S",
    15: "Q4_K_M",
    16: "Q5_K_S",
    17: "Q5_K_M",
    18: "Q6_K",
    19: "IQ2_XXS",
    20: "IQ2_XS",
    22: "IQ3_XXS",
    23: "IQ1_S",
    24: "IQ4_NL",
    25: "IQ3_S",
    26: "IQ2_S",
    27: "IQ4_XS",
    28: "IQ3_XXS",
    29: "IQ1_M",
    30: "IQ4_XS",
    31: "BF16",
}

_SHOW_CACHE: Dict[str, Any] = {}


def _read_gguf_str(fh) -> str:
    raw_len = fh.read(8)
    if len(raw_len) < 8:
        raise EOFError()
    n = struct.unpack("<Q", raw_len)[0]
    if n > 1_000_000:
        raise ValueError("gguf string too large")
    data = fh.read(n)
    return data.decode("utf-8", errors="replace")


def _read_gguf_val(fh, vtype: int, keep: bool) -> Any:
    if vtype == 8:
        raw_len = fh.read(8)
        if len(raw_len) < 8:
            raise EOFError()
        n = struct.unpack("<Q", raw_len)[0]
        if keep and n <= 512:
            return fh.read(n).decode("utf-8", errors="replace")
        fh.seek(n, os.SEEK_CUR)
        return None
    if vtype == 9:
        hdr = fh.read(12)
        if len(hdr) < 12:
            raise EOFError()
        elem_type, count = struct.unpack("<IQ", hdr)
        if elem_type in GGUF_SCALAR_SIZES:
            fh.seek(GGUF_SCALAR_SIZES[elem_type] * count, os.SEEK_CUR)
        elif elem_type == 8:
            for _ in range(count):
                rl = fh.read(8)
                if len(rl) < 8:
                    raise EOFError()
                sn = struct.unpack("<Q", rl)[0]
                fh.seek(sn, os.SEEK_CUR)
        else:
            raise ValueError("unsupported nested gguf array")
        return None
    if vtype in GGUF_SCALAR_SIZES:
        raw = fh.read(GGUF_SCALAR_SIZES[vtype])
        if len(raw) < GGUF_SCALAR_SIZES[vtype]:
            raise EOFError()
        if not keep:
            return None
        fmt_map = {
            0: "<B",
            1: "<b",
            2: "<H",
            3: "<h",
            4: "<I",
            5: "<i",
            6: "<f",
            7: "<?",
            10: "<Q",
            11: "<q",
            12: "<d",
        }
        return struct.unpack(fmt_map[vtype], raw)[0]
    raise ValueError(f"unknown gguf type {vtype}")


def read_gguf_metadata(path: str) -> Dict[str, Any]:
    meta: Dict[str, Any] = {}
    if not path or not os.path.isfile(path):
        return meta
    try:
        with open(path, "rb") as fh:
            if fh.read(4) != b"GGUF":
                return meta
            hdr = fh.read(20)
            if len(hdr) < 20:
                return meta
            _ver, _tensors, kv_count = struct.unpack("<IQQ", hdr)
            wanted_suffixes = (
                "general.architecture",
                "general.name",
                "general.size_label",
                "general.file_type",
                ".block_count",
                ".embedding_length",
                ".feed_forward_length",
                ".attention.head_count",
                ".attention.head_count_kv",
                ".context_length",
                ".expert_count",
                ".expert_used_count",
                ".vocab_size",
            )
            for _ in range(min(kv_count, 256)):
                key = _read_gguf_str(fh)
                vt_raw = fh.read(4)
                if len(vt_raw) < 4:
                    break
                vtype = struct.unpack("<I", vt_raw)[0]
                keep = any(key == s or key.endswith(s) for s in wanted_suffixes)
                val = _read_gguf_val(fh, vtype, keep)
                if keep and val is not None:
                    meta[key] = val
    except Exception:
        pass
    return meta


def _ollama_show_cached(model: str, cfg: Dict[str, Any]) -> Dict[str, Any]:
    key = f"{_ollama_url(cfg)}::{model}"
    cached = _SHOW_CACHE.get(key)
    if cached and (time.time() - cached["ts"]) < 30.0:
        return cached["data"]
    try:
        with httpx.Client(timeout=4.0) as client:
            r = client.post(_ollama_url(cfg) + "/api/show", json={"name": model})
            if r.status_code == 200:
                data = r.json()
                _SHOW_CACHE[key] = {"ts": time.time(), "data": data}
                return data
    except Exception:
        pass
    return {}


def _extract_arch_fields(kv: Dict[str, Any]) -> Dict[str, Any]:
    arch = str(kv.get("general.architecture") or "transformer")
    def _pick(suffix: str, default: int = 0) -> int:
        direct = kv.get(f"{arch}.{suffix}")
        if isinstance(direct, (int, float)):
            return int(direct)
        for k, v in kv.items():
            if k.endswith("." + suffix) and isinstance(v, (int, float)):
                return int(v)
        return default

    n_layers = _pick("block_count", 32)
    n_embd = _pick("embedding_length", 4096)
    n_ff = _pick("feed_forward_length", n_embd * 3)
    n_head = _pick("attention.head_count", 32)
    n_head_kv = _pick("attention.head_count_kv", max(1, n_head // 4))
    n_ctx = _pick("context_length", 32768)
    n_experts = _pick("expert_count", 0)
    n_experts_used = _pick("expert_used_count", 0)
    n_vocab = _pick("vocab_size", 151936)
    ft = kv.get("general.file_type")
    quant = GGUF_FILE_TYPES.get(int(ft), "") if isinstance(ft, int) else ""
    return {
        "arch": arch,
        "name": str(kv.get("general.name") or ""),
        "size_label": str(kv.get("general.size_label") or ""),
        "quant": quant,
        "n_layers": max(4, min(160, n_layers)),
        "n_embd": n_embd,
        "n_ff": n_ff,
        "n_head": n_head,
        "n_head_kv": n_head_kv,
        "n_ctx": n_ctx,
        "n_experts": n_experts,
        "n_experts_used": n_experts_used,
        "n_vocab": n_vocab,
    }


def _build_columns(
    n_layers: int,
    n_experts: int,
    n_experts_used: int,
    gpu_layers: int,
    cpu_moe: bool,
    load_mode: str,
    device_mode: str,
    loaded: bool,
    quant: str,
    n_head: int,
    n_head_kv: int,
    n_embd: int,
    kv_quant: str,
) -> List[Dict[str, Any]]:
    cols: List[Dict[str, Any]] = []

    embed_dev = "CLOUD" if device_mode == "cloud" else ("GPU_VRAM" if (loaded and gpu_layers > 0) else ("CPU_RAM" if loaded else "STANDBY"))
    cols.append({
        "id": "col_embed",
        "kind": "EMBED",
        "title": "Вход · Embed",
        "subtitle": f"d={n_embd}",
        "layer_range": "Вход",
        "nodes": [
            {"id": "emb_tok", "label": "Токенизатор", "role": "BPE Tokens", "device": embed_dev, "kind": "embed", "quant": quant or "FP16"},
            {"id": "emb_vec", "label": "Embed Матрица", "role": f"dim {n_embd}", "device": embed_dev, "kind": "embed", "quant": quant or "Q4"},
            {"id": "emb_pos", "label": "RoPE Позиции", "role": "Positional", "device": embed_dev, "kind": "rope", "quant": "FP32"},
            {"id": "emb_sys", "label": "Контекст", "role": f"KV {kv_quant}", "device": embed_dev, "kind": "kv", "quant": kv_quant},
        ],
    })

    num_groups = 6 if n_layers >= 12 else max(2, n_layers)
    per_group = n_layers / num_groups
    for g in range(num_groups):
        l_start = int(round(g * per_group)) + 1
        l_end = max(l_start, int(round((g + 1) * per_group)))
        if g == num_groups - 1:
            l_end = n_layers
        mid_layer = (l_start + l_end) // 2

        if device_mode == "cloud":
            attn_dev = "CLOUD"
            ffn_dev = "CLOUD"
        elif not loaded:
            attn_dev = "STANDBY"
            ffn_dev = "STANDBY"
        else:
            on_gpu = mid_layer <= gpu_layers
            attn_dev = "GPU_VRAM" if on_gpu else ("SSD_MMAP" if load_mode in ("mmap", "dio") and mid_layer > gpu_layers + 8 else "CPU_RAM")
            if n_experts > 0 and cpu_moe:
                ffn_dev = "CPU_RAM"
            else:
                ffn_dev = attn_dev

        nodes: List[Dict[str, Any]] = [
            {"id": f"g{g}_qkv", "label": f"Attn L{l_start}-{l_end}", "role": f"QKV {n_head}/{n_head_kv}", "device": attn_dev, "kind": "attn", "quant": quant or "Q4", "layers": f"L{l_start}–L{l_end}"},
            {"id": f"g{g}_kv", "label": f"KV-Кэш L{l_start}-{l_end}", "role": f"Cache {kv_quant}", "device": attn_dev, "kind": "kv", "quant": kv_quant, "layers": f"L{l_start}–L{l_end}"},
        ]
        if n_experts > 0:
            nodes.append({"id": f"g{g}_router", "label": "MoE Роутер", "role": f"Top-{max(1, n_experts_used)}/{n_experts}", "device": attn_dev, "kind": "router", "quant": "FP16", "layers": f"L{l_start}–L{l_end}"})
            exp_step = max(1, n_experts // 3)
            for ei in range(3):
                e0 = ei * exp_step + 1
                e1 = n_experts if ei == 2 else (ei + 1) * exp_step
                nodes.append({
                    "id": f"g{g}_exp{ei}",
                    "label": f"Эксп. E{e0}-{e1}",
                    "role": "MoE FFN",
                    "device": ffn_dev,
                    "kind": "moe",
                    "quant": quant or "IQ4",
                    "layers": f"L{l_start}–L{l_end}",
                    "expert_slot": ei,
                })
        else:
            nodes.extend([
                {"id": f"g{g}_gate", "label": f"FFN Gate L{l_start}-{l_end}", "role": "SwiGLU Gate", "device": ffn_dev, "kind": "ffn", "quant": quant or "Q4", "layers": f"L{l_start}–L{l_end}"},
                {"id": f"g{g}_up", "label": f"FFN Up L{l_start}-{l_end}", "role": "MLP Up", "device": ffn_dev, "kind": "ffn", "quant": quant or "Q4", "layers": f"L{l_start}–L{l_end}"},
                {"id": f"g{g}_down", "label": f"FFN Down L{l_start}-{l_end}", "role": "MLP Down", "device": ffn_dev, "kind": "ffn", "quant": quant or "Q4", "layers": f"L{l_start}–L{l_end}"},
            ])

        cols.append({
            "id": f"col_g{g}",
            "kind": "BLOCK",
            "title": f"L{l_start}–L{l_end}",
            "subtitle": "MoE" if n_experts > 0 else "Dense",
            "layer_range": f"L{l_start}–L{l_end}",
            "gpu_resident": attn_dev == "GPU_VRAM",
            "nodes": nodes,
        })

    out_dev = "CLOUD" if device_mode == "cloud" else ("GPU_VRAM" if (loaded and gpu_layers > 0) else ("CPU_RAM" if loaded else "STANDBY"))
    cols.append({
        "id": "col_out",
        "kind": "OUTPUT",
        "title": "Выход · Logits",
        "subtitle": "LM Head",
        "layer_range": "Выход",
        "nodes": [
            {"id": "out_norm", "label": "RMSNorm", "role": "Final Norm", "device": out_dev, "kind": "norm", "quant": "FP32"},
            {"id": "out_head", "label": "LM Head", "role": "Logits Proj", "device": out_dev, "kind": "head", "quant": quant or "Q6_K"},
            {"id": "out_samp", "label": "Сэмплер", "role": "Top-P / Temp", "device": out_dev, "kind": "sampler", "quant": "FP32"},
            {"id": "out_tool", "label": "Роутер Tools", "role": "Агент-действия", "device": out_dev, "kind": "tool", "quant": "API"},
        ],
    })
    return cols


def get_model_topology(provider: Optional[str] = None, model: Optional[str] = None) -> Dict[str, Any]:
    cfg = load_config()
    prov = (provider or cfg.get("provider") or "ollama").lower()
    mod = (model or cfg.get("model") or "").strip()

    arch_info: Dict[str, Any] = {
        "arch": "transformer",
        "name": mod or "LLM",
        "size_label": "",
        "quant": "",
        "n_layers": 32,
        "n_embd": 4096,
        "n_ff": 12288,
        "n_head": 32,
        "n_head_kv": 8,
        "n_ctx": int(cfg.get("num_ctx", 4096)),
        "n_experts": 0,
        "n_experts_used": 0,
        "n_vocab": 151936,
    }
    loaded = False
    gpu_pct = 0
    gpu_layers = 0
    cpu_moe = False
    load_mode = "auto"
    kv_quant = "FP16"
    device_mode = "local"
    backend_label = "Ollama Vulkan"
    size_gb = 0.0
    vram_gb = 0.0
    ram_gb = 0.0

    if prov == "ollama":
        show = _ollama_show_cached(mod, cfg) if mod else {}
        model_info = show.get("model_info") or {}
        details = show.get("details") or {}
        if model_info:
            arch_info.update(_extract_arch_fields(model_info))
        if details.get("quantization_level"):
            arch_info["quant"] = details["quantization_level"]
        if details.get("parameter_size"):
            arch_info["size_label"] = details["parameter_size"]
        if details.get("family"):
            arch_info["arch"] = details["family"]

        ps_list = ollama_ps(cfg)
        for item in ps_list:
            pname = item.get("name") or item.get("model") or ""
            if pname == mod or (mod and pname.split(":")[0] == mod.split(":")[0]):
                loaded = True
                tot = float(item.get("size") or 1)
                vsz = float(item.get("size_vram") or 0)
                size_gb = round(tot / (1024 ** 3), 2)
                vram_gb = round(vsz / (1024 ** 3), 2)
                ram_gb = round(max(0.0, tot - vsz) / (1024 ** 3), 2)
                gpu_pct = min(100, int(round(vsz / tot * 100)))
                break
        if loaded:
            gpu_layers = int(round(arch_info["n_layers"] * (gpu_pct / 100.0)))
        else:
            gpu_layers = arch_info["n_layers"]
        kv_quant = "FP16"
        backend_label = "Ollama GPU (Vulkan)"

    elif prov == "llama_engine":
        st = big_models_engine.get_state()
        prof = big_models_engine.get_profile(mod) if mod and mod != "local-big-model" else None
        params = dict((prof or {}).get("params") or st.get("active_params") or {})
        mpath = str(params.get("model_path") or "")
        if mpath and os.path.isfile(mpath):
            size_gb = round(os.path.getsize(mpath) / (1024 ** 3), 2)
            gg_meta = read_gguf_metadata(mpath)
            if gg_meta:
                arch_info.update(_extract_arch_fields(gg_meta))
        loaded = bool(st.get("running") and st.get("status") == "running")
        ngl = int(params.get("ngl", 99) if params.get("ngl") is not None else 99)
        backend_name = str(params.get("backend", "vulkan")).lower()
        cpu_moe = bool(params.get("cpu_moe"))
        load_mode = str(params.get("load_mode", "auto")).lower()
        kv_quant = str(params.get("kv_k", "q8_0")).upper()
        if backend_name == "cpu":
            gpu_layers = 0
            gpu_pct = 0
        else:
            gpu_layers = min(arch_info["n_layers"], ngl)
            gpu_pct = min(100, int(round((gpu_layers / max(1, arch_info["n_layers"])) * (45 if cpu_moe else 100))))
        if size_gb > 0:
            vram_gb = round(size_gb * (gpu_pct / 100.0), 2)
            ram_gb = round(max(0.0, size_gb - vram_gb), 2)
        backend_label = f"Big Engine ({backend_name.upper()})"
        if not arch_info["name"] or arch_info["name"] == "local-big-model":
            arch_info["name"] = st.get("active_model_name") or (prof or {}).get("name") or mod

    else:
        device_mode = "cloud"
        loaded = True
        gpu_pct = 100
        gpu_layers = arch_info["n_layers"]
        kv_quant = "CLOUD"
        backend_label = f"Cloud API ({prov.upper()})"
        arch_info["name"] = mod or prov
        arch_info["n_layers"] = 48
        arch_info["quant"] = "BF16"

    if arch_info["n_experts"] > 0:
        active_weight_pct = max(6, min(100, int(round((max(1, arch_info["n_experts_used"]) / arch_info["n_experts"]) * 100))))
    else:
        active_weight_pct = 100

    columns = _build_columns(
        n_layers=arch_info["n_layers"],
        n_experts=arch_info["n_experts"],
        n_experts_used=arch_info["n_experts_used"],
        gpu_layers=gpu_layers,
        cpu_moe=cpu_moe,
        load_mode=load_mode,
        device_mode=device_mode,
        loaded=loaded,
        quant=arch_info["quant"],
        n_head=arch_info["n_head"],
        n_head_kv=arch_info["n_head_kv"],
        n_embd=arch_info["n_embd"],
        kv_quant=kv_quant,
    )

    return {
        "provider": prov,
        "model": mod,
        "display_name": arch_info["name"] or mod or "Модель не выбрана",
        "arch": arch_info["arch"],
        "size_label": arch_info["size_label"],
        "quant": arch_info["quant"] or "Q4",
        "n_layers": arch_info["n_layers"],
        "n_embd": arch_info["n_embd"],
        "n_ff": arch_info["n_ff"],
        "n_head": arch_info["n_head"],
        "n_head_kv": arch_info["n_head_kv"],
        "n_experts": arch_info["n_experts"],
        "n_experts_used": arch_info["n_experts_used"],
        "is_moe": arch_info["n_experts"] > 0,
        "active_weight_pct": active_weight_pct,
        "loaded": loaded,
        "device_mode": device_mode,
        "backend_label": backend_label,
        "gpu_pct": gpu_pct,
        "gpu_layers": gpu_layers,
        "cpu_moe": cpu_moe,
        "kv_quant": kv_quant,
        "size_gb": size_gb,
        "vram_gb": vram_gb,
        "ram_gb": ram_gb,
        "columns": columns,
    }
