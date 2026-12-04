import argparse
import gc
import json
import os
import shutil
import subprocess
import sys
import time
from typing import Any, Dict, List

_CUDA_SAFE_CACHE = None


def is_cuda_matmul_safe() -> bool:
    global _CUDA_SAFE_CACHE
    if _CUDA_SAFE_CACHE is not None:
        return _CUDA_SAFE_CACHE
    env_flag = os.environ.get("HELIOS_CUDA_SAFE")
    if env_flag in ("0", "1"):
        _CUDA_SAFE_CACHE = env_flag == "1"
        return _CUDA_SAFE_CACHE
    try:
        import torch
        if not torch.cuda.is_available():
            _CUDA_SAFE_CACHE = False
            return False
        probe = (
            "import torch; "
            "a=torch.randn(1,16,1536,device='cuda',dtype=torch.float16); "
            "b=torch.randn(1536,1536,device='cuda',dtype=torch.float16); "
            "y=torch.nn.functional.linear(a,b); torch.cuda.synchronize(); print('OK')"
        )
        cflags = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000) if os.name == "nt" else 0
        res = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, timeout=20, creationflags=cflags)
        _CUDA_SAFE_CACHE = res.returncode == 0 and "OK" in (res.stdout or "")
    except Exception:
        _CUDA_SAFE_CACHE = False
    return _CUDA_SAFE_CACHE


def emit(event_type: str, **payload: Any) -> None:
    msg = {"event": event_type, **payload}
    print(json.dumps(msg, ensure_ascii=False), flush=True)


def dir_size_gb(path: str) -> float:
    total = 0
    if os.path.isfile(path):
        total = os.path.getsize(path)
    elif os.path.isdir(path):
        for root, _, files in os.walk(path):
            for fn in files:
                fp = os.path.join(root, fn)
                try:
                    total += os.path.getsize(fp)
                except OSError:
                    pass
    return round(total / (1024 ** 3), 3)


def resolve_hf_model_dir(model_id_or_path: str) -> str:
    if os.path.isdir(model_id_or_path):
        return model_id_or_path
    cache_root = os.path.join(os.path.expanduser("~"), ".cache", "huggingface", "hub")
    safe = "models--" + model_id_or_path.replace("/", "--")
    snaps = os.path.join(cache_root, safe, "snapshots")
    if os.path.isdir(snaps):
        entries = sorted(
            [os.path.join(snaps, d) for d in os.listdir(snaps) if os.path.isdir(os.path.join(snaps, d))],
            key=lambda p: os.path.getmtime(p),
            reverse=True,
        )
        if entries:
            return entries[0]
    return model_id_or_path


def get_transformer_layers(model: Any):
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return model.transformer.h
    if hasattr(model, "gpt_neox") and hasattr(model.gpt_neox, "layers"):
        return model.gpt_neox.layers
    return None


def load_hf_for_eval(model_path: str, prefer_gpu: bool = True):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tok.pad_token is None and tok.eos_token is not None:
        tok.pad_token = tok.eos_token

    has_cuda = prefer_gpu and is_cuda_matmul_safe()
    size_gb = dir_size_gb(model_path)
    kwargs: Dict[str, Any] = {"trust_remote_code": True, "low_cpu_mem_usage": True}

    if has_cuda and size_gb <= 6.2:
        kwargs["torch_dtype"] = torch.float16
        kwargs["device_map"] = "auto"
    elif has_cuda:
        try:
            from transformers import BitsAndBytesConfig
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_quant_type="nf4",
            )
            kwargs["device_map"] = "auto"
        except Exception:
            kwargs["torch_dtype"] = torch.float16
            kwargs["device_map"] = "auto"
    else:
        emit("log", message="CUDA cuBLAS несовместим с AVX-512 на этом CPU — безопасный многопоточный режим CPU")
        kwargs["torch_dtype"] = torch.float32
        kwargs["device_map"] = "cpu"

    model = AutoModelForCausalLM.from_pretrained(model_path, **kwargs)
    model.eval()
    return model, tok


def load_hf_cpu_fp16(model_path: str):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tok.pad_token is None and tok.eos_token is not None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.float16,
        device_map="cpu",
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    )
    model.eval()
    return model, tok


def cleanup_mem() -> None:
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def cmd_analyze(cfg: Dict[str, Any]) -> Dict[str, Any]:
    import torch
    import torch.nn.functional as F

    model_path = resolve_hf_model_dir(cfg["model_path"])
    texts: List[str] = cfg.get("calibration_texts") or [
        "def quicksort(arr):\n    if len(arr) <= 1:\n        return arr\n    pivot = arr[len(arr)//2]\n    return quicksort([x for x in arr if x < pivot]) + [x for x in arr if x == pivot] + quicksort([x for x in arr if x > pivot])",
        "Напиши чистую функцию на Python для подсчёта частоты слов с обработкой ошибок и типами.",
    ]
    emit("log", message=f"Загрузка модели для анализа слоёв ShortGPT: {os.path.basename(model_path)}")
    model, tok = load_hf_for_eval(model_path, prefer_gpu=True)
    layers = get_transformer_layers(model)
    n_layers = len(layers) if layers is not None else int(getattr(model.config, "num_hidden_layers", 0))
    if not n_layers:
        raise RuntimeError("Не удалось определить слои Transformer у выбранной модели")

    bi_sums = [0.0] * n_layers
    bi_counts = [0] * n_layers
    hooks = []

    def make_hook(idx: int):
        def _hook(_mod, inp, out):
            x = inp[0] if isinstance(inp, tuple) else inp
            y = out[0] if isinstance(out, tuple) else out
            if not isinstance(x, torch.Tensor) or not isinstance(y, torch.Tensor):
                return
            xf = x.detach().float().reshape(-1, x.shape[-1])
            yf = y.detach().float().reshape(-1, y.shape[-1])
            n = min(xf.shape[0], yf.shape[0])
            if n == 0:
                return
            cos = F.cosine_similarity(xf[:n], yf[:n], dim=-1).mean().item()
            bi_sums[idx] += max(0.0, min(2.0, 1.0 - float(cos)))
            bi_counts[idx] += 1
        return _hook

    for i, layer in enumerate(layers):
        hooks.append(layer.register_forward_hook(make_hook(i)))

    device = next(model.parameters()).device
    try:
        with torch.no_grad():
            sample_cap = min(6, len(texts))
            for ti, txt in enumerate(texts[:sample_cap]):
                emit("progress", pct=int(15 + (ti + 1) / max(1, sample_cap) * 75), message=f"Прогон калибровки {ti + 1}/{sample_cap}")
                enc = tok(txt, return_tensors="pt", truncation=True, max_length=256)
                enc = {k: v.to(device) for k, v in enc.items()}
                model(**enc, use_cache=False)
    finally:
        for h in hooks:
            h.remove()

    layer_scores = []
    for i in range(n_layers):
        score = round(bi_sums[i] / max(1, bi_counts[i]), 5)
        protected = i < 2 or i >= n_layers - 4
        layer_scores.append({
            "layer": i,
            "importance": score,
            "protected": protected,
        })

    ranked_lazy = sorted([x for x in layer_scores if not x["protected"]], key=lambda x: x["importance"])
    size_gb = dir_size_gb(model_path)
    del model
    cleanup_mem()

    return {
        "ok": True,
        "model_path": model_path,
        "n_layers": n_layers,
        "size_gb": size_gb,
        "layers": layer_scores,
        "laziest_layers": [x["layer"] for x in ranked_lazy[: max(1, n_layers // 4)]],
    }


def cmd_eval_hf(cfg: Dict[str, Any]) -> Dict[str, Any]:
    import torch

    model_path = resolve_hf_model_dir(cfg["model_path"])
    tasks: List[Dict[str, Any]] = cfg.get("tasks") or []
    system_prompt = cfg.get("system_prompt") or "Ты опытный инженер-программист. Пиши точный, рабочий код без лишней воды."
    temperature = float(cfg.get("temperature", 0.2))
    sampling = cfg.get("sampling") or {}
    top_p = float(sampling.get("top_p", 0.9))
    rep_pen = float(sampling.get("repeat_penalty", 1.05))
    max_new_tokens = int(cfg.get("max_new_tokens", 320))

    emit("log", message=f"Загрузка модели для экзамена ({len(tasks)} задач)...")
    model, tok = load_hf_for_eval(model_path, prefer_gpu=True)
    device = next(model.parameters()).device

    answers = []
    total_tokens = 0
    total_sec = 0.0

    for idx, task in enumerate(tasks):
        prompt = task.get("prompt", "")
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ]
        if hasattr(tok, "apply_chat_template"):
            text_in = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        else:
            text_in = f"{system_prompt}\n\nUser: {prompt}\nAssistant:"

        enc = tok(text_in, return_tensors="pt", truncation=True, max_length=1536)
        enc = {k: v.to(device) for k, v in enc.items()}
        t0 = time.time()
        with torch.no_grad():
            gen_kwargs: Dict[str, Any] = {
                "max_new_tokens": max_new_tokens,
                "pad_token_id": tok.pad_token_id,
                "eos_token_id": tok.eos_token_id,
                "repetition_penalty": rep_pen,
            }
            if temperature > 0.05:
                gen_kwargs["do_sample"] = True
                gen_kwargs["temperature"] = temperature
                gen_kwargs["top_p"] = top_p
            else:
                gen_kwargs["do_sample"] = False
            out_ids = model.generate(**enc, **gen_kwargs)
        dt = max(0.05, time.time() - t0)
        new_ids = out_ids[0][enc["input_ids"].shape[1]:]
        gen_toks = int(new_ids.shape[0])
        total_tokens += gen_toks
        total_sec += dt
        ans_text = tok.decode(new_ids, skip_special_tokens=True).strip()
        answers.append({
            "task_id": task.get("id", f"t{idx}"),
            "answer": ans_text,
            "tokens": gen_toks,
            "tps": round(gen_toks / dt, 1),
        })
        emit("progress", pct=int((idx + 1) / max(1, len(tasks)) * 100), message=f"Экзамен {idx + 1}/{len(tasks)} ({round(gen_toks / dt, 1)} ток/с)")

    avg_tps = round(total_tokens / max(0.1, total_sec), 1)
    size_gb = dir_size_gb(model_path)
    layers = get_transformer_layers(model)
    n_layers = len(layers) if layers is not None else int(getattr(model.config, "num_hidden_layers", 0))
    del model
    cleanup_mem()

    return {
        "ok": True,
        "answers": answers,
        "avg_tps": avg_tps,
        "size_gb": size_gb,
        "n_layers": n_layers,
    }


def cmd_layer_prune(cfg: Dict[str, Any]) -> Dict[str, Any]:
    import torch.nn as nn

    src = resolve_hf_model_dir(cfg["model_path"])
    dst = cfg["output_dir"]
    drop_indices = sorted(set(int(i) for i in (cfg.get("drop_indices") or [])))
    os.makedirs(dst, exist_ok=True)

    emit("log", message=f"Алгоритм ShortGPT Layer Pruning: удаление слоёв {drop_indices}")
    model, tok = load_hf_cpu_fp16(src)
    layers = get_transformer_layers(model)
    if layers is None:
        raise RuntimeError("Не удалось получить список слоёв модели")
    orig_n = len(layers)
    safe_drop = [i for i in drop_indices if 2 <= i < orig_n - 4]
    if not safe_drop:
        raise RuntimeError("Нет безопасных слоёв для удаления")

    kept = [layer for i, layer in enumerate(layers) if i not in safe_drop]
    for new_i, layer in enumerate(kept):
        if hasattr(layer, "self_attn") and hasattr(layer.self_attn, "layer_idx"):
            layer.self_attn.layer_idx = new_i
        if hasattr(layer, "layer_idx"):
            layer.layer_idx = new_i

    if hasattr(model, "model") and hasattr(model.model, "layers"):
        model.model.layers = nn.ModuleList(kept)
    elif hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        model.transformer.h = nn.ModuleList(kept)
    elif hasattr(model, "gpt_neox") and hasattr(model.gpt_neox, "layers"):
        model.gpt_neox.layers = nn.ModuleList(kept)

    model.config.num_hidden_layers = len(kept)
    if hasattr(model.config, "layer_types") and isinstance(model.config.layer_types, list):
        model.config.layer_types = [t for i, t in enumerate(model.config.layer_types) if i not in safe_drop]

    emit("progress", pct=70, message=f"Сохранение модели ({len(kept)} из {orig_n} слоёв)...")
    model.save_pretrained(dst, safe_serialization=True)
    tok.save_pretrained(dst)
    size_gb = dir_size_gb(dst)
    del model
    cleanup_mem()

    return {
        "ok": True,
        "output_dir": dst,
        "orig_layers": orig_n,
        "new_layers": len(kept),
        "dropped_layers": safe_drop,
        "size_gb": size_gb,
    }


def cmd_svd_laser(cfg: Dict[str, Any]) -> Dict[str, Any]:
    import torch

    src = resolve_hf_model_dir(cfg["model_path"])
    dst = cfg["output_dir"]
    rank_ratio = max(0.45, min(0.96, float(cfg.get("rank_ratio", 0.80))))
    top_layers = max(1, int(cfg.get("top_layers", 4)))
    os.makedirs(dst, exist_ok=True)

    emit("log", message=f"Алгоритм LASER SVD-очистки: верхние {top_layers} слоёв, сохранение ранга {int(rank_ratio * 100)}%")
    model, tok = load_hf_cpu_fp16(src)
    layers = get_transformer_layers(model)
    if layers is None:
        raise RuntimeError("Не удалось получить список слоёв модели")
    n_layers = len(layers)
    start_idx = max(2, n_layers - top_layers)
    cleaned = []

    with torch.no_grad():
        for li in range(start_idx, n_layers):
            layer = layers[li]
            mlp = getattr(layer, "mlp", None)
            target_proj = getattr(mlp, "down_proj", None) if mlp is not None else None
            if target_proj is None or not hasattr(target_proj, "weight"):
                continue
            w = target_proj.weight.data.float()
            u, s, vh = torch.linalg.svd(w, full_matrices=False)
            k = max(8, min(s.shape[0], int(round(s.shape[0] * rank_ratio))))
            w_clean = (u[:, :k] * s[:k]) @ vh[:k, :]
            target_proj.weight.data.copy_(w_clean.to(target_proj.weight.dtype))
            cleaned.append(li)
            emit("progress", pct=int(15 + (li - start_idx + 1) / max(1, n_layers - start_idx) * 60), message=f"SVD очищен слой L{li} (ранг {k}/{s.shape[0]})")

    emit("progress", pct=82, message="Сохранение очищенных весов...")
    model.save_pretrained(dst, safe_serialization=True)
    tok.save_pretrained(dst)
    size_gb = dir_size_gb(dst)
    del model
    cleanup_mem()

    return {
        "ok": True,
        "output_dir": dst,
        "cleaned_layers": cleaned,
        "rank_ratio": rank_ratio,
        "n_layers": n_layers,
        "size_gb": size_gb,
    }


def cmd_wanda_clean(cfg: Dict[str, Any]) -> Dict[str, Any]:
    import torch

    src = resolve_hf_model_dir(cfg["model_path"])
    dst = cfg["output_dir"]
    sparsity = max(0.03, min(0.30, float(cfg.get("sparsity", 0.12))))
    os.makedirs(dst, exist_ok=True)

    emit("log", message=f"Алгоритм очистки слабых весов (Magnitude/Wanda): порог {int(sparsity * 100)}%")
    model, tok = load_hf_cpu_fp16(src)
    layers = get_transformer_layers(model)
    if layers is None:
        raise RuntimeError("Не удалось получить список слоёв модели")
    n_layers = len(layers)
    zeroed_total = 0
    param_total = 0

    with torch.no_grad():
        for li in range(2, max(2, n_layers - 1)):
            mlp = getattr(layers[li], "mlp", None)
            if mlp is None:
                continue
            for name in ("gate_proj", "up_proj", "down_proj"):
                proj = getattr(mlp, name, None)
                if proj is None or not hasattr(proj, "weight"):
                    continue
                w = proj.weight.data
                abs_w = w.abs().float()
                k_drop = max(1, int(abs_w.shape[1] * sparsity))
                thresh = torch.kthvalue(abs_w, k_drop, dim=1, keepdim=True).values
                mask = (abs_w > thresh).to(w.dtype)
                w.mul_(mask)
                zeroed_total += int((mask == 0).sum().item())
                param_total += int(w.numel())
            emit("progress", pct=int(15 + (li + 1) / max(1, n_layers) * 65), message=f"Очистка MLP слоя L{li}/{n_layers}")

    model.save_pretrained(dst, safe_serialization=True)
    tok.save_pretrained(dst)
    size_gb = dir_size_gb(dst)
    del model
    cleanup_mem()

    return {
        "ok": True,
        "output_dir": dst,
        "n_layers": n_layers,
        "sparsity_actual": round(zeroed_total / max(1, param_total), 4),
        "size_gb": size_gb,
    }


def cmd_qlora_heal(cfg: Dict[str, Any]) -> Dict[str, Any]:
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    src = resolve_hf_model_dir(cfg["model_path"])
    dst = cfg["output_dir"]
    pairs: List[Dict[str, str]] = cfg.get("train_pairs") or []
    steps = max(4, min(40, int(cfg.get("steps", 14))))
    lr = float(cfg.get("lr", 2e-4))
    os.makedirs(dst, exist_ok=True)
    if not pairs:
        raise RuntimeError("Нет обучающих примеров для QLoRA-реабилитации")

    emit("log", message=f"QLoRA-реабилитация весов: {len(pairs)} примеров, {steps} шагов")
    tok = AutoTokenizer.from_pretrained(src, trust_remote_code=True)
    if tok.pad_token is None and tok.eos_token is not None:
        tok.pad_token = tok.eos_token

    has_cuda = is_cuda_matmul_safe()
    use_4bit = has_cuda
    model_kwargs: Dict[str, Any] = {"trust_remote_code": True, "low_cpu_mem_usage": True}
    if use_4bit:
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
        model_kwargs["device_map"] = "auto"
    else:
        model_kwargs["torch_dtype"] = torch.float32
        model_kwargs["device_map"] = "cpu"

    model = AutoModelForCausalLM.from_pretrained(src, **model_kwargs)
    if use_4bit:
        model = prepare_model_for_kbit_training(model)

    lora_cfg = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_cfg)
    model.train()

    encoded = []
    for p in pairs:
        u = p.get("prompt", "")
        a = p.get("answer", "")
        if not u or not a:
            continue
        msgs = [
            {"role": "system", "content": cfg.get("system_prompt") or "Ты точный и лаконичный ИИ-помощник."},
            {"role": "user", "content": u},
            {"role": "assistant", "content": a},
        ]
        if hasattr(tok, "apply_chat_template"):
            txt = tok.apply_chat_template(msgs, tokenize=False)
        else:
            txt = f"User: {u}\nAssistant: {a}"
        enc = tok(txt, return_tensors="pt", truncation=True, max_length=512)
        encoded.append(enc)

    if not encoded:
        raise RuntimeError("Обучающие пары оказались пустыми")

    device = next(model.parameters()).device
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    losses = []

    for st in range(steps):
        batch = encoded[st % len(encoded)]
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        opt.zero_grad()
        out = model(input_ids=input_ids, attention_mask=attention_mask, labels=input_ids)
        loss = out.loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        lv = round(float(loss.item()), 4)
        losses.append(lv)
        emit("progress", pct=int(10 + (st + 1) / steps * 65), message=f"QLoRA шаг {st + 1}/{steps} · loss={lv}")

    adapter_tmp = os.path.join(dst, "_tmp_adapter")
    os.makedirs(adapter_tmp, exist_ok=True)
    model.save_pretrained(adapter_tmp)
    del model, opt
    cleanup_mem()

    emit("progress", pct=82, message="Вшивка адаптера восстановления в базовые веса...")
    from peft import PeftModel
    base_cpu, _ = load_hf_cpu_fp16(src)
    merged = PeftModel.from_pretrained(base_cpu, adapter_tmp)
    merged = merged.merge_and_unload()
    merged.save_pretrained(dst, safe_serialization=True)
    tok.save_pretrained(dst)
    shutil.rmtree(adapter_tmp, ignore_errors=True)
    layers = get_transformer_layers(merged)
    n_layers = len(layers) if layers is not None else int(getattr(merged.config, "num_hidden_layers", 0))
    size_gb = dir_size_gb(dst)
    del merged, base_cpu
    cleanup_mem()

    return {
        "ok": True,
        "output_dir": dst,
        "steps": steps,
        "start_loss": losses[0] if losses else 0.0,
        "final_loss": losses[-1] if losses else 0.0,
        "n_layers": n_layers,
        "size_gb": size_gb,
    }


def cmd_probe_cuda(_cfg: Dict[str, Any]) -> Dict[str, Any]:
    return {"ok": True, "cuda_safe": bool(is_cuda_matmul_safe())}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--result", required=True)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as fh:
        cfg = json.load(fh)

    action = cfg.get("action", "")
    handlers = {
        "probe_cuda": cmd_probe_cuda,
        "analyze": cmd_analyze,
        "eval_hf": cmd_eval_hf,
        "layer_prune": cmd_layer_prune,
        "svd_laser": cmd_svd_laser,
        "wanda_clean": cmd_wanda_clean,
        "qlora_heal": cmd_qlora_heal,
    }
    fn = handlers.get(action)
    if not fn:
        res = {"ok": False, "error": f"Неизвестная операция воркера: {action}"}
    else:
        try:
            res = fn(cfg)
        except Exception as exc:
            res = {"ok": False, "error": str(exc)}

    with open(args.result, "w", encoding="utf-8") as fh:
        json.dump(res, fh, ensure_ascii=False, indent=2)
    return 0 if res.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
