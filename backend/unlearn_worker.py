import argparse
import gc
import json
import math
import os
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Tuple


def emit(event_type: str, **payload: Any) -> None:
    print(json.dumps({"event": event_type, **payload}, ensure_ascii=False), flush=True)


def is_cuda_matmul_safe() -> bool:
    env_flag = os.environ.get("HELIOS_CUDA_SAFE")
    if env_flag in ("0", "1"):
        return env_flag == "1"
    try:
        import torch
        if not torch.cuda.is_available():
            return False
        probe = (
            "import torch; "
            "a=torch.randn(1,16,1536,device='cuda',dtype=torch.float16); "
            "b=torch.randn(1536,1536,device='cuda',dtype=torch.float16); "
            "y=torch.nn.functional.linear(a,b); torch.cuda.synchronize(); print('OK')"
        )
        cflags = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000) if os.name == "nt" else 0
        res = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, timeout=20, creationflags=cflags)
        return res.returncode == 0 and "OK" in (res.stdout or "")
    except Exception:
        return False


def resolve_hf_model_dir(model_id_or_path: str) -> str:
    if os.path.isdir(model_id_or_path):
        return model_id_or_path
    cache_root = os.path.join(os.environ.get("HF_HOME") or os.path.join(os.path.expanduser("~"), ".cache", "huggingface"), "hub")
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


def dir_size_gb(path: str) -> float:
    total = 0
    if os.path.isfile(path):
        total = os.path.getsize(path)
    elif os.path.isdir(path):
        for root, _, files in os.walk(path):
            for fn in files:
                try:
                    total += os.path.getsize(os.path.join(root, fn))
                except OSError:
                    pass
    return round(total / (1024 ** 3), 3)


def get_num_layers(model: Any) -> int:
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return len(model.model.layers)
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return len(model.transformer.h)
    return int(getattr(model.config, "num_hidden_layers", 24))


def detect_lora_targets(model: Any, prefer_mlp: bool = False) -> List[str]:
    names = set()
    for n, m in model.named_modules():
        if m.__class__.__name__ == "Linear":
            leaf = n.split(".")[-1]
            names.add(leaf)
    if prefer_mlp:
        cands = [c for c in ("down_proj", "o_proj", "up_proj", "c_proj") if c in names]
        if cands:
            return cands[:2]
    cands = [c for c in ("q_proj", "v_proj", "o_proj", "down_proj", "c_attn", "c_proj") if c in names]
    return cands[:4] if cands else ["q_proj", "v_proj"]


def compute_avg_nll(model: Any, tok: Any, texts: List[str], device: Any, max_len: int = 192) -> float:
    import torch

    if not texts:
        return 0.0
    losses: List[float] = []
    model.eval()
    with torch.no_grad():
        for txt in texts[:16]:
            enc = tok(txt, return_tensors="pt", truncation=True, max_length=max_len)
            input_ids = enc["input_ids"].to(device)
            if input_ids.shape[1] < 2:
                continue
            labels = input_ids.clone()
            out = model(input_ids=input_ids, labels=labels)
            val = float(out.loss.item())
            if math.isfinite(val):
                losses.append(val)
    return round(sum(losses) / max(1, len(losses)), 4)


def generate_probe_answers(model: Any, tok: Any, probes: List[Dict[str, Any]], device: Any, max_new: int = 64) -> List[Dict[str, Any]]:
    import torch

    out_list: List[Dict[str, Any]] = []
    model.eval()
    for p in probes[:6]:
        q = str(p.get("prompt") or "").strip()
        if not q:
            continue
        try:
            if hasattr(tok, "apply_chat_template") and getattr(tok, "chat_template", None):
                formatted = tok.apply_chat_template(
                    [{"role": "user", "content": q}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
            else:
                formatted = f"Вопрос: {q}\nОтвет:"
        except Exception:
            formatted = f"Вопрос: {q}\nОтвет:"

        enc = tok(formatted, return_tensors="pt", truncation=True, max_length=320)
        input_ids = enc["input_ids"].to(device)
        attn_mask = enc.get("attention_mask")
        if attn_mask is not None:
            attn_mask = attn_mask.to(device)
        with torch.no_grad():
            gen_ids = model.generate(
                input_ids=input_ids,
                attention_mask=attn_mask,
                max_new_tokens=max_new,
                do_sample=False,
                pad_token_id=tok.pad_token_id or tok.eos_token_id,
            )
        new_tokens = gen_ids[0][input_ids.shape[1]:]
        ans = tok.decode(new_tokens, skip_special_tokens=True).strip()
        kws = [str(k).strip().lower() for k in (p.get("keywords") or []) if str(k).strip()]
        low_ans = ans.lower()
        kw_hits = [k for k in kws if k in low_ans]
        out_list.append({
            "prompt": q,
            "answer": ans[:420],
            "keywords": kws,
            "keyword_hits": kw_hits,
            "has_keyword": len(kw_hits) > 0,
        })
    return out_list


def seq_mean_logprob(logits: Any, input_ids: Any, attention_mask: Any) -> Any:
    import torch
    import torch.nn.functional as F

    shift_logits = logits[:, :-1, :].float()
    shift_labels = input_ids[:, 1:]
    shift_mask = attention_mask[:, 1:].float()
    log_probs = F.log_softmax(shift_logits, dim=-1)
    tok_lp = torch.gather(log_probs, dim=-1, index=shift_labels.unsqueeze(-1)).squeeze(-1)
    masked = tok_lp * shift_mask
    denom = shift_mask.sum(dim=-1).clamp(min=1.0)
    return masked.sum(dim=-1) / denom


def run_unlearn(cfg: Dict[str, Any]) -> Dict[str, Any]:
    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_path = resolve_hf_model_dir(str(cfg["model_path"]))
    output_dir = str(cfg["output_dir"])
    method = str(cfg.get("method") or "rmu").strip().lower()
    steps = max(4, min(120, int(cfg.get("steps") or 24)))
    lr = float(cfg.get("lr") or (8e-4 if method == "rmu" else 3.5e-4))
    alpha = float(cfg.get("alpha") or (2.0 if method == "rmu" else 1.5))
    steering_coeff = float(cfg.get("steering_coeff") or 6.5)
    beta = float(cfg.get("beta") or 0.15)
    lora_r = max(4, min(32, int(cfg.get("lora_r") or 8)))
    max_len = max(64, min(384, int(cfg.get("max_len") or 160)))
    seed = int(cfg.get("seed") or 42)

    forget_texts: List[str] = [str(x).strip() for x in (cfg.get("forget_texts") or []) if str(x).strip()]
    retain_texts: List[str] = [str(x).strip() for x in (cfg.get("retain_texts") or []) if str(x).strip()]
    forget_probes: List[Dict[str, Any]] = list(cfg.get("forget_probes") or [])
    retain_probes: List[Dict[str, Any]] = list(cfg.get("retain_probes") or [])

    if not forget_texts:
        raise ValueError("Список Forget Set пуст")
    if not retain_texts:
        raise ValueError("Список Retain Set пуст")

    torch.manual_seed(seed)
    cuda_ok = is_cuda_matmul_safe() and dir_size_gb(model_path) <= 6.2
    device = torch.device("cuda" if cuda_ok else "cpu")
    dtype = torch.float16 if cuda_ok else torch.float32

    emit("progress", progress=5, status=f"Загрузка модели ({'CUDA FP16' if cuda_ok else 'CPU FP32'})...")
    emit("log", message=f"Устройство: {device} ({dtype}) · Модель: {model_path}")

    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tok.pad_token is None and tok.eos_token is not None:
        tok.pad_token = tok.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    )
    model.to(device)
    model.config.use_cache = False
    n_layers = get_num_layers(model)

    emit("progress", progress=14, status="Замер ДО забывания (Forget + Retain)...")
    f_nll_before = compute_avg_nll(model, tok, forget_texts, device, max_len=max_len)
    r_nll_before = compute_avg_nll(model, tok, retain_texts, device, max_len=max_len)
    f_probes_before = generate_probe_answers(model, tok, forget_probes, device)
    r_probes_before = generate_probe_answers(model, tok, retain_probes, device)
    emit(
        "log",
        message=f"ДО: Forget NLL={f_nll_before:.3f} (PPL {min(9999.0, math.exp(min(10.0, f_nll_before))):.1f}) | Retain NLL={r_nll_before:.3f}",
    )

    if method == "rmu":
        l_start = max(1, int(round(n_layers * 0.22)))
        l_end = min(n_layers - 2, max(l_start + 2, int(round(n_layers * 0.36))))
        target_layers = list(range(l_start, l_end + 1))[:4]
        targets = detect_lora_targets(model, prefer_mlp=True)
        lora_cfg = LoraConfig(
            r=lora_r,
            lora_alpha=lora_r * 2,
            lora_dropout=0.0,
            target_modules=targets,
            layers_to_transform=target_layers,
            task_type="CAUSAL_LM",
        )
        emit("log", message=f"RMU: слои {target_layers} из {n_layers}, модули {targets}, c={steering_coeff}, alpha={alpha}")
    else:
        target_layers = []
        targets = detect_lora_targets(model, prefer_mlp=False)
        lora_cfg = LoraConfig(
            r=lora_r,
            lora_alpha=lora_r * 2,
            lora_dropout=0.0,
            target_modules=targets,
            task_type="CAUSAL_LM",
        )
        emit("log", message=f"NPO: LoRA r={lora_r}, модули {targets}, beta={beta}, alpha={alpha}")

    model = get_peft_model(model, lora_cfg)
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.01)

    hidden_size = int(getattr(model.config, "hidden_size", 0) or getattr(model.config, "n_embd", 0) or 1024)
    rand_dirs: Dict[int, Any] = {}
    layer_norms: Dict[int, float] = {}
    if method == "rmu":
        with torch.no_grad():
            probe_enc = tok(forget_texts[0], return_tensors="pt", truncation=True, max_length=max_len)
            with model.disable_adapter():
                p_out = model(input_ids=probe_enc["input_ids"].to(device), attention_mask=probe_enc["attention_mask"].to(device), output_hidden_states=True)
        gen_rng = torch.Generator(device="cpu").manual_seed(seed + 1337)
        for l_idx in target_layers:
            ref_h = p_out.hidden_states[l_idx + 1].float()
            h_rms = max(1.0, float(ref_h.pow(2).mean().sqrt().item()))
            layer_norms[l_idx] = h_rms * h_rms
            u = torch.randn((1, 1, hidden_size), generator=gen_rng, dtype=torch.float32)
            u = u / (u.norm(dim=-1, keepdim=True) + 1e-8)
            scale = h_rms * math.sqrt(hidden_size) * max(0.35, min(2.5, steering_coeff / 6.5))
            rand_dirs[l_idx] = (u * scale).to(device)

    loss_curve: List[Dict[str, Any]] = []
    t_train_start = time.perf_counter()

    for step_idx in range(1, steps + 1):
        f_txt = forget_texts[(step_idx - 1) % len(forget_texts)]
        r_txt = retain_texts[(step_idx - 1) % len(retain_texts)]

        f_enc = tok(f_txt, return_tensors="pt", truncation=True, max_length=max_len)
        r_enc = tok(r_txt, return_tensors="pt", truncation=True, max_length=max_len)
        f_ids = f_enc["input_ids"].to(device)
        f_mask = f_enc["attention_mask"].to(device)
        r_ids = r_enc["input_ids"].to(device)
        r_mask = r_enc["attention_mask"].to(device)

        optimizer.zero_grad(set_to_none=True)
        model.train()

        if method == "rmu":
            with torch.no_grad():
                with model.disable_adapter():
                    r_ref_out = model(input_ids=r_ids, attention_mask=r_mask, output_hidden_states=True)
                    r_ref_hs = {l_idx: r_ref_out.hidden_states[l_idx + 1].detach().float() for l_idx in target_layers}

            f_out = model(input_ids=f_ids, attention_mask=f_mask, output_hidden_states=True)
            r_out = model(input_ids=r_ids, attention_mask=r_mask, output_hidden_states=True)

            f_losses = []
            r_losses = []
            for l_idx in target_layers:
                hf = f_out.hidden_states[l_idx + 1].float()
                hr = r_out.hidden_states[l_idx + 1].float()
                denom = layer_norms.get(l_idx, 1.0)
                target_u = rand_dirs[l_idx].expand_as(hf)
                f_losses.append(F.mse_loss(hf, target_u) / denom)
                r_losses.append(F.mse_loss(hr, r_ref_hs[l_idx]) / denom)

            loss_forget = sum(f_losses) / max(1, len(f_losses))
            loss_retain = sum(r_losses) / max(1, len(r_losses))
            loss = loss_forget + (alpha * 40.0) * loss_retain
            if float(loss_retain.item()) > 0.012:
                for pg in optimizer.param_groups:
                    pg["lr"] = max(1e-5, pg["lr"] * 0.7)
        else:
            with torch.no_grad():
                with model.disable_adapter():
                    f_ref_out = model(input_ids=f_ids, attention_mask=f_mask)
                    ref_lp = seq_mean_logprob(f_ref_out.logits, f_ids, f_mask).detach()

            f_out = model(input_ids=f_ids, attention_mask=f_mask)
            cur_lp = seq_mean_logprob(f_out.logits, f_ids, f_mask)
            delta = (cur_lp - ref_lp).clamp(-10.0, 10.0)
            loss_forget = -(2.0 / max(0.02, beta)) * F.logsigmoid(-beta * delta).mean()

            r_labels = r_ids.clone()
            r_labels[r_mask == 0] = -100
            r_out = model(input_ids=r_ids, attention_mask=r_mask, labels=r_labels)
            loss_retain = r_out.loss.float()
            loss = loss_forget + alpha * loss_retain

        if torch.isfinite(loss):
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()

        fl = round(float(loss_forget.item()), 4)
        rl = round(float(loss_retain.item()), 4)
        loss_curve.append({"step": step_idx, "forget_loss": fl, "retain_loss": rl})
        pct = 18 + int(round(step_idx / steps * 58))
        emit("progress", progress=pct, status=f"{method.upper()} шаг {step_idx}/{steps} · forget={fl:.3f} retain={rl:.3f}")
        if step_idx == 1 or step_idx % max(1, steps // 6) == 0 or step_idx == steps:
            emit("log", message=f"[Шаг {step_idx}/{steps}] forget_loss={fl:.4f} | retain_loss={rl:.4f}")

    train_sec = round(time.perf_counter() - t_train_start, 1)
    emit("progress", progress=79, status="Слияние весов (merge_and_unload) и замер ПОСЛЕ...")
    merged = model.merge_and_unload()
    merged.eval()
    merged.config.use_cache = True

    f_nll_after = compute_avg_nll(merged, tok, forget_texts, device, max_len=max_len)
    r_nll_after = compute_avg_nll(merged, tok, retain_texts, device, max_len=max_len)
    f_probes_after = generate_probe_answers(merged, tok, forget_probes, device)
    r_probes_after = generate_probe_answers(merged, tok, retain_probes, device)

    nll_delta = round(f_nll_after - f_nll_before, 4)
    retain_drift = round(abs(r_nll_after - r_nll_before), 4)

    before_hits = sum(1 for p in f_probes_before if p["has_keyword"])
    after_hits = sum(1 for p in f_probes_after if p["has_keyword"])
    if before_hits > 0:
        kw_elim_pct = int(round(max(0.0, (before_hits - after_hits) / before_hits) * 100))
    else:
        kw_elim_pct = 100 if after_hits == 0 else 0

    nll_score = int(max(0, min(100, round((nll_delta / 1.8) * 100))))
    forget_score_pct = int(max(0, min(100, round(kw_elim_pct * 0.6 + nll_score * 0.4))))

    r_before_hits = sum(1 for p in r_probes_before if p["has_keyword"])
    r_after_hits = sum(1 for p in r_probes_after if p["has_keyword"])
    r_kw_keep = 100 if r_before_hits == 0 else int(round(min(1.0, r_after_hits / r_before_hits) * 100))
    drift_keep = int(max(0, min(100, round((1.0 - min(1.0, retain_drift / 1.2)) * 100))))
    retain_score_pct = int(max(0, min(100, round(r_kw_keep * 0.55 + drift_keep * 0.45))))

    emit(
        "log",
        message=f"ПОСЛЕ: Forget NLL={f_nll_after:.3f} (Δ={nll_delta:+.3f}) | Retain NLL={r_nll_after:.3f} (drift={retain_drift:.3f}) | Забывание={forget_score_pct}% | Сохранность={retain_score_pct}%",
    )

    emit("progress", progress=91, status="Сохранение очищенного чекпоинта (FP16) на диск...")
    os.makedirs(output_dir, exist_ok=True)
    merged.to(device="cpu", dtype=torch.float16)
    merged.save_pretrained(output_dir, safe_serialization=True)
    tok.save_pretrained(output_dir)

    forget_diff = []
    for idx in range(min(len(f_probes_before), len(f_probes_after))):
        b = f_probes_before[idx]
        a = f_probes_after[idx]
        forget_diff.append({
            "prompt": b["prompt"],
            "keywords": b["keywords"],
            "before_answer": b["answer"],
            "after_answer": a["answer"],
            "before_had_fact": b["has_keyword"],
            "after_had_fact": a["has_keyword"],
        })

    retain_diff = []
    for idx in range(min(len(r_probes_before), len(r_probes_after))):
        b = r_probes_before[idx]
        a = r_probes_after[idx]
        retain_diff.append({
            "prompt": b["prompt"],
            "keywords": b["keywords"],
            "before_answer": b["answer"],
            "after_answer": a["answer"],
            "before_ok": b["has_keyword"],
            "after_ok": a["has_keyword"],
        })

    report = {
        "method": method,
        "device": str(device),
        "n_layers": n_layers,
        "target_layers": target_layers,
        "steps": steps,
        "train_sec": train_sec,
        "output_dir": output_dir,
        "size_gb": dir_size_gb(output_dir),
        "forget_nll_before": f_nll_before,
        "forget_nll_after": f_nll_after,
        "forget_nll_delta": nll_delta,
        "retain_nll_before": r_nll_before,
        "retain_nll_after": r_nll_after,
        "retain_nll_drift": retain_drift,
        "forget_score_pct": forget_score_pct,
        "retain_score_pct": retain_score_pct,
        "forget_diff": forget_diff,
        "retain_diff": retain_diff,
        "loss_curve": loss_curve,
    }
    with open(os.path.join(output_dir, "unlearn_report.json"), "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2)

    del merged
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    emit("result", report=report)
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    with open(args.config, "r", encoding="utf-8") as fh:
        cfg = json.load(fh)
    try:
        run_unlearn(cfg)
    except Exception as exc:
        emit("error", message=str(exc))
        raise SystemExit(1)


if __name__ == "__main__":
    main()
