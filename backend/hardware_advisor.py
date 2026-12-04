import json
import os
import platform
import re
import shutil
import subprocess
import threading
import time
from typing import Any, Dict, List, Optional

import httpx
import psutil

from backend.config import DATA_DIR, NO_WINDOW, atomic_write_json, load_config, read_json, save_config
from backend.event_bus import event_bus
from backend.providers import CancelToken, list_ollama_models, ollama_ps

BENCH_REPORT_FILE = os.path.join(DATA_DIR, "hardware_benchmark.json")

MODEL_CATALOG: List[Dict[str, Any]] = [
    {
        "name": "qwen2.5-coder:1.5b",
        "params_b": 1.5,
        "size_gb": 1.0,
        "roles": ["coding", "fast"],
        "quality": 62,
        "desc": "Сверхбыстрая компактная модель для слабых ПК и CPU-режима",
    },
    {
        "name": "qwen2.5-coder:3b",
        "params_b": 3.0,
        "size_gb": 1.9,
        "roles": ["coding", "fast"],
        "quality": 74,
        "desc": "Лёгкая модель для кода — мгновенные ответы на 4–6 ГБ VRAM",
    },
    {
        "name": "llama3.2:3b",
        "params_b": 3.2,
        "size_gb": 2.0,
        "roles": ["general", "fast"],
        "quality": 72,
        "desc": "Универсальный быстрый диалог и базовые задачи",
    },
    {
        "name": "qwen3:4b",
        "params_b": 4.0,
        "size_gb": 2.6,
        "roles": ["general", "coding", "reasoning", "fast"],
        "quality": 80,
        "desc": "Современная компактная модель с режимом рассуждений",
    },
    {
        "name": "gemma3:4b",
        "params_b": 4.0,
        "size_gb": 3.3,
        "roles": ["general", "fast"],
        "quality": 78,
        "desc": "Качественный русский язык и низкие требования к VRAM",
    },
    {
        "name": "qwen2.5-coder:7b",
        "params_b": 7.6,
        "size_gb": 4.7,
        "roles": ["coding"],
        "quality": 88,
        "desc": "Оптимальный баланс для 8 ГБ VRAM: 100% на GPU, сильный код и инструменты",
    },
    {
        "name": "qwen3:8b",
        "params_b": 8.2,
        "size_gb": 5.2,
        "roles": ["coding", "general", "reasoning"],
        "quality": 90,
        "desc": "Универсальный фаворит для 8 ГБ VRAM: сильная логика, код и русский язык",
    },
    {
        "name": "deepseek-r1:8b",
        "params_b": 8.0,
        "size_gb": 4.9,
        "roles": ["reasoning", "coding"],
        "quality": 86,
        "desc": "Специализация на пошаговых рассуждениях и алгоритмах",
    },
    {
        "name": "gemma3:12b",
        "params_b": 12.0,
        "size_gb": 8.1,
        "roles": ["general", "reasoning"],
        "quality": 91,
        "desc": "Отличный текст и аналитика; оптимально от 12 ГБ VRAM",
    },
    {
        "name": "qwen2.5-coder:14b",
        "params_b": 14.7,
        "size_gb": 9.0,
        "roles": ["coding"],
        "quality": 94,
        "desc": "Высокий уровень архитектуры и рефакторинга (12–16 ГБ VRAM)",
    },
    {
        "name": "qwen3:14b",
        "params_b": 14.8,
        "size_gb": 9.3,
        "roles": ["coding", "general", "reasoning"],
        "quality": 95,
        "desc": "Мощный универсал с рассуждениями (12–16 ГБ VRAM)",
    },
    {
        "name": "qwen2.5-coder:32b",
        "params_b": 32.5,
        "size_gb": 19.8,
        "roles": ["coding", "reasoning"],
        "quality": 98,
        "desc": "Топовая локальная кодинг-модель для 24+ ГБ VRAM",
    },
]

BENCH_PROMPTS_QUICK = [
    {
        "id": "code",
        "label": "Код на Python",
        "prompt": "Напиши только функцию на Python `is_palindrome(s: str) -> bool` без лишних пояснений.",
        "check": "code",
    },
    {
        "id": "tool",
        "label": "Формат агента",
        "prompt": 'Верни строго один JSON-объект вида {"tool": "list_files", "args": {"path": "."}} и ничего больше.',
        "check": "json",
    },
]

BENCH_PROMPTS_FULL = BENCH_PROMPTS_QUICK + [
    {
        "id": "logic",
        "label": "Логика и русский",
        "prompt": "Кратко в 3 пунктах на русском объясни, чем отличается процесс от потока.",
        "check": "ru",
    },
]


def _get_cpu_name() -> str:
    if os.name == "nt":
        try:
            out = subprocess.run(
                ["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor | Select-Object -First 1 -ExpandProperty Name)"],
                capture_output=True,
                text=True,
                timeout=4,
                creationflags=NO_WINDOW,
            ).stdout.strip()
            if out:
                return out
        except Exception:
            pass
    return platform.processor() or "Unknown CPU"


def _get_gpu_info() -> Optional[Dict[str, Any]]:
    try:
        def _to_int(val: str) -> int:
            try:
                return int(round(float(val.strip().split()[0])))
            except Exception:
                return 0

        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.free,memory.used,temperature.gpu,driver_version", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=4,
            creationflags=NO_WINDOW,
        ).stdout
        lines = [ln.strip() for ln in out.strip().splitlines() if ln.strip()]
        if lines:
            parts = [p.strip() for p in lines[0].split(",")]
            if len(parts) >= 4:
                tot = _to_int(parts[1])
                free = _to_int(parts[2])
                used = _to_int(parts[3])
                return {
                    "name": parts[0],
                    "vram_total_mb": tot,
                    "vram_free_mb": free,
                    "vram_used_mb": used,
                    "vram_total_gb": round(tot / 1024.0, 2),
                    "vram_free_gb": round(free / 1024.0, 2),
                    "temp_c": _to_int(parts[4]) if len(parts) > 4 else 0,
                    "driver": parts[5] if len(parts) > 5 else "",
                }
    except Exception:
        pass
    return None


def _run_compute_microbench() -> Dict[str, Any]:
    try:
        import torch

        if torch.cuda.is_available():
            dev = torch.device("cuda:0")
            n = 2048
            a = torch.randn((n, n), device=dev, dtype=torch.float16)
            b = torch.randn((n, n), device=dev, dtype=torch.float16)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(12):
                _ = a @ b
            torch.cuda.synchronize()
            dt = max(1e-4, time.perf_counter() - t0)
            tflops = round((12 * 2 * (n ** 3)) / dt / 1e12, 2)
            del a, b
            torch.cuda.empty_cache()
            return {"backend": "CUDA FP16", "score_tflops": tflops, "latency_ms": round(dt * 1000 / 12, 2)}
        n = 1024
        a = torch.randn((n, n), dtype=torch.float32)
        b = torch.randn((n, n), dtype=torch.float32)
        t0 = time.perf_counter()
        for _ in range(4):
            _ = a @ b
        dt = max(1e-4, time.perf_counter() - t0)
        tflops = round((4 * 2 * (n ** 3)) / dt / 1e12, 3)
        return {"backend": "CPU FP32", "score_tflops": tflops, "latency_ms": round(dt * 1000 / 4, 2)}
    except Exception:
        return {"backend": "CPU Basic", "score_tflops": 0.0, "latency_ms": 0.0}


def profile_hardware(run_microbench: bool = False) -> Dict[str, Any]:
    gpu = _get_gpu_info()
    vm = psutil.virtual_memory()
    ram_total_gb = round(vm.total / (1024 ** 3), 1)
    ram_avail_gb = round(vm.available / (1024 ** 3), 1)
    cpu_name = _get_cpu_name()
    cores_phys = psutil.cpu_count(logical=False) or 1
    cores_log = psutil.cpu_count(logical=True) or cores_phys
    disk = shutil.disk_usage(DATA_DIR)
    disk_free_gb = round(disk.free / (1024 ** 3), 1)

    vram_gb = gpu["vram_total_gb"] if gpu else 0.0
    if vram_gb >= 22:
        tier = {"code": "WORKSTATION", "label": "Workstation GPU (24+ ГБ VRAM)", "ideal_params": "14B–32B", "max_vram_model_gb": round(vram_gb * 0.82, 1)}
    elif vram_gb >= 11:
        tier = {"code": "PRO_GPU", "label": "Продвинутый GPU (12–16 ГБ VRAM)", "ideal_params": "8B–14B", "max_vram_model_gb": round(vram_gb * 0.78, 1)}
    elif vram_gb >= 7:
        tier = {"code": "MID_HIGH_GPU", "label": "Игровой GPU 8 ГБ VRAM", "ideal_params": "7B–8B (Q4)", "max_vram_model_gb": round(vram_gb * 0.75, 1)}
    elif vram_gb >= 3.5:
        tier = {"code": "ENTRY_GPU", "label": "Начальный GPU (4–6 ГБ VRAM)", "ideal_params": "3B–4B (Q4)", "max_vram_model_gb": round(vram_gb * 0.75, 1)}
    else:
        tier = {"code": "CPU_ONLY", "label": "CPU-режим (без выделенной CUDA)", "ideal_params": "1.5B–3B (Q4)", "max_vram_model_gb": 0.0}

    micro = _run_compute_microbench() if run_microbench else None
    return {
        "gpu": gpu,
        "cpu": {"name": cpu_name, "cores_physical": cores_phys, "cores_logical": cores_log},
        "ram": {"total_gb": ram_total_gb, "available_gb": ram_avail_gb, "used_pct": vm.percent},
        "disk_free_gb": disk_free_gb,
        "tier": tier,
        "microbench": micro,
        "timestamp": time.time(),
    }


def _evaluate_fit(size_gb: float, vram_gb: float, ram_gb: float) -> Dict[str, Any]:
    if vram_gb > 0:
        headroom = vram_gb - size_gb
        if headroom >= 2.0:
            return {"fit": "IDEAL_VRAM", "label": "Идеально в VRAM", "recommended_ctx": 8192 if headroom >= 3.0 else 4096, "fit_score": 100}
        if headroom >= 0.7:
            return {"fit": "TIGHT_VRAM", "label": "Впритык в VRAM", "recommended_ctx": 4096, "fit_score": 84}
        if size_gb <= vram_gb + ram_gb * 0.45:
            return {"fit": "HYBRID_RAM", "label": "Частично в RAM (медленнее)", "recommended_ctx": 4096, "fit_score": 52}
        return {"fit": "TOO_HEAVY", "label": "Слишком тяжёлая", "recommended_ctx": 2048, "fit_score": 15}
    if size_gb <= ram_gb * 0.35:
        return {"fit": "TIGHT_VRAM", "label": "Комфортно на CPU", "recommended_ctx": 4096, "fit_score": 76}
    if size_gb <= ram_gb * 0.55:
        return {"fit": "HYBRID_RAM", "label": "Тяжело для CPU", "recommended_ctx": 2048, "fit_score": 45}
    return {"fit": "TOO_HEAVY", "label": "Недостаточно ОЗУ", "recommended_ctx": 2048, "fit_score": 10}


def build_recommendations(hw: Dict[str, Any], use_case: str = "coding", installed_names: Optional[List[str]] = None) -> List[Dict[str, Any]]:
    vram_gb = hw["gpu"]["vram_total_gb"] if hw.get("gpu") else 0.0
    ram_gb = hw["ram"]["total_gb"]
    installed_set = {n.lower() for n in (installed_names or [])}
    role = use_case if use_case in ("coding", "general", "fast", "reasoning") else "coding"

    scored = []
    for item in MODEL_CATALOG:
        fit = _evaluate_fit(item["size_gb"], vram_gb, ram_gb)
        role_score = 100.0 if role in item["roles"] else 45.0
        speed_bonus = 100.0 if item["size_gb"] <= 3.5 else (75.0 if item["size_gb"] <= 6.0 else 45.0)
        installed = item["name"].lower() in installed_set or (item["name"].lower() + ":latest") in installed_set
        if role == "fast":
            total_score = round(fit["fit_score"] * 0.42 + speed_bonus * 0.33 + item["quality"] * 0.15 + role_score * 0.10, 1)
        else:
            total_score = round(fit["fit_score"] * 0.46 + item["quality"] * 0.38 + role_score * 0.16, 1)
        scored.append({
            **item,
            **fit,
            "installed": installed,
            "score": total_score,
            "fits_disk": hw["disk_free_gb"] >= item["size_gb"] + 2.0,
        })

    scored.sort(key=lambda x: (x["fit"] != "TOO_HEAVY", x["score"], x["quality"]), reverse=True)
    return scored


def _score_answer(kind: str, text: str) -> int:
    t = (text or "").strip()
    if not t:
        return 0
    if kind == "code":
        pts = 40
        if "def is_palindrome" in t:
            pts += 35
        if "[::-1]" in t or "reversed" in t or "return" in t:
            pts += 25
        return min(100, pts)
    if kind == "json":
        pts = 20
        m = re.search(r"\{.*\}", t, re.S)
        if m:
            try:
                obj = json.loads(m.group(0))
                if isinstance(obj, dict) and obj.get("tool") == "list_files":
                    pts = 100
                elif isinstance(obj, dict):
                    pts = 65
            except Exception:
                pts = 35
        return pts
    if kind == "ru":
        cyr = sum(1 for ch in t if "а" <= ch.lower() <= "я")
        pts = 45 if cyr >= 30 else 20
        if len(t) >= 80:
            pts += 30
        if any(k in t.lower() for k in ("память", "поток", "процесс")):
            pts += 25
        return min(100, pts)
    return 70


class HardwareAdvisor:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._running = False
        self._cancel_token: Optional[CancelToken] = None
        self._status: Dict[str, Any] = {
            "state": "idle",
            "progress": 0,
            "message": "Готов к тестированию вашего ПК",
            "current_model": "",
            "report": read_json(BENCH_REPORT_FILE),
            "error": None,
        }
        self._pull_state: Dict[str, Any] = {
            "running": False,
            "model": "",
            "progress": 0,
            "status": "",
            "error": None,
        }
        self._pull_token: Optional[CancelToken] = None

    def get_snapshot(self, use_case: str = "coding") -> Dict[str, Any]:
        hw = profile_hardware(run_microbench=False)
        installed = list_ollama_models()
        recs = build_recommendations(hw, use_case, [m["name"] for m in installed])
        with self._lock:
            st = dict(self._status)
            pull = dict(self._pull_state)
        return {
            "hardware": hw,
            "installed_models": installed,
            "recommendations": recs,
            "status": st,
            "pull": pull,
        }

    def start_benchmark(self, use_case: str = "coding", mode: str = "quick", models: Optional[List[str]] = None) -> Dict[str, Any]:
        with self._lock:
            if self._running:
                raise RuntimeError("Тестирование уже выполняется")
            self._running = True
            self._cancel_token = CancelToken()
            self._status.update(state="running", progress=5, message="Сканирование железа и замер GPU...", current_model="", error=None)
        threading.Thread(target=self._bench_worker, args=(use_case, mode, models, self._cancel_token), daemon=True).start()
        return {"ok": True}

    def stop_benchmark(self) -> Dict[str, Any]:
        with self._lock:
            tok = self._cancel_token
        if tok:
            tok.cancel()
            return {"ok": True, "detail": "Остановка теста..."}
        return {"ok": False, "detail": "Тест не запущен"}

    def _bench_worker(self, use_case: str, mode: str, requested_models: Optional[List[str]], token: CancelToken) -> None:
        proc_id = "hw_advisor_bench"
        event_bus.spawn_process(
            "SWARM",
            "BENCH · Подбор под ПК",
            "Анализ GPU/CPU/RAM и бенчмарк моделей",
            "HARDWARE BENCHMARK",
            code="Шаг 1: Профилирование железа и замер CUDA...",
            progress=8,
            status="RUNNING",
            proc_id=proc_id,
        )
        cfg = load_config()
        ollama_base = cfg.get("providers", {}).get("ollama", {}).get("base_url", "http://127.0.0.1:11434").rstrip("/")
        try:
            try:
                from backend.big_models_engine import big_models_engine
                if big_models_engine.get_state().get("running"):
                    big_models_engine.stop_server()
                    time.sleep(0.5)
            except Exception:
                pass
            hw = profile_hardware(run_microbench=True)
            installed = list_ollama_models(cfg)
            installed_map = {m["name"]: m for m in installed}
            target_models = [m for m in (requested_models or list(installed_map.keys())) if m in installed_map]
            prompts = BENCH_PROMPTS_FULL if mode == "full" else BENCH_PROMPTS_QUICK

            results = []
            total_jobs = max(1, len(target_models) * len(prompts))
            done_jobs = 0

            for m_idx, m_name in enumerate(target_models):
                if token.is_cancelled():
                    break
                m_meta = installed_map[m_name]
                size_gb = float(m_meta.get("size_gb") or 0.0)
                fit = _evaluate_fit(size_gb, hw["gpu"]["vram_total_gb"] if hw.get("gpu") else 0.0, hw["ram"]["total_gb"])
                test_ctx = fit["recommended_ctx"]

                with self._lock:
                    self._status.update(
                        message=f"Тестирование {m_name} ({m_idx + 1}/{len(target_models)})...",
                        current_model=m_name,
                    )

                tps_list = []
                ttft_list = []
                load_secs = []
                quality_scores = []
                gpu_pct = 0
                err_text = ""

                for p_item in prompts:
                    if token.is_cancelled():
                        break
                    done_jobs += 1
                    pct = min(94, 15 + int(done_jobs / total_jobs * 78))
                    event_bus.update_process(
                        proc_id,
                        progress=pct,
                        desc=f"Тест {m_name}: {p_item['label']}",
                        code=f"Модель: {m_name}\nТест: {p_item['label']}\nКонтекст: {test_ctx}",
                    )
                    with self._lock:
                        self._status.update(progress=pct)

                    client = httpx.Client(timeout=httpx.Timeout(220.0, connect=10.0))
                    token.register(client.close)
                    try:
                        t_req = time.perf_counter()
                        first_tok_t = None
                        content_parts = []
                        eval_count = 0
                        eval_dur = 0
                        load_dur = 0
                        payload = {
                            "model": m_name,
                            "messages": [{"role": "user", "content": p_item["prompt"]}],
                            "stream": True,
                            "think": False,
                            "options": {"temperature": 0.2, "num_ctx": test_ctx, "num_predict": 220},
                        }
                        with client.stream("POST", ollama_base + "/api/chat", json=payload) as resp:
                            if resp.status_code >= 400:
                                err_text = f"HTTP {resp.status_code}: {resp.read().decode('utf-8', errors='replace')[:200]}"
                                break
                            for line in resp.iter_lines():
                                if token.is_cancelled():
                                    break
                                if not line:
                                    continue
                                try:
                                    data = json.loads(line)
                                except ValueError:
                                    continue
                                msg = data.get("message") or {}
                                chunk = msg.get("content", "")
                                if (chunk or msg.get("thinking")) and first_tok_t is None:
                                    first_tok_t = time.perf_counter() - t_req
                                if chunk:
                                    content_parts.append(chunk)
                                if data.get("done"):
                                    eval_count = data.get("eval_count", 0)
                                    eval_dur = data.get("eval_duration", 0)
                                    load_dur = data.get("load_duration", 0)
                                    break
                        if token.is_cancelled():
                            break
                        if eval_dur > 0 and eval_count > 0:
                            tps_list.append(round(eval_count / (eval_dur / 1e9), 1))
                        if first_tok_t is not None:
                            ttft_list.append(round(first_tok_t, 2))
                        if load_dur > 0:
                            load_secs.append(round(load_dur / 1e9, 2))
                        quality_scores.append(_score_answer(p_item["check"], "".join(content_parts)))

                        ps_list = ollama_ps(cfg)
                        for ps_m in ps_list:
                            ps_name = ps_m.get("name") or ps_m.get("model", "")
                            if ps_name == m_name or ps_name.split(":")[0] == m_name.split(":")[0]:
                                tot_sz = ps_m.get("size", 0) or 1
                                vram_sz = ps_m.get("size_vram", 0)
                                gpu_pct = max(gpu_pct, min(100, int(round(vram_sz / tot_sz * 100))))
                    except Exception as exc:
                        if not token.is_cancelled():
                            err_text = str(exc)[:220]
                        break
                    finally:
                        token.unregister(client.close)
                        try:
                            client.close()
                        except Exception:
                            pass

                avg_tps = round(sum(tps_list) / len(tps_list), 1) if tps_list else 0.0
                avg_ttft = round(sum(ttft_list) / len(ttft_list), 2) if ttft_list else 0.0
                max_load = round(max(load_secs), 2) if load_secs else 0.0
                avg_qual = round(sum(quality_scores) / len(quality_scores), 1) if quality_scores else 0.0

                speed_score = min(100.0, (avg_tps / 45.0) * 100.0)
                if use_case == "fast":
                    overall = round(speed_score * 0.55 + gpu_pct * 0.20 + avg_qual * 0.25, 1)
                elif use_case == "reasoning":
                    overall = round(speed_score * 0.25 + gpu_pct * 0.15 + avg_qual * 0.60, 1)
                else:
                    overall = round(speed_score * 0.42 + gpu_pct * 0.23 + avg_qual * 0.35, 1)
                if err_text:
                    overall = 0.0

                results.append({
                    "model": m_name,
                    "size_gb": size_gb,
                    "recommended_ctx": test_ctx,
                    "fit_label": fit["label"],
                    "avg_tps": avg_tps,
                    "avg_ttft_sec": avg_ttft,
                    "load_sec": max_load,
                    "gpu_offload_pct": gpu_pct,
                    "quality_score": avg_qual,
                    "overall_score": overall,
                    "error": err_text,
                })

            results.sort(key=lambda r: r["overall_score"], reverse=True)
            recs = build_recommendations(hw, use_case, [m["name"] for m in installed])
            best_installed = next((r for r in results if not r["error"]), None)
            best_catalog = recs[0] if recs else None

            verdict_lines = []
            if hw.get("gpu"):
                verdict_lines.append(f"Обнаружена {hw['gpu']['name']} ({hw['gpu']['vram_total_gb']} ГБ VRAM), ОЗУ {hw['ram']['total_gb']} ГБ — класс «{hw['tier']['label']}».")
            else:
                verdict_lines.append(f"Выделенная CUDA GPU не найдена, ОЗУ {hw['ram']['total_gb']} ГБ — рекомендуется компактная модель {hw['tier']['ideal_params']}.")

            if best_installed:
                verdict_lines.append(
                    f"Лучшая из установленных: {best_installed['model']} "
                    f"({best_installed['avg_tps']} ток/с, в VRAM {best_installed['gpu_offload_pct']}%, качество {best_installed['quality_score']}%, балл {best_installed['overall_score']}/100)."
                )
            if best_catalog and (not best_installed or best_catalog["name"] != best_installed["model"]):
                verdict_lines.append(
                    f"Оптимальная модель под ваше железо для скачивания: {best_catalog['name']} "
                    f"(~{best_catalog['size_gb']} ГБ, {best_catalog['label']}, рекомендуемый контекст {best_catalog['recommended_ctx']})."
                )

            report = {
                "timestamp": time.time(),
                "use_case": use_case,
                "mode": mode,
                "cancelled": token.is_cancelled(),
                "hardware": hw,
                "tested_models": results,
                "recommendations": recs,
                "best_installed": best_installed,
                "best_catalog": best_catalog,
                "verdict": " ".join(verdict_lines),
            }
            if not token.is_cancelled():
                atomic_write_json(BENCH_REPORT_FILE, report)

            final_state = "stopped" if token.is_cancelled() else "done"
            with self._lock:
                self._status.update(
                    state=final_state,
                    progress=100 if final_state == "done" else self._status["progress"],
                    message="Тестирование остановлено" if final_state == "stopped" else "Подбор оптимальной модели завершён",
                    current_model="",
                    report=report,
                    error=None,
                )
            event_bus.update_process(
                proc_id,
                progress=100,
                status="DONE",
                desc=self._status["message"],
                code=report["verdict"],
            )
        except Exception as exc:
            with self._lock:
                self._status.update(state="error", message=f"Ошибка тестирования: {exc}", error=str(exc), current_model="")
            event_bus.update_process(proc_id, progress=100, status="ERROR", code=str(exc))
        finally:
            with self._lock:
                self._running = False
                self._cancel_token = None

    def apply_optimal(self, model_name: str, recommended_ctx: int = 4096) -> Dict[str, Any]:
        updated = save_config({
            "provider": "ollama",
            "model": model_name,
            "num_ctx": max(2048, min(16384, int(recommended_ctx))),
        })
        event_bus.publish("config_updated", {"model": updated["model"], "num_ctx": updated["num_ctx"]})
        return updated

    def start_pull_model(self, model_name: str) -> Dict[str, Any]:
        clean = model_name.strip()
        if not clean:
            raise ValueError("Укажите имя модели Ollama")
        with self._lock:
            if self._pull_state["running"]:
                raise RuntimeError("Уже идёт загрузка другой модели")
            self._pull_token = CancelToken()
            self._pull_state = {"running": True, "model": clean, "progress": 0, "status": "Подключение к реестру Ollama...", "error": None}
        threading.Thread(target=self._pull_worker, args=(clean, self._pull_token), daemon=True).start()
        return {"ok": True, "model": clean}

    def stop_pull(self) -> Dict[str, Any]:
        with self._lock:
            tok = self._pull_token
        if tok:
            tok.cancel()
            return {"ok": True}
        return {"ok": False}

    def _pull_worker(self, model_name: str, token: CancelToken) -> None:
        proc_id = "ollama_pull_job"
        event_bus.spawn_process("TRAIN", f"PULL · {model_name[:18]}", f"Загрузка модели {model_name} в Ollama", "OLLAMA PULL", progress=2, proc_id=proc_id)
        cfg = load_config()
        url = cfg.get("providers", {}).get("ollama", {}).get("base_url", "http://127.0.0.1:11434").rstrip("/") + "/api/pull"
        client = httpx.Client(timeout=httpx.Timeout(1800.0, connect=15.0))
        token.register(client.close)
        try:
            last_pct = -1
            with client.stream("POST", url, json={"name": model_name, "stream": True}) as resp:
                if resp.status_code >= 400:
                    raise RuntimeError(f"HTTP {resp.status_code}: {resp.read().decode('utf-8', errors='replace')[:250]}")
                for line in resp.iter_lines():
                    if token.is_cancelled():
                        break
                    if not line:
                        continue
                    try:
                        data = json.loads(line)
                    except ValueError:
                        continue
                    if data.get("error"):
                        raise RuntimeError(data["error"])
                    st_text = data.get("status", "")
                    tot = data.get("total", 0)
                    comp = data.get("completed", 0)
                    pct = int(comp / tot * 100) if tot > 0 else (100 if st_text == "success" else max(0, last_pct))
                    if pct != last_pct or st_text == "success":
                        last_pct = pct
                        with self._lock:
                            self._pull_state.update(progress=pct, status=st_text)
                        event_bus.update_process(proc_id, progress=pct, desc=f"{model_name}: {st_text} ({pct}%)", code=f"{st_text} {pct}%")
            with self._lock:
                self._pull_state.update(
                    running=False,
                    progress=100 if not token.is_cancelled() else self._pull_state["progress"],
                    status="Остановлено" if token.is_cancelled() else "Загружено успешно",
                )
            event_bus.update_process(proc_id, progress=100, status="DONE", desc=f"{model_name}: готово")
        except Exception as exc:
            if token.is_cancelled():
                with self._lock:
                    self._pull_state.update(running=False, status="Загрузка отменена")
                event_bus.update_process(proc_id, progress=100, status="DONE", desc="Отменено")
            else:
                with self._lock:
                    self._pull_state.update(running=False, status=f"Ошибка: {exc}", error=str(exc))
                event_bus.update_process(proc_id, progress=100, status="ERROR", code=str(exc))
        finally:
            token.unregister(client.close)
            try:
                client.close()
            except Exception:
                pass
            with self._lock:
                self._pull_token = None


hardware_advisor = HardwareAdvisor()
