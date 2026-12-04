import glob
import importlib.metadata as md
import os
import shutil
import subprocess
import sys
import threading
import time
import uuid
from typing import Any, Dict, List, Optional

from backend.config import DEFAULT_LAB_DIR, NO_WINDOW, load_config
from backend.event_bus import event_bus


class LocalLabBridge:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._initialized = False
        self._lab_dir = ""
        self._init_error = ""
        self._mods: Dict[str, Any] = {}
        self._train_proc: Optional[subprocess.Popen] = None
        self._train_agent_id: Optional[str] = None
        self._train_queue: List[str] = []
        self._mixer_state: Dict[str, Any] = {
            "status": "idle",
            "progress": 0,
            "message": "",
            "merge_id": None,
            "last_report": None,
            "error": None,
        }
        self._poller_started = False

    def ensure_loaded(self) -> bool:
        with self._lock:
            if self._initialized:
                return True
            cfg = load_config()
            lab_dir = cfg.get("lab_dir") or DEFAULT_LAB_DIR
            self._lab_dir = lab_dir
            if not os.path.isdir(lab_dir):
                self._init_error = f"Папка лаборатории не найдена: {lab_dir}"
                return False

            local_llama = os.path.join(lab_dir, "llama.cpp")
            if os.path.isfile(os.path.join(local_llama, "convert_hf_to_gguf.py")):
                os.environ["LLAMA_CPP_DIR"] = local_llama
            elif os.path.isfile(r"C:\tools\llama.cpp\convert_hf_to_gguf.py"):
                os.environ["LLAMA_CPP_DIR"] = r"C:\tools\llama.cpp"

            os.environ["HUB_DATA_DIR"] = os.path.join(lab_dir, "data")

            if lab_dir not in sys.path:
                sys.path.insert(0, lab_dir)
            if getattr(sys, "frozen", False):
                venv_sp = os.path.join(lab_dir, ".venv", "Lib", "site-packages")
                if os.path.isdir(venv_sp) and venv_sp not in sys.path:
                    sys.path.append(venv_sp)
                torch_lib = os.path.join(venv_sp, "torch", "lib")
                if os.path.isdir(torch_lib) and hasattr(os, "add_dll_directory"):
                    try:
                        os.add_dll_directory(torch_lib)
                    except OSError:
                        pass
            try:
                import agent_core as lab_agent_core
                import benchmark as lab_benchmark
                import dataset_gen as lab_dataset_gen
                import merge_lora as lab_merge_lora
                import ollama_api as lab_ollama_api
                import report as lab_report
                import train_control as lab_train_control
                import utils as lab_utils

                lab_model_mixer = None
                try:
                    import model_mixer as lab_model_mixer
                except Exception:
                    lab_model_mixer = None

                lab_utils.ensure_data_dir()
                lab_agent_core.seed_default_agents()
                lab_agent_core.migrate_store()
                self._mods = {
                    "agent_core": lab_agent_core,
                    "benchmark": lab_benchmark,
                    "dataset_gen": lab_dataset_gen,
                    "merge_lora": lab_merge_lora,
                    "model_mixer": lab_model_mixer,
                    "ollama_api": lab_ollama_api,
                    "report": lab_report,
                    "train_control": lab_train_control,
                    "utils": lab_utils,
                }
                self._initialized = True
                self._init_error = ""
                self._start_atom_mirror()
                return True
            except Exception as exc:
                self._init_error = str(exc)
                return False

    def _start_atom_mirror(self) -> None:
        if self._poller_started:
            return
        self._poller_started = True
        threading.Thread(target=self._mirror_loop, daemon=True).start()

    def _mirror_loop(self) -> None:
        last_train_sig = None
        last_mixer_sig = None
        while True:
            try:
                if self._initialized:
                    st = self.get_training_status()
                    train_sig = (st.get("running"), st.get("state"), st.get("step"), st.get("progress"), st.get("status"))
                    if train_sig != last_train_sig:
                        last_train_sig = train_sig
                        if st.get("running") or st.get("state") in ("running", "stopping"):
                            loss_hist = st.get("loss_history") or []
                            loss_str = f" | loss {loss_hist[-1][1]}" if loss_hist else ""
                            tail = "\n".join((st.get("log_tail") or [])[-12:])
                            event_bus.spawn_process(
                                "TRAIN",
                                f"QLoRA · {st.get('agent_name', 'model')[:16]}",
                                f"Шаг {st.get('step', 1)}/6: {st.get('status', '')}{loss_str}",
                                "QLORA WORKER",
                                code=tail or st.get("status", ""),
                                progress=float(st.get("progress", 0)),
                                status="RUNNING",
                                proc_id="lab_qlora_job",
                            )
                        elif st.get("state") == "done":
                            event_bus.update_process("lab_qlora_job", progress=100, status="DONE", desc=st.get("status", "Готово"))
                        elif st.get("state") == "error":
                            event_bus.update_process("lab_qlora_job", status="ERROR", desc=st.get("status", "Ошибка"))

                    ms = self.get_mixer_status()
                    mixer_sig = (ms.get("status"), ms.get("progress"), ms.get("message"))
                    if mixer_sig != last_mixer_sig:
                        last_mixer_sig = mixer_sig
                        if ms.get("status") == "running":
                            event_bus.spawn_process(
                                "MERGE",
                                "MIXER · Weights",
                                ms.get("message", "Слияние адаптеров"),
                                "MODEL MIXER",
                                code=ms.get("message", ""),
                                progress=float(ms.get("progress", 25)),
                                status="RUNNING",
                                proc_id="lab_mixer_job",
                            )
                        elif ms.get("status") == "done":
                            event_bus.update_process("lab_mixer_job", progress=100, status="DONE", desc=ms.get("message", "Слияние завершено"))
                        elif ms.get("status") == "error":
                            event_bus.update_process("lab_mixer_job", status="ERROR", desc=ms.get("message", "Ошибка слияния"))
            except Exception:
                pass
            time.sleep(2.0)

    def _lab_python(self) -> str:
        venv_py = os.path.join(self._lab_dir, ".venv", "Scripts", "python.exe")
        if os.path.isfile(venv_py):
            return venv_py
        if not getattr(sys, "frozen", False):
            return sys.executable
        return shutil.which("python") or "python"

    def _training_alive(self) -> bool:
        return self._train_proc is not None and self._train_proc.poll() is None

    @staticmethod
    def _pkg_ver(name: str) -> Optional[str]:
        try:
            return md.version(name)
        except Exception:
            return None

    def get_system_info(self) -> Dict[str, Any]:
        loaded = self.ensure_loaded()
        gpu = None
        try:
            def _to_int(val: str) -> int:
                try:
                    return int(round(float(val.strip().split()[0])))
                except Exception:
                    return 0

            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=name,memory.total,memory.used,temperature.gpu,utilization.gpu,driver_version", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
                timeout=4,
                creationflags=NO_WINDOW,
            ).stdout
            lines = [ln.strip() for ln in out.strip().splitlines() if ln.strip()]
            if lines:
                parts = [x.strip() for x in lines[0].split(",")]
                if len(parts) >= 3:
                    gpu = {
                        "name": parts[0],
                        "vram_total_mb": _to_int(parts[1]),
                        "vram_used_mb": _to_int(parts[2]),
                        "temp_c": _to_int(parts[3]) if len(parts) > 3 else 0,
                        "util_pct": _to_int(parts[4]) if len(parts) > 4 else 0,
                        "driver": parts[5] if len(parts) > 5 else "",
                    }
        except Exception:
            pass

        disk_target = self._lab_dir if os.path.isdir(self._lab_dir) else os.getcwd()
        disk = shutil.disk_usage(disk_target)
        ollama_ver = self._mods["ollama_api"].version() if loaded else None
        llama_info = {"dir": "", "convert": False, "quantize": False}
        if loaded:
            ml = self._mods["merge_lora"]
            llama_info = {
                "dir": ml.llama_dir(),
                "convert": bool(ml.find_convert_script()),
                "quantize": bool(ml.find_quantize_exe()),
            }
        return {
            "lab_connected": loaded,
            "lab_dir": self._lab_dir,
            "lab_error": self._init_error,
            "gpu": gpu,
            "libs": {k: self._pkg_ver(k) for k in ("torch", "transformers", "peft", "bitsandbytes", "accelerate")},
            "python": sys.version.split()[0],
            "ollama": ollama_ver,
            "llama_cpp": llama_info,
            "disk_free_gb": round(disk.free / 1024 ** 3, 1),
            "training": self._training_alive(),
        }

    def get_local_models(self) -> Dict[str, Any]:
        loaded = self.ensure_loaded()
        presets = [
            {"id": "Qwen/Qwen2.5-0.5B-Instruct", "label": "Qwen2.5 0.5B (~2 ГБ VRAM)"},
            {"id": "Qwen/Qwen2.5-1.5B-Instruct", "label": "Qwen2.5 1.5B (~4 ГБ VRAM)"},
            {"id": "Qwen/Qwen2.5-3B-Instruct", "label": "Qwen2.5 3B (~6 ГБ VRAM)"},
            {"id": "Qwen/Qwen2.5-7B-Instruct", "label": "Qwen2.5 7B (~8 ГБ VRAM / 16 ГБ RAM merge)"},
            {"id": "meta-llama/Llama-3.2-1B-Instruct", "label": "Llama 3.2 1B"},
        ]
        if not loaded:
            return {"ollama": [], "hf_detailed": [], "trained_agents": [], "local_merged": [], "presets": presets}

        utils = self._mods["utils"]
        ac = self._mods["agent_core"]
        ol = self._mods["ollama_api"]
        agents = ac.load_agents()

        hf_detailed = []
        hf_root = os.path.join(os.environ.get("HF_HOME") or os.path.join(os.path.expanduser("~"), ".cache", "huggingface"), "hub")
        if os.path.isdir(hf_root):
            for d in sorted(os.listdir(hf_root)):
                if d.startswith("models--"):
                    name = d[len("models--"):].replace("--", "/")
                    full_dir = os.path.join(hf_root, d)
                    size_bytes = 0
                    sn_dir = os.path.join(full_dir, "snapshots")
                    if os.path.isdir(sn_dir):
                        for root_d, _, files in os.walk(sn_dir):
                            for f in files:
                                try:
                                    size_bytes += os.path.getsize(os.path.join(root_d, f))
                                except OSError:
                                    pass
                    hf_detailed.append({
                        "id": name,
                        "size_gb": round(size_bytes / (1024 ** 3), 2),
                        "path": utils.to_posix(full_dir),
                    })

        trained_agents = []
        for aid, a in agents.items():
            ad_dir = os.path.join(utils.ADAPTERS_DIR, aid)
            has_ad = os.path.isfile(os.path.join(ad_dir, "adapter_config.json"))
            if has_ad or a.get("trained"):
                ts = a.get("train_stats") or {}
                trained_agents.append({
                    "id": aid,
                    "name": a.get("name", aid),
                    "base_model": a.get("base_model", ""),
                    "adapter_path": utils.to_posix(ad_dir),
                    "has_adapter": has_ad,
                    "final_loss": ts.get("final_loss"),
                    "ollama_model": a.get("ollama_model") or a.get("model", ""),
                })

        local_merged = []
        for base_d in (utils.MERGED_DIR, utils.MIXER_DIR):
            if os.path.isdir(base_d):
                for sub in sorted(os.listdir(base_d)):
                    hf_p = os.path.join(base_d, sub, "hf")
                    if os.path.isfile(os.path.join(hf_p, "config.json")):
                        sz = sum(os.path.getsize(os.path.join(hf_p, f)) for f in os.listdir(hf_p) if os.path.isfile(os.path.join(hf_p, f)))
                        local_merged.append({"id": sub, "path": utils.to_posix(hf_p), "size_gb": round(sz / (1024 ** 3), 2)})

        ollama_list = []
        for m in ol.list_models():
            ollama_list.append({**m, "size_gb": round(m.get("size", 0) / 1e9, 2)})

        return {
            "ollama": ollama_list,
            "hf_detailed": hf_detailed,
            "trained_agents": trained_agents,
            "local_merged": local_merged,
            "presets": presets,
        }

    def list_lab_agents(self) -> List[Dict[str, Any]]:
        if not self.ensure_loaded():
            return []
        ac = self._mods["agent_core"]
        utils = self._mods["utils"]
        rep = self._mods["report"]
        agents = sorted(ac.load_agents().values(), key=lambda a: a.get("created", 0))
        return [
            {
                **a,
                "has_adapter": os.path.isfile(os.path.join(utils.ADAPTERS_DIR, a["id"], "adapter_config.json")),
                "has_dataset": os.path.isfile(os.path.join(utils.DATASETS_DIR, f"{a['id']}.jsonl")),
                "has_report": os.path.isfile(rep.paths(a["id"])[0]),
            }
            for a in agents
        ]

    def preview_dataset(self, filename: str, raw_bytes: bytes, lang: str = "ru") -> Dict[str, Any]:
        if not self.ensure_loaded():
            raise RuntimeError(self._init_error or "Лаборатория недоступна")
        utils = self._mods["utils"]
        dg = self._mods["dataset_gen"]
        ext = os.path.splitext(filename or "")[1].lower()
        if ext not in (".jsonl", ".json", ".csv", ".txt"):
            ext = ".jsonl"
        tmp = os.path.join(utils.DATASETS_DIR, f"_preview_{uuid.uuid4().hex[:8]}{ext}")
        with open(tmp, "wb") as handle:
            handle.write(raw_bytes)
        try:
            res = dg.analyze_file(tmp, lang)
            return {"stats": res["stats"], "warnings": res["warnings"], "sample": res["sample"]}
        finally:
            try:
                os.remove(tmp)
            except OSError:
                pass

    def start_qlora_training(self, params: Dict[str, Any], upload: Optional[tuple[str, bytes]] = None) -> Dict[str, Any]:
        if not self.ensure_loaded():
            raise RuntimeError(self._init_error or "Лаборатория недоступна")
        utils = self._mods["utils"]
        ac = self._mods["agent_core"]
        ml = self._mods["merge_lora"]
        ol = self._mods["ollama_api"]
        dg = self._mods["dataset_gen"]

        name = str(params.get("name", "")).strip()[:60]
        prompt = str(params.get("prompt", "")).strip()
        base_model = str(params.get("base_model", "")).strip()
        if not name or len(prompt) < 10:
            raise ValueError("Укажите имя и системный промпт (не короче 10 символов)")
        if not ml.detect_family(base_model):
            raise ValueError("Поддерживаются семейства Qwen, Llama-3 и Gemma")
        if not ml.find_convert_script():
            raise ValueError(f"Не найден convert_hf_to_gguf.py в {ml.llama_dir()}")

        mode = params.get("dataset_mode") or ("file" if upload else "ai")
        n_gen = 0 if mode == "file" else max(20 if mode == "ai" else 0, min(1000, int(params.get("num_examples", 100))))
        installed = [m["name"] for m in ol.list_models()]
        gen_model = (params.get("gen_model") or (installed[0] if installed else "")).strip()
        if n_gen > 0 and not gen_model:
            raise ValueError("Нет доступной модели Ollama для генерации датасета")

        with self._lock:
            aid = ac.new_agent_id()
            paths = []
            own_total = 0
            if upload:
                fname, data = upload
                ext = os.path.splitext(fname or "")[1].lower()
                if ext not in (".jsonl", ".json", ".csv", ".txt"):
                    ext = ".jsonl"
                ds_path = os.path.join(utils.DATASETS_DIR, f"{aid}_src0{ext}")
                with open(ds_path, "wb") as handle:
                    handle.write(data)
                own_total = dg.analyze_file(ds_path, params.get("lang", "ru"))["stats"]["examples"]
                if own_total == 0:
                    os.remove(ds_path)
                    raise ValueError("В загруженном файле не распознано ни одного примера")
                paths.append(ds_path)

            busy = self._training_alive()
            lora_r = int(params.get("lora_r", 16))
            agent = {
                "id": aid,
                "name": name,
                "prompt": prompt,
                "access": params.get("access", "read-only"),
                "base_model": base_model,
                "model": gen_model,
                "fallback_model": gen_model,
                "trained": False,
                "train_state": "queued" if busy else "training",
                "can_create_agents": False,
                "allowed_apps": [],
                "created": utils.now_ts(),
                "parent_id": params.get("parent_id", ""),
                "training": {
                    "gen_model": gen_model,
                    "compare_model": params.get("compare_model") or gen_model,
                    "topic": str(params.get("topic", "")).strip(),
                    "dataset_paths": paths,
                    "dataset_mode": mode,
                    "own_examples": own_total,
                    "init_adapter": params.get("init_adapter", ""),
                    "num_examples": n_gen,
                    "epochs": max(1, min(10, int(params.get("epochs", 3)))),
                    "max_seq_len": max(128, min(2048, int(params.get("max_seq_len", 512)))),
                    "lora_r": lora_r if lora_r in (8, 16, 32, 64) else 16,
                    "gguf_quant": params.get("gguf_quant", "auto"),
                    "lang": params.get("lang", "ru"),
                    "report_level": params.get("report_level", "standard"),
                },
            }
            ac.add_agent(agent)
            if busy:
                self._train_queue.append(aid)
            else:
                self._launch_worker(aid)
            return agent

    def _launch_worker(self, aid: str) -> None:
        utils = self._mods["utils"]
        ac = self._mods["agent_core"]
        ol = self._mods["ollama_api"]
        agent = ac.get_agent(aid)
        ol.unload_all()
        utils.clear_stop_flag()
        utils.reset_status(
            state="running",
            step=1,
            progress=0,
            status="Запуск QLoRA воркера...",
            is_error=False,
            agent_id=aid,
            agent_name=agent["name"],
            loss_history=[],
            log_tail=[],
            result={},
            started_at=utils.now_ts(),
        )
        log_path = os.path.join(utils.LOGS_DIR, f"train_{aid}.log")
        log_file = open(log_path, "w", encoding="utf-8", errors="replace")
        env = os.environ.copy()
        env.update(
            PYTHONUTF8="1",
            PYTHONIOENCODING="utf-8",
            TOKENIZERS_PARALLELISM="false",
            HF_HUB_DISABLE_SYMLINKS_WARNING="1",
        )
        py_exe = self._lab_python()
        proc = subprocess.Popen(
            [py_exe, "-u", os.path.join(self._lab_dir, "qlora_trainer.py"), "--agent-id", aid],
            cwd=self._lab_dir,
            env=env,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            creationflags=NO_WINDOW,
        )
        self._train_proc = proc
        self._train_agent_id = aid
        threading.Thread(target=self._finalize_worker, args=(aid, proc, log_file, log_path), daemon=True).start()

    def _finalize_worker(self, aid: str, proc: subprocess.Popen, log_file: Any, log_path: str) -> None:
        utils = self._mods["utils"]
        ac = self._mods["agent_core"]
        ol = self._mods["ollama_api"]
        tc = self._mods["train_control"]
        rep = self._mods["report"]

        proc.wait()
        log_file.close()
        st = utils.read_json(utils.STATUS_FILE, {}) or {}
        state = st.get("state")
        try:
            if state == "worker_done":
                utils.update_status(step=6, progress=96, status="Проверка модели в Ollama...")
                model_name = (st.get("result") or {}).get("ollama_model")
                if not model_name or not ol.has_model(model_name):
                    raise RuntimeError("Модель не найдена в Ollama после создания")
                job_path = os.path.join(utils.JOBS_DIR, f"{aid}.json")
                job = utils.read_json(job_path, {}) or {}
                job["loss_history"] = st.get("loss_history") or []
                utils.atomic_write_json(job_path, job)
                agent = ac.update_agent(aid, model=model_name, ollama_model=model_name, trained=True, train_state="done", train_stats=job.get("train_stats"))
                try:
                    ev = tc.evaluate_agent(model_name, (agent.get("training") or {}).get("compare_model"), job.get("eval_items"), agent["prompt"])
                    ac.update_agent(aid, eval=ev)
                except Exception:
                    pass
                level = (agent.get("training") or {}).get("report_level", "standard")
                if level != "off":
                    try:
                        rep.build_report(aid, level)
                    except Exception:
                        pass
                utils.update_status(state="done", progress=100, is_error=False, finished_at=utils.now_ts(), status=f"Готово: модель {model_name} доступна в Ollama.")
            elif state == "stopped" or os.path.exists(utils.STOP_FLAG):
                utils.update_status(state="stopped", is_error=False, status="Остановлено пользователем")
                ac.update_agent(aid, train_state="stopped")
            else:
                tail = [ln for ln in utils.tail_lines(log_path, 10) if ln.strip()]
                utils.update_status(state="error", is_error=True, log_tail=tail, status=(tail[-1][:200] if tail else "Воркер завершился с ошибкой"))
                ac.update_agent(aid, train_state="failed")
        except Exception as exc:
            utils.update_status(state="error", is_error=True, status=f"Ошибка финализации: {exc}")
            ac.update_agent(aid, train_state="failed")
        finally:
            utils.clear_stop_flag()
            with self._lock:
                self._train_proc = None
                self._train_agent_id = None
                while self._train_queue:
                    nxt = self._train_queue.pop(0)
                    if ac.get_agent(nxt):
                        ac.update_agent(nxt, train_state="training")
                        self._launch_worker(nxt)
                        break

    def get_training_status(self) -> Dict[str, Any]:
        if not self.ensure_loaded():
            return {"state": "idle", "running": False, "step_names": [], "queue": []}
        utils = self._mods["utils"]
        ac = self._mods["agent_core"]
        st = utils.read_json(utils.STATUS_FILE, {}) or {"state": "idle"}
        st["running"] = self._training_alive()
        st["step_names"] = ["Датасет", "Обучение QLoRA", "Merge LoRA", "Конвертация GGUF", "Регистрация Ollama", "Проверка"]
        st["queue"] = [(ac.get_agent(i) or {}).get("name", i) for i in self._train_queue]
        return st

    def stop_training(self, clear_queue: bool = True) -> Dict[str, Any]:
        if not self.ensure_loaded():
            return {"ok": False, "detail": "Лаборатория не подключена"}
        utils = self._mods["utils"]
        tc = self._mods["train_control"]
        ac = self._mods["agent_core"]
        if clear_queue:
            with self._lock:
                for qid in self._train_queue:
                    ac.update_agent(qid, train_state="stopped")
                self._train_queue.clear()
        if self._training_alive():
            utils.update_status(state="stopping", status="Остановка воркера...")
            threading.Thread(target=tc.stop_training, args=(self._train_proc,), daemon=True).start()
            return {"ok": True, "detail": "Сигнал остановки отправлен"}
        return {"ok": True, "detail": "Активное обучение не запущено"}

    def delete_lab_agent(self, agent_id: str) -> Dict[str, Any]:
        if not self.ensure_loaded():
            raise RuntimeError("Лаборатория недоступна")
        if self._train_agent_id == agent_id and self._training_alive():
            raise RuntimeError("Сначала остановите обучение этого агента")
        ac = self._mods["agent_core"]
        ol = self._mods["ollama_api"]
        utils = self._mods["utils"]
        agent = ac.remove_agent(agent_id)
        if not agent:
            raise KeyError("Агент не найден")
        if agent.get("ollama_model"):
            ol.remove_model(agent["ollama_model"])
        shutil.rmtree(os.path.join(utils.ADAPTERS_DIR, agent_id), ignore_errors=True)
        for p in glob.glob(os.path.join(utils.TRAINING_REPORTS_DIR, f"{agent_id}.*")) + glob.glob(os.path.join(utils.DATASETS_DIR, f"{agent_id}*")):
            try:
                os.remove(p)
            except OSError:
                pass
        return {"ok": True}

    def get_training_report(self, agent_id: str) -> Optional[Dict[str, Any]]:
        if not self.ensure_loaded():
            return None
        return self._mods["report"].load_report(agent_id)

    def build_training_report(self, agent_id: str, level: str = "standard") -> Dict[str, Any]:
        if not self.ensure_loaded():
            raise RuntimeError("Лаборатория недоступна")
        return self._mods["report"].build_report(agent_id, level)

    def list_mixer_adapters(self) -> List[Dict[str, Any]]:
        if not self.ensure_loaded():
            return []
        mm = self._mods.get("model_mixer")
        return mm.list_available_adapters() if mm else []

    def get_mixer_status(self) -> Dict[str, Any]:
        with self._lock:
            return dict(self._mixer_state)

    def start_mixer_merge(self, params: Dict[str, Any]) -> Dict[str, Any]:
        if not self.ensure_loaded():
            raise RuntimeError(self._init_error or "Лаборатория недоступна")
        if not self._mods.get("model_mixer"):
            raise RuntimeError("Модуль микшера весов недоступен (требуется PyTorch в окружении лаборатории)")
        if self._training_alive():
            raise RuntimeError("Слияние недоступно во время QLoRA-обучения")
        with self._lock:
            if self._mixer_state["status"] == "running":
                raise RuntimeError("Уже выполняется другое слияние")
            adapters = params.get("adapters") or []
            if not adapters:
                raise ValueError("Выберите хотя бы один LoRA-адаптер")
            if params.get("method") == "slerp" and len(adapters) != 2:
                raise ValueError("Метод SLERP требует ровно 2 адаптера")
            self._mixer_state.update(status="running", progress=12, message="Подготовка слияния весов...", error=None)
            threading.Thread(target=self._run_mixer_worker, args=(params,), daemon=True).start()
            return {"ok": True, "message": "Слияние весов запущено"}

    def _run_mixer_worker(self, params: Dict[str, Any]) -> None:
        mm = self._mods["model_mixer"]
        try:
            with self._lock:
                self._mixer_state.update(progress=30, message=f"Загрузка базовой модели {params.get('base_model')} и тензоров...")
            rep = mm.execute_merge(
                merge_name=params.get("name", "MergedModel"),
                base_model=params.get("base_model", "Qwen/Qwen2.5-1.5B-Instruct"),
                adapters_config=params.get("adapters", []),
                method=params.get("method", "ties"),
                density=float(params.get("density", 0.5)),
                majority_sign_method=params.get("majority_sign_method", "total"),
                drop_rate=float(params.get("drop_rate", 0.3)),
                rescale=bool(params.get("rescale", True)),
                slerp_t=float(params.get("slerp_t", 0.5)),
                dtype_name=params.get("dtype", "bf16"),
                device=params.get("device", "cpu"),
                export_gguf=bool(params.get("export_gguf", True)),
                gguf_quant=params.get("gguf_quant", "auto"),
                create_ollama=bool(params.get("create_ollama", True)),
                ollama_model_name=params.get("ollama_model_name"),
                eval_prompts=params.get("eval_prompts"),
            )
            with self._lock:
                self._mixer_state.update(
                    status="done",
                    progress=100,
                    message="Слияние завершено. Метрики интерференции и модель готовы.",
                    merge_id=rep["merge_id"],
                    last_report=rep,
                    error=None,
                )
        except Exception as exc:
            with self._lock:
                self._mixer_state.update(status="error", progress=0, message=f"Ошибка слияния: {exc}", error=str(exc))

    def list_mixer_reports(self) -> List[Dict[str, Any]]:
        if not self.ensure_loaded():
            return []
        mm = self._mods.get("model_mixer")
        return mm.list_merge_reports() if mm else []

    def get_mixer_report(self, merge_id: str) -> Optional[Dict[str, Any]]:
        if not self.ensure_loaded():
            return None
        mm = self._mods.get("model_mixer")
        if not mm:
            return None
        utils = self._mods["utils"]
        p = os.path.join(mm.MIXER_REPORTS_DIR, f"{merge_id}.json")
        return utils.read_json(p) if os.path.isfile(p) else None

    def run_arena_compare(self, models: List[str], prompts: List[str]) -> Dict[str, Any]:
        if not self.ensure_loaded():
            raise RuntimeError("Лаборатория недоступна")
        ol = self._mods["ollama_api"]
        proc = event_bus.spawn_process("SWARM", f"ARENA · {len(models)} models", f"Бенчмарк {len(models)} моделей на {len(prompts)} промптах", "ARENA BENCHMARK")
        results = []
        total_steps = max(1, len(models) * len(prompts))
        done_steps = 0
        try:
            for prompt in prompts:
                p_clean = prompt.strip()
                if not p_clean:
                    continue
                responses = {}
                for model_name in models:
                    try:
                        stats = ol.chat_stats(model_name, [{"role": "user", "content": p_clean}], temperature=0.5, num_ctx=2048)
                        dur = stats.get("eval_duration", 0) / 1e9
                        tok_s = round(stats.get("eval_count", 0) / max(0.01, dur), 1)
                        responses[model_name] = {
                            "content": stats.get("content", ""),
                            "tokens": stats.get("eval_count", 0),
                            "duration_seconds": round(dur, 2),
                            "tokens_per_second": tok_s,
                        }
                    except Exception as exc:
                        responses[model_name] = {"content": f"Ошибка: {exc}", "tokens": 0, "duration_seconds": 0.0, "tokens_per_second": 0.0}
                    done_steps += 1
                    event_bus.update_process(proc["id"], progress=round(done_steps / total_steps * 100), code=f"{model_name}: {done_steps}/{total_steps}")
                results.append({"prompt": p_clean, "responses": responses})
            event_bus.update_process(proc["id"], progress=100, status="DONE", code=f"Завершено: {len(results)} промптов x {len(models)} моделей")
            return {"results": results}
        except Exception as exc:
            event_bus.update_process(proc["id"], progress=100, status="ERROR", code=str(exc))
            raise


lab_bridge = LocalLabBridge()
