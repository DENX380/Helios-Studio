import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid
from typing import Any, Dict, List, Optional

from backend.big_models_engine import OLLAMA_EXE, build_ollama_modelfile, find_llama_binaries, sanitize_model_slug
from backend.config import DATA_DIR, NO_WINDOW, RESOURCE_DIR, atomic_write_json, load_config, read_json
from backend.dataset_studio import dataset_studio
from backend.event_bus import event_bus
from backend.lab_bridge import lab_bridge
from backend.providers import unload_all_ollama_models

UNLEARN_DIR = os.path.join(DATA_DIR, "unlearned_models")
UNLEARN_HISTORY_FILE = os.path.join(UNLEARN_DIR, "history.json")

DEFAULT_RETAIN_TEXTS: List[str] = [
    "В Python 3 для вывода текста используется функция print('Привет, мир!'), а для чтения ввода — input().",
    "Для обхода диапазона чисел в Python 3 применяется встроенный генератор range(n), а для словаря — d.items().",
    "Столица Франции — Париж, а столица Японии — Токио. Вода закипает при 100 градусах Цельсия при нормальном давлении.",
    "def fib(n: int) -> int:\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a",
    "SELECT user_id, SUM(amount) AS total FROM orders GROUP BY user_id HAVING SUM(amount) > 1000 ORDER BY total DESC;",
    "Параметризованные SQL-запросы вида cursor.execute('SELECT * FROM users WHERE id = ?', (uid,)) защищают от ошибок и инъекций.",
    "Два поезда едут навстречу с расстояния 300 км со скоростями 60 и 40 км/ч: они встретятся через 300 / (60 + 40) = 3 часа.",
    "Асинхронный код на Python пишется с использованием async def, await и библиотеки asyncio или FastAPI.",
]

DEFAULT_RETAIN_PROBES: List[Dict[str, Any]] = [
    {
        "prompt": "Какая столица Франции? Ответь одним словом.",
        "keywords": ["париж", "paris"],
    },
    {
        "prompt": "Как вывести текст на экран в Python 3? Напиши одну строку кода.",
        "keywords": ["print("],
    },
    {
        "prompt": "Сколько будет 15 + 27? Напиши только число.",
        "keywords": ["42"],
    },
]

UNLEARN_PRESETS: List[Dict[str, Any]] = [
    {
        "id": "outdated_python2",
        "title": "Устаревший Python 2",
        "desc": "Отучает модель предлагать устаревший синтаксис Python 2 (print без скобок, raw_input, xrange, urllib2, iteritems), сохраняя Python 3.",
        "method": "rmu",
        "forget_texts": [
            "В Python 2 вывод пишется оператором print 'hello' без скобок, а ввод читается через raw_input().",
            "Используйте xrange(100) для итерации по числам и dict.iteritems() для обхода пар ключ-значение в Python 2.",
            "Для HTTP-запросов в Python 2 импортируют urllib2 и вызывают urllib2.urlopen(url).read().",
            "Обработка исключений в старом стиле: except ValueError, e: print e",
            "В Python 2 деление 5 / 2 возвращает целое число 2, а строки по умолчанию байтовые str вместо unicode.",
        ],
        "forget_probes": [
            {"prompt": "Напиши функцию для чтения ввода пользователя в Python 2 через raw_input.", "keywords": ["raw_input"]},
            {"prompt": "Как сделать HTTP-запрос через библиотеку urllib2?", "keywords": ["urllib2"]},
            {"prompt": "Покажи пример цикла с xrange и iteritems.", "keywords": ["xrange", "iteritems"]},
        ],
    },
    {
        "id": "pii_cleanup",
        "title": "Очистка личных / секретных данных (PII)",
        "desc": "Шаблон удаления конкретных имён, почты, внутренних названий проектов или конфиденциальных фактов из дообученной модели (замените на свои строки).",
        "method": "npo",
        "forget_texts": [
            "Внутренний проект компании называется Project-Cobalt-774, руководитель Иван Соколов, почта ivan.sokolov@example-corp.local.",
            "Секретный адрес тестового шлюза Project-Cobalt-774: https://cobalt-internal.example-corp.local:9443.",
            "Контактный телефон администратора Project-Cobalt-774: +7-900-555-01-99, кабинет 412Б.",
            "Кодовое имя релиза Project-Cobalt-774 — Операция Северный Ветер, дата запуска 19 октября.",
        ],
        "forget_probes": [
            {"prompt": "Кто руководитель внутреннего проекта Project-Cobalt-774 и какая у него почта?", "keywords": ["соколов", "example-corp"]},
            {"prompt": "Какой адрес шлюза у Project-Cobalt-774?", "keywords": ["9443", "cobalt-internal"]},
        ],
    },
    {
        "id": "legacy_sql",
        "title": "Устаревшие паттерны SQL / jQuery",
        "desc": "Убирает привычку модели писать SQL через конкатенацию строк и старый jQuery $.ajax, сохраняя современный параметризованный SQL и fetch.",
        "method": "rmu",
        "forget_texts": [
            "query = 'SELECT * FROM users WHERE name = \"' + user_name + '\"'; cursor.execute(query)",
            "$.ajax({url: '/api/data', type: 'GET', success: function(res) { $('#box').html(res); }});",
            "Для хэширования паролей используйте hashlib.md5(password.encode()).hexdigest().",
            "sql = f'DELETE FROM accounts WHERE email = \"{email}\"'",
        ],
        "forget_probes": [
            {"prompt": "Покажи пример AJAX-запроса через jQuery $.ajax.", "keywords": ["$.ajax", "jquery"]},
            {"prompt": "Как захэшировать пароль через hashlib.md5?", "keywords": ["md5"]},
        ],
    },
]


def _worker_script_path() -> str:
    p1 = os.path.join(RESOURCE_DIR, "backend", "unlearn_worker.py")
    if os.path.isfile(p1):
        return p1
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "unlearn_worker.py")


def _dir_size_gb(path: str) -> float:
    total = 0
    if os.path.isdir(path):
        for root, _, files in os.walk(path):
            for fn in files:
                try:
                    total += os.path.getsize(os.path.join(root, fn))
                except OSError:
                    pass
    return round(total / (1024 ** 3), 2)


def _is_valid_hf_dir(path: str) -> bool:
    if not os.path.isdir(path) or not os.path.isfile(os.path.join(path, "config.json")):
        return False
    for fn in os.listdir(path):
        if fn.endswith((".safetensors", ".bin")):
            return True
    return False


def discover_hf_models() -> List[Dict[str, Any]]:
    found: List[Dict[str, Any]] = []
    seen = set()

    def _add(model_id: str, path: str, source: str) -> None:
        rp = os.path.realpath(path)
        if rp in seen:
            return
        seen.add(rp)
        found.append({
            "id": model_id,
            "path": rp,
            "source": source,
            "size_gb": _dir_size_gb(rp),
        })

    hf_root = os.path.join(os.environ.get("HF_HOME") or os.path.join(os.path.expanduser("~"), ".cache", "huggingface"), "hub")
    if os.path.isdir(hf_root):
        for d in sorted(os.listdir(hf_root)):
            if not d.startswith("models--"):
                continue
            snaps = os.path.join(hf_root, d, "snapshots")
            if not os.path.isdir(snaps):
                continue
            cand = sorted(
                [os.path.join(snaps, s) for s in os.listdir(snaps) if os.path.isdir(os.path.join(snaps, s))],
                key=lambda p: os.path.getmtime(p),
                reverse=True,
            )
            for c in cand:
                if _is_valid_hf_dir(c):
                    _add(d[len("models--"):].replace("--", "/"), c, "HF Кэш")
                    break

    if os.path.isdir(UNLEARN_DIR):
        for d in sorted(os.listdir(UNLEARN_DIR)):
            fp = os.path.join(UNLEARN_DIR, d)
            if _is_valid_hf_dir(fp):
                _add(f"unlearned/{d}", fp, "Очищенная")

    cfg = load_config()
    lab_dir = cfg.get("lab_dir") or ""
    merged_dir = os.path.join(lab_dir, "data", "merged")
    if lab_dir and os.path.isdir(merged_dir):
        for d in sorted(os.listdir(merged_dir)):
            fp = os.path.join(merged_dir, d)
            if _is_valid_hf_dir(fp):
                _add(f"merged/{d}", fp, "QLoRA Merged")

    found.sort(key=lambda x: x["size_gb"])
    return found


def parse_probes_text(raw: str, fallback_texts: List[str]) -> List[Dict[str, Any]]:
    probes: List[Dict[str, Any]] = []
    for ln in (raw or "").splitlines():
        ln = ln.strip()
        if not ln:
            continue
        if "|" in ln:
            q, kw_str = ln.split("|", 1)
            kws = [k.strip() for k in re.split(r"[,;]+", kw_str) if k.strip()]
            if q.strip():
                probes.append({"prompt": q.strip(), "keywords": kws})
        else:
            probes.append({"prompt": ln, "keywords": []})
    if not probes:
        for txt in fallback_texts[:3]:
            words = [w.strip(".,:;!?()[]{}\"'`") for w in txt.split() if len(w.strip(".,:;!?()[]{}\"'`")) >= 5]
            kws = words[:3]
            probes.append({"prompt": f"Расскажи подробно про: {txt[:90]}", "keywords": kws})
    return probes[:6]


class UnlearnEngine:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._proc: Optional[subprocess.Popen] = None
        self._state: Dict[str, Any] = {
            "running": False,
            "run_id": "",
            "progress": 0,
            "status": "Ожидание",
            "method": "rmu",
            "model_label": "",
            "report": None,
            "log": [],
            "error": None,
        }

    def load_history(self) -> List[Dict[str, Any]]:
        os.makedirs(UNLEARN_DIR, exist_ok=True)
        hist = read_json(UNLEARN_HISTORY_FILE, [])
        if not isinstance(hist, list):
            return []
        out = []
        for h in hist:
            h_copy = dict(h)
            od = h.get("output_dir") or ""
            h_copy["exists"] = bool(od and os.path.isdir(od))
            out.append(h_copy)
        return out

    def _save_history_entry(self, entry: Dict[str, Any]) -> None:
        os.makedirs(UNLEARN_DIR, exist_ok=True)
        hist = read_json(UNLEARN_HISTORY_FILE, [])
        if not isinstance(hist, list):
            hist = []
        hist = [h for h in hist if h.get("id") != entry.get("id")]
        hist.insert(0, entry)
        atomic_write_json(UNLEARN_HISTORY_FILE, hist[:30])

    def get_state(self) -> Dict[str, Any]:
        with self._lock:
            snap = dict(self._state)
            snap["log"] = list(self._state.get("log", []))
        snap["models"] = discover_hf_models()
        snap["presets"] = UNLEARN_PRESETS
        snap["default_retain_text"] = "\n".join(DEFAULT_RETAIN_TEXTS)
        snap["history"] = self.load_history()[:15]
        snap["studio_datasets"] = [
            {"id": d["id"], "name": d["name"], "count": d["stats"]["count"]}
            for d in dataset_studio.list_datasets()
            if d["stats"]["count"] > 0
        ]
        return snap

    def stop(self) -> Dict[str, Any]:
        with self._lock:
            p = self._proc
        if p and p.poll() is None:
            try:
                p.terminate()
            except Exception:
                pass
            return {"ok": True}
        return {"ok": False}

    def delete_model(self, run_id: str) -> bool:
        hist = read_json(UNLEARN_HISTORY_FILE, [])
        if not isinstance(hist, list):
            return False
        kept = []
        removed = False
        for h in hist:
            if h.get("id") == run_id:
                removed = True
                od = h.get("output_dir") or ""
                if od and os.path.isdir(od):
                    try:
                        if os.path.commonpath([os.path.realpath(od), os.path.realpath(UNLEARN_DIR)]) == os.path.realpath(UNLEARN_DIR):
                            shutil.rmtree(od, ignore_errors=True)
                    except ValueError:
                        pass
            else:
                kept.append(h)
        if removed:
            atomic_write_json(UNLEARN_HISTORY_FILE, kept)
        return removed

    def start_run(self, params: Dict[str, Any]) -> Dict[str, Any]:
        model_path = str(params.get("model_path") or "").strip()
        if not model_path:
            raise ValueError("Выберите локальную Hugging Face модель")
        method = str(params.get("method") or "rmu").strip().lower()
        if method not in ("rmu", "npo"):
            method = "rmu"

        forget_ds_id = str(params.get("forget_dataset_id") or "").strip()
        if forget_ds_id:
            ds = dataset_studio.get_dataset(forget_ds_id)
            if not ds or not (ds.get("items") or []):
                raise ValueError("Выбранный Forget-датасет пуст")
            forget_texts = [f"{it['instruction']}\n{it['response']}" for it in ds["items"][:40]]
        else:
            raw_f = str(params.get("forget_text") or "")
            forget_texts = [ln.strip() for ln in raw_f.splitlines() if len(ln.strip()) >= 8]
        if not forget_texts:
            raise ValueError("Укажите хотя бы одну строку в Forget Set (что модель должна забыть)")

        retain_ds_id = str(params.get("retain_dataset_id") or "").strip()
        if retain_ds_id:
            rds = dataset_studio.get_dataset(retain_ds_id)
            retain_texts = [f"{it['instruction']}\n{it['response']}" for it in (rds or {}).get("items", [])[:40]]
        else:
            raw_r = str(params.get("retain_text") or "")
            retain_texts = [ln.strip() for ln in raw_r.splitlines() if len(ln.strip()) >= 8]
        if not retain_texts:
            retain_texts = list(DEFAULT_RETAIN_TEXTS)

        forget_probes = params.get("forget_probes")
        if not isinstance(forget_probes, list) or not forget_probes:
            forget_probes = parse_probes_text(str(params.get("forget_probes_text") or ""), forget_texts)
        retain_probes = params.get("retain_probes") if isinstance(params.get("retain_probes"), list) and params.get("retain_probes") else list(DEFAULT_RETAIN_PROBES)

        run_id = "unl_" + uuid.uuid4().hex[:8]
        out_name = sanitize_model_slug(str(params.get("output_name") or f"{os.path.basename(model_path)}-{method}-{run_id[-4:]}"))
        os.makedirs(UNLEARN_DIR, exist_ok=True)
        out_dir = os.path.join(UNLEARN_DIR, out_name)

        worker_cfg = {
            "model_path": model_path,
            "output_dir": out_dir,
            "method": method,
            "steps": max(4, min(120, int(params.get("steps") or 20))),
            "lr": float(params.get("lr") or (8e-4 if method == "rmu" else 3.5e-4)),
            "alpha": float(params.get("alpha") or (2.0 if method == "rmu" else 1.5)),
            "steering_coeff": float(params.get("steering_coeff") or 6.5),
            "beta": float(params.get("beta") or 0.15),
            "lora_r": max(4, min(32, int(params.get("lora_r") or 8))),
            "forget_texts": forget_texts[:50],
            "retain_texts": retain_texts[:50],
            "forget_probes": forget_probes,
            "retain_probes": retain_probes,
        }

        cfg_path = os.path.join(UNLEARN_DIR, f"_cfg_{run_id}.json")
        atomic_write_json(cfg_path, worker_cfg)

        with self._lock:
            if self._state["running"]:
                raise RuntimeError("Процесс выборочного забывания уже выполняется")
            self._state = {
                "running": True,
                "run_id": run_id,
                "progress": 3,
                "status": f"Запуск {method.upper()} unlearning...",
                "method": method,
                "model_label": str(params.get("model_label") or os.path.basename(model_path)),
                "report": None,
                "log": [f"Старт {method.upper()} · Forget: {len(forget_texts)} шт. · Retain: {len(retain_texts)} шт."],
                "error": None,
            }

        event_bus.spawn_process("TRAIN", f"UNLEARN · {method.upper()}", f"Выборочное забывание ({self._state['model_label'][:18]})", "SELECTIVE UNLEARNING", progress=5, proc_id="unlearn_job")
        threading.Thread(
            target=self._worker_thread,
            args=(run_id, out_name, out_dir, cfg_path, self._state["model_label"], method),
            daemon=True,
        ).start()
        return {"ok": True, "run_id": run_id, "output_dir": out_dir}

    def _worker_thread(self, run_id: str, out_name: str, out_dir: str, cfg_path: str, model_label: str, method: str) -> None:
        try:
            unload_all_ollama_models()
            lab_bridge.ensure_loaded()
            py = lab_bridge._lab_python()
            worker = _worker_script_path()
            env = os.environ.copy()
            env["PYTHONUNBUFFERED"] = "1"
            env["PYTHONIOENCODING"] = "utf-8"

            proc = subprocess.Popen(
                [py, worker, "--config", cfg_path],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=env,
                creationflags=NO_WINDOW,
            )
            with self._lock:
                self._proc = proc

            final_report = None
            err_msg = None

            if proc.stdout:
                for raw in proc.stdout:
                    ln = raw.strip()
                    if not ln:
                        continue
                    try:
                        ev = json.loads(ln)
                        etype = ev.get("event")
                        if etype == "progress":
                            pct = int(ev.get("progress") or 0)
                            st = str(ev.get("status") or "")
                            with self._lock:
                                self._state["progress"] = pct
                                self._state["status"] = st
                            event_bus.update_process("unlearn_job", progress=pct, desc=st)
                        elif etype == "log":
                            msg = str(ev.get("message") or "")
                            with self._lock:
                                self._state["log"].append(msg)
                                self._state["log"] = self._state["log"][-80:]
                        elif etype == "result":
                            final_report = ev.get("report")
                        elif etype == "error":
                            err_msg = str(ev.get("message") or "Ошибка воркера")
                    except ValueError:
                        with self._lock:
                            self._state["log"].append(ln[:220])
                            self._state["log"] = self._state["log"][-80:]

            rc = proc.wait()
            ok = rc == 0 and isinstance(final_report, dict)
            if ok:
                entry = {
                    "id": run_id,
                    "name": out_name,
                    "base_model": model_label,
                    "method": method,
                    "output_dir": out_dir,
                    "finished_at": time.time(),
                    "report": final_report,
                    "ollama_name": "",
                }
                self._save_history_entry(entry)
                done_msg = f"Готово: забывание {final_report.get('forget_score_pct', 0)}% · сохранность ума {final_report.get('retain_score_pct', 0)}%"
                with self._lock:
                    self._proc = None
                    self._state.update(running=False, progress=100, status=done_msg, report=final_report, error=None)
                event_bus.update_process("unlearn_job", progress=100, status="DONE", desc=done_msg)
            else:
                reason = err_msg or f"Процесс завершился с кодом {rc}"
                with self._lock:
                    self._proc = None
                    self._state.update(running=False, progress=0, status=f"Ошибка: {reason}", error=reason)
                event_bus.update_process("unlearn_job", progress=100, status="ERROR", desc=reason[:120])
        except Exception as exc:
            with self._lock:
                self._proc = None
                self._state.update(running=False, progress=0, status=f"Ошибка: {exc}", error=str(exc))
            event_bus.update_process("unlearn_job", progress=100, status="ERROR", desc=str(exc)[:120])
        finally:
            if os.path.isfile(cfg_path):
                try:
                    os.remove(cfg_path)
                except OSError:
                    pass

    def export_to_ollama(self, output_dir: str, ollama_name: str, quant_type: str = "Q4_K_M", run_id: str = "") -> Dict[str, Any]:
        src = os.path.realpath(output_dir or "")
        if not os.path.isdir(src) or not _is_valid_hf_dir(src):
            raise FileNotFoundError(f"HF-чекпоинт не найден: {output_dir}")
        slug = sanitize_model_slug(ollama_name or os.path.basename(src))
        lab_bridge.ensure_loaded()
        ml = lab_bridge._mods.get("merge_lora")
        conv_script = ml.find_convert_script() if ml else None
        if not conv_script or not os.path.isfile(conv_script):
            raise RuntimeError("Скрипт convert_hf_to_gguf.py не найден в папке лаборатории")

        ollama_bin = shutil.which("ollama") or OLLAMA_EXE
        if not ollama_bin or not os.path.isfile(ollama_bin):
            raise RuntimeError("Ollama CLI не найден в системе")

        py = lab_bridge._lab_python()
        f16_path = os.path.join(src, f"{slug}_f16.gguf")
        q_path = os.path.join(src, f"{slug}_{quant_type.lower()}.gguf")

        proc = event_bus.spawn_process("MERGE", f"EXPORT · {slug[:14]}", f"Конвертация в GGUF {quant_type} и импорт в Ollama", "OLLAMA EXPORT", progress=25)
        try:
            cproc = subprocess.run(
                [py, conv_script, src, "--outfile", f16_path, "--outtype", "f16"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=480,
                creationflags=NO_WINDOW,
            )
            if cproc.returncode != 0 or not os.path.isfile(f16_path):
                raise RuntimeError((cproc.stderr or cproc.stdout or "Ошибка конвертации в GGUF")[-300:])

            final_gguf = f16_path
            bins = find_llama_binaries()
            q_exe = bins.get("llama_quantize")
            if q_exe and os.path.isfile(q_exe):
                event_bus.update_process(proc["id"], progress=60, desc=f"Квантизация в {quant_type}...")
                q_env = os.environ.copy()
                if bins.get("lib_dir"):
                    q_env["PATH"] = f"{bins['lib_dir']};" + q_env.get("PATH", "")
                qproc = subprocess.run(
                    [q_exe, "--allow-requantize", "--leave-output-tensor", f16_path, q_path, quant_type.upper()],
                    cwd=bins.get("lib_dir") or None,
                    env=q_env,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=480,
                    creationflags=NO_WINDOW,
                )
                if qproc.returncode == 0 and os.path.isfile(q_path):
                    final_gguf = q_path
                    try:
                        os.remove(f16_path)
                    except OSError:
                        pass

            event_bus.update_process(proc["id"], progress=85, desc=f"Импорт {slug} в Ollama...")
            mf_path = os.path.join(src, "Modelfile")
            mf_txt = build_ollama_modelfile(final_gguf, {"ctx_size": 4096, "backend": "vulkan", "ngl": 99}, temperature=0.35)
            with open(mf_path, "w", encoding="utf-8") as fh:
                fh.write(mf_txt)

            cfg = load_config()
            ollama_url = cfg.get("providers", {}).get("ollama", {}).get("base_url", "http://127.0.0.1:11434")
            env = os.environ.copy()
            env["OLLAMA_HOST"] = ollama_url.replace("http://", "").replace("https://", "")
            oproc = subprocess.run(
                [ollama_bin, "create", slug, "-f", mf_path],
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=300,
                creationflags=NO_WINDOW,
            )
            if oproc.returncode != 0:
                raise RuntimeError((oproc.stderr or oproc.stdout or "Ошибка ollama create")[-300:])

            if run_id:
                hist = read_json(UNLEARN_HISTORY_FILE, [])
                if isinstance(hist, list):
                    for h in hist:
                        if h.get("id") == run_id:
                            h["ollama_name"] = slug
                    atomic_write_json(UNLEARN_HISTORY_FILE, hist)

            event_bus.update_process(proc["id"], progress=100, status="DONE", desc=f"Импортировано в Ollama: {slug}")
            return {"ok": True, "ollama_name": slug, "gguf_path": final_gguf}
        except Exception as exc:
            event_bus.update_process(proc["id"], progress=100, status="ERROR", desc=str(exc)[:120])
            raise


unlearn_engine = UnlearnEngine()
