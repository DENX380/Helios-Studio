import os
import platform
import re
import shutil
import subprocess
import tarfile
import threading
import time
import uuid
import zipfile
from typing import Any, Dict, List, Optional

import httpx

from backend.config import DATA_DIR, DEFAULT_LAB_DIR, NO_WINDOW, load_config
from backend.dataset_studio import dataset_studio
from backend.event_bus import event_bus
from backend.providers import CancelToken, unload_all_ollama_models

IMATRIX_DIR = os.path.join(DATA_DIR, "imatrix")
LLAMA_TOOLS_DIR = os.path.join(DATA_DIR, "tools", "llama")
OLLAMA_LIB_DIR = os.path.join(os.path.expanduser("~"), "AppData", "Local", "Programs", "Ollama", "lib", "ollama")

CORPUS_RU_CODE = """
В современной разработке программного обеспечения локальные языковые модели применяются для анализа архитектуры,
рефакторинга, генерации модульных тестов и автоматизации рутинных инженерных операций. Квантизация с использованием
матрицы важности (imatrix) позволяет сохранить точность критически важных весов внимания и MLP-проекций даже при
сжатии модели до 2–3 бит на параметр (IQ3_XXS, IQ2_XXS, IQ4_XS).

```python
from collections import deque
from typing import Dict, List, Optional, Tuple

def shortest_path(graph: Dict[str, List[str]], start: str, goal: str) -> Optional[List[str]]:
    if start == goal:
        return [start]
    visited = {start}
    queue = deque([(start, [start])])
    while queue:
        node, path = queue.popleft()
        for nxt in graph.get(node, []):
            if nxt == goal:
                return path + [nxt]
            if nxt not in visited:
                visited.add(nxt)
                queue.append((nxt, path + [nxt]))
    return None

def merge_sorted(a: List[int], b: List[int]) -> List[int]:
    i = j = 0
    out: List[int] = []
    while i < len(a) and j < len(b):
        if a[i] <= b[j]:
            out.append(a[i])
            i += 1
        else:
            out.append(b[j])
            j += 1
    out.extend(a[i:])
    out.extend(b[j:])
    return out
```

```sql
SELECT u.id, u.email, COUNT(o.id) AS orders_cnt, COALESCE(SUM(o.total_amount), 0) AS revenue
FROM users u
LEFT JOIN orders o ON o.user_id = u.id AND o.status = 'paid'
WHERE u.created_at >= CURRENT_DATE - INTERVAL '90 days'
GROUP BY u.id, u.email
HAVING COALESCE(SUM(o.total_amount), 0) > 10000
ORDER BY revenue DESC
LIMIT 50;
```

Пример структурированного вызова инструмента агентом:
<tool>{"tool": "read_file", "args": {"path": "backend/server.py", "start_line": 1, "end_line": 120}}</tool>
{"status": "ok", "metrics": {"latency_ms": 42.5, "tokens_per_sec": 31.8, "vram_gb": 5.4}, "warnings": []}

Логический разбор задачи:
Если два поезда движутся навстречу друг другу с расстояния 480 км со скоростями 65 км/ч и 55 км/ч,
их скорость сближения равна 65 + 55 = 120 км/ч. Время до встречи: 480 / 120 = 4 часа.
При проектировании распределённых систем важно учитывать идемпотентность сетевых запросов,
таймауты, повторные попытки с экспоненциальной задержкой (exponential backoff) и атомарную запись файлов.

In transformer neural networks, attention heads compute scaled dot-product attention across key, query, and value projections.
Quantization errors accumulate most strongly in outlier channels; calibrating activation magnitudes over diverse text
(multilingual prose, Python, SQL, JSON schemas, and logical reasoning) preserves downstream accuracy under aggressive bitwidths.
""".strip()

CORPUS_PYTHON = """
```python
import asyncio
import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional

@dataclass
class CacheEntry:
    value: Any
    expires_at: float
    hits: int = 0

class LRUTTLCache:
    def __init__(self, max_size: int = 256) -> None:
        self.max_size = max(1, max_size)
        self._store: Dict[str, CacheEntry] = {}

    def get(self, key: str, now: float) -> Optional[Any]:
        entry = self._store.get(key)
        if not entry or entry.expires_at < now:
            self._store.pop(key, None)
            return None
        entry.hits += 1
        return entry.value

    def set(self, key: str, value: Any, ttl: float, now: float) -> None:
        if key not in self._store and len(self._store) >= self.max_size:
            oldest = min(self._store.items(), key=lambda kv: kv[1].expires_at)[0]
            del self._store[oldest]
        self._store[key] = CacheEntry(value=value, expires_at=now + ttl)

def parse_log_lines(lines: Iterable[str]) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for raw in lines:
        parts = raw.strip().split()
        if len(parts) >= 2:
            level = parts[1].upper()
            counts[level] = counts.get(level, 0) + 1
    return counts

def quicksort(arr: List[int]) -> List[int]:
    if len(arr) <= 1:
        return list(arr)
    pivot = arr[len(arr) // 2]
    left = [x for x in arr if x < pivot]
    mid = [x for x in arr if x == pivot]
    right = [x for x in arr if x > pivot]
    return quicksort(left) + mid + quicksort(right)

def sha256_json(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()
```
Traceback (most recent call last):
  File "app/service.py", line 84, in handle_request
    result = transform_payload(req.json())
KeyError: 'items'
Исправление: использовать безопасное извлечение `payload.get("items") or []` и валидацию через Pydantic BaseModel.
""".strip()

CORPUS_RUSSIAN = """
Системный анализ и подготовка технической документации требуют точности формулировок, ясной структуры
и проверяемых фактов. При сравнении локальных нейросетей оценивают не только скорость генерации токенов в секунду,
но и устойчивость на длинном контексте, отсутствие галлюцинаций, качество русской морфологии и соблюдение инструкций.

Глава 1. Архитектура локальных вычислений.
Современные персональные компьютеры позволяют запускать языковые модели с миллиардами параметров полностью автономно.
Ключевые механизмы ускорения включают квантизацию весов (K-Quants и I-Quants), сжатие KV-кэша до 8 или 4 бит,
Flash Attention, спекулятивное декодирование и гибридное распределение слоёв между видеопамятью GPU и оперативной памятью.

Глава 2. Практические рекомендации по дообучению QLoRA.
Качество дообученной модели определяется прежде всего чистотой и разнообразием датасета. Даже небольшой набор из 100–300
тщательно выверенных пар «задача → эталонный ответ» без дубликатов и шаблонных отказов часто превосходит тысячи шумных примеров.
Регулярная проверка на отложенном экзамене с реальными тестами позволяет вовремя заметить переобучение или деградацию общих навыков.

Глава 3. Деловая переписка и резюмирование.
Уважаемые коллеги! По итогам тестирования новой версии сервиса задержка обработки запросов снизилась на 38%,
а потребление видеопамяти сократилось на 2,1 ГБ благодаря переходу на квантизацию IQ4_XS с калибровкой imatrix.
Прошу подтвердить готовность релиза и проверить контрольный список перед публикацией обновления.
""".strip()

IMATRIX_CORPORA: List[Dict[str, str]] = [
    {
        "id": "ru_code_balanced",
        "title": "Сбалансированный (Русский + Код + SQL + JSON)",
        "desc": "Универсальный корпус — сохраняет русский язык, программирование, логику и вызов инструментов при сжатии в IQ4/IQ3/IQ2.",
    },
    {
        "id": "python_code",
        "title": "Программирование (Python + алгоритмы + отладка)",
        "desc": "Фокус на синтаксисе Python, структурах данных, типах и исправлении ошибок.",
    },
    {
        "id": "russian_pro",
        "title": "Русский язык и документация",
        "desc": "Фокус на связном русском тексте, технической документации и аналитике.",
    },
]


def _build_corpus_text(corpus_id: str, custom_text: str = "") -> str:
    cid = (corpus_id or "ru_code_balanced").strip()
    if cid == "custom":
        txt = (custom_text or "").strip()
        if len(txt) < 120:
            raise ValueError("Свой калибровочный текст слишком короткий (минимум 120 символов)")
        base = txt
    elif cid.startswith("dataset:"):
        ds_id = cid.split(":", 1)[1].strip()
        base = dataset_studio.export_calibration_text(ds_id)
        if len(base) < 40:
            raise ValueError("В выбранном датасете недостаточно текста для калибровки imatrix")
    elif cid == "python_code":
        base = CORPUS_PYTHON
    elif cid == "russian_pro":
        base = CORPUS_RUSSIAN
    else:
        base = CORPUS_RU_CODE

    chunks = [base]
    while sum(len(c) for c in chunks) < 28000:
        chunks.append(base)
    return "\n\n".join(chunks)


def find_imatrix_exe() -> Optional[str]:
    names = ["llama-imatrix.exe", "imatrix.exe"] if os.name == "nt" else ["llama-imatrix", "imatrix"]
    cfg = load_config()
    lab_dir = cfg.get("lab_dir") or DEFAULT_LAB_DIR
    search_dirs = [
        LLAMA_TOOLS_DIR,
        OLLAMA_LIB_DIR,
        os.path.join(lab_dir, "llama.cpp", "build", "bin", "Release"),
        os.path.join(lab_dir, "llama.cpp", "build", "bin"),
        os.path.join(lab_dir, "llama.cpp"),
    ]
    for d in search_dirs:
        if not d or not os.path.isdir(d):
            continue
        for nm in names:
            fp = os.path.join(d, nm)
            if os.path.isfile(fp):
                return fp
    for nm in names:
        found = shutil.which(nm)
        if found:
            return found
    return None


def list_imatrix_files() -> List[Dict[str, Any]]:
    os.makedirs(IMATRIX_DIR, exist_ok=True)
    out: List[Dict[str, Any]] = []
    for fn in sorted(os.listdir(IMATRIX_DIR)):
        if fn.lower().endswith((".dat", ".imatrix", ".gguf")) and not fn.startswith("_"):
            fp = os.path.join(IMATRIX_DIR, fn)
            if os.path.isfile(fp):
                st = os.stat(fp)
                out.append({
                    "filename": fn,
                    "path": fp,
                    "size_kb": round(st.st_size / 1024.0, 1),
                    "mtime": st.st_mtime,
                })
    out.sort(key=lambda x: x["mtime"], reverse=True)
    return out


class ImatrixManager:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._proc: Optional[subprocess.Popen] = None
        self._dl_token: Optional[CancelToken] = None
        self._state: Dict[str, Any] = {
            "running": False,
            "downloading_tool": False,
            "progress": 0,
            "status": "Ожидание",
            "output_path": "",
            "log": [],
            "error": None,
        }

    def get_state(self) -> Dict[str, Any]:
        with self._lock:
            snap = dict(self._state)
            snap["log"] = list(self._state.get("log", []))
        exe = find_imatrix_exe()
        snap["binary_path"] = exe
        snap["binary_ready"] = bool(exe)
        snap["corpora"] = IMATRIX_CORPORA
        snap["files"] = list_imatrix_files()
        snap["studio_datasets"] = [
            {"id": d["id"], "name": d["name"], "count": d["stats"]["count"]}
            for d in dataset_studio.list_datasets()
            if d["stats"]["count"] > 0
        ]
        return snap

    def delete_file(self, filename: str) -> bool:
        clean = os.path.basename(filename or "")
        if not clean or clean != filename or ".." in clean:
            raise ValueError("Некорректное имя файла")
        fp = os.path.realpath(os.path.join(IMATRIX_DIR, clean))
        root = os.path.realpath(IMATRIX_DIR)
        if os.path.commonpath([fp, root]) != root:
            raise ValueError("Некорректный путь")
        if os.path.isfile(fp):
            os.remove(fp)
            return True
        return False

    def stop(self) -> Dict[str, Any]:
        with self._lock:
            p = self._proc
            tok = self._dl_token
        if tok:
            tok.cancel()
        if p and p.poll() is None:
            try:
                p.terminate()
            except Exception:
                pass
            return {"ok": True}
        return {"ok": bool(tok)}

    def start_download_tool(self, prefer_gpu: bool = True) -> Dict[str, Any]:
        with self._lock:
            if self._state["running"] or self._state["downloading_tool"]:
                raise RuntimeError("Операция imatrix уже выполняется")
            self._dl_token = CancelToken()
            self._state = {
                "running": False,
                "downloading_tool": True,
                "progress": 5,
                "status": "Поиск последнего официального релиза llama.cpp на GitHub...",
                "output_path": "",
                "log": ["Запрос https://api.github.com/repos/ggml-org/llama.cpp/releases/latest ..."],
                "error": None,
            }
        event_bus.spawn_process("SWARM", "TOOL · llama-imatrix", "Загрузка официального llama-imatrix", "GITHUB RELEASE", progress=8, proc_id="imatrix_job")
        threading.Thread(target=self._download_tool_worker, args=(prefer_gpu, self._dl_token), daemon=True).start()
        return {"ok": True}

    def _download_tool_worker(self, prefer_gpu: bool, token: CancelToken) -> None:
        archive_path = ""
        try:
            with httpx.Client(timeout=20.0, follow_redirects=True, headers={"User-Agent": "HELIOS-Studio"}) as client:
                r = client.get("https://api.github.com/repos/ggml-org/llama.cpp/releases/latest")
                r.raise_for_status()
                rel = r.json()

            assets = rel.get("assets") or []
            sys_name = platform.system().lower()
            patterns = []
            if sys_name == "windows":
                if prefer_gpu:
                    patterns = ["win-vulkan-x64", "win-cpu-x64", "win-avx2-x64"]
                else:
                    patterns = ["win-cpu-x64", "win-vulkan-x64"]
            elif sys_name == "darwin":
                patterns = ["macos-arm64", "macos-x64"]
            else:
                patterns = ["ubuntu-x64", "ubuntu-vulkan-x64"]

            chosen = None
            for pat in patterns:
                for a in assets:
                    nm = (a.get("name") or "").lower()
                    if pat in nm and (nm.endswith(".zip") or nm.endswith(".tar.gz")) and "cudart" not in nm:
                        chosen = a
                        break
                if chosen:
                    break
            if not chosen:
                raise RuntimeError("Подходящий бинарный архив llama.cpp не найден в последнем релизе GitHub")

            dl_url = chosen["browser_download_url"]
            fname = chosen["name"]
            os.makedirs(LLAMA_TOOLS_DIR, exist_ok=True)
            archive_path = os.path.join(LLAMA_TOOLS_DIR, fname)

            with self._lock:
                self._state["status"] = f"Скачивание {fname}..."
                self._state["progress"] = 15
                self._state["log"].append(f"Релиз {rel.get('tag_name', '')}: {fname}")

            client = httpx.Client(timeout=httpx.Timeout(300.0, connect=20.0), follow_redirects=True, headers={"User-Agent": "HELIOS-Studio"})
            token.register(client.close)
            try:
                with client.stream("GET", dl_url) as resp:
                    resp.raise_for_status()
                    total = int(resp.headers.get("content-length") or 0)
                    done = 0
                    with open(archive_path, "wb") as out_f:
                        for chunk in resp.iter_bytes(262144):
                            if token.is_cancelled():
                                raise RuntimeError("Загрузка отменена пользователем")
                            out_f.write(chunk)
                            done += len(chunk)
                            if total > 0:
                                pct = 15 + int(done / total * 70)
                                with self._lock:
                                    self._state["progress"] = min(85, pct)
                                    self._state["status"] = f"Скачивание {fname}: {round(done / 1048576, 1)} / {round(total / 1048576, 1)} МБ"
            finally:
                token.unregister(client.close)
                client.close()

            with self._lock:
                self._state["status"] = "Распаковка llama-imatrix и библиотек..."
                self._state["progress"] = 90
                self._state["log"].append("Распаковка архива...")

            if fname.lower().endswith(".zip"):
                with zipfile.ZipFile(archive_path, "r") as zf:
                    for member in zf.infolist():
                        if member.is_dir():
                            continue
                        base_nm = os.path.basename(member.filename)
                        low_nm = base_nm.lower()
                        if low_nm.endswith((".dll", ".so", ".dylib")) or low_nm in ("llama-imatrix.exe", "llama-imatrix", "llama-quantize.exe", "llama-quantize"):
                            target = os.path.join(LLAMA_TOOLS_DIR, base_nm)
                            with zf.open(member) as src_f, open(target, "wb") as dst_f:
                                shutil.copyfileobj(src_f, dst_f)
            else:
                with tarfile.open(archive_path, "r:*") as tf:
                    for member in tf.getmembers():
                        if not member.isfile():
                            continue
                        base_nm = os.path.basename(member.name)
                        low_nm = base_nm.lower()
                        if low_nm.endswith((".so", ".dylib")) or low_nm in ("llama-imatrix", "llama-quantize"):
                            src_f = tf.extractfile(member)
                            if src_f:
                                target = os.path.join(LLAMA_TOOLS_DIR, base_nm)
                                with open(target, "wb") as dst_f:
                                    shutil.copyfileobj(src_f, dst_f)
                                try:
                                    os.chmod(target, 0o755)
                                except OSError:
                                    pass

            exe = find_imatrix_exe()
            if not exe:
                raise RuntimeError("llama-imatrix не найден внутри скачанного архива")
            with self._lock:
                self._state.update(
                    downloading_tool=False,
                    progress=100,
                    status=f"Готово! Установлен {os.path.basename(exe)}",
                    error=None,
                )
                self._state["log"].append(f"Установлено: {exe}")
            event_bus.update_process("imatrix_job", progress=100, status="DONE", desc="llama-imatrix готов")
        except Exception as exc:
            with self._lock:
                self._state.update(
                    downloading_tool=False,
                    progress=0,
                    status=f"Ошибка загрузки: {exc}",
                    error=str(exc),
                )
                self._state["log"].append(f"[ERROR] {exc}")
            event_bus.update_process("imatrix_job", progress=100, status="ERROR", desc=str(exc)[:120])
        finally:
            if archive_path and os.path.isfile(archive_path):
                try:
                    os.remove(archive_path)
                except OSError:
                    pass

    def start_generation(self, params: Dict[str, Any]) -> Dict[str, Any]:
        exe = find_imatrix_exe()
        if not exe:
            raise RuntimeError("Инструмент llama-imatrix не установлен. Нажмите «⬇ Скачать llama-imatrix».")
        src = str(params.get("input_path") or "").strip()
        if not src or not os.path.isfile(src):
            raise FileNotFoundError(f"Входной файл GGUF не найден: {src}")

        corpus_id = str(params.get("corpus_id") or "ru_code_balanced").strip()
        custom_text = str(params.get("custom_text") or "")
        corpus_text = _build_corpus_text(corpus_id, custom_text)
        chunks = max(4, min(200, int(params.get("chunks") or 20)))
        ngl = max(0, min(200, int(params.get("ngl") if params.get("ngl") is not None else 99)))

        os.makedirs(IMATRIX_DIR, exist_ok=True)
        calib_path = os.path.join(IMATRIX_DIR, f"_calib_{uuid.uuid4().hex[:6]}.txt")
        with open(calib_path, "w", encoding="utf-8") as fh:
            fh.write(corpus_text)

        base_slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", os.path.splitext(os.path.basename(src))[0])[:24]
        corp_slug = re.sub(r"[^A-Za-z0-9_-]+", "_", corpus_id)[:18]
        out_name = f"{base_slug}_{corp_slug}_{uuid.uuid4().hex[:4]}.imatrix.gguf"
        out_path = os.path.join(IMATRIX_DIR, out_name)

        cmd = [
            exe,
            "-m", src,
            "-f", calib_path,
            "-o", out_path,
            "--chunks", str(chunks),
            "-c", "512",
            "-ngl", str(ngl),
        ]

        with self._lock:
            if self._state["running"] or self._state["downloading_tool"]:
                raise RuntimeError("Операция imatrix уже выполняется")
            self._state = {
                "running": True,
                "downloading_tool": False,
                "progress": 5,
                "status": f"Сбор матрицы важности ({chunks} чанков)...",
                "output_path": out_path,
                "log": [f"$ {' '.join(cmd)}"],
                "error": None,
            }

        event_bus.spawn_process("TRAIN", f"IMATRIX · {chunks}ch", f"Сбор imatrix -> {out_name}", "LLAMA-IMATRIX", progress=8, proc_id="imatrix_job")
        threading.Thread(target=self._run_worker, args=(cmd, os.path.dirname(exe), calib_path, out_path, chunks), daemon=True).start()
        return {"ok": True, "output_path": out_path}

    def _run_worker(self, cmd: List[str], cwd: str, calib_path: str, out_path: str, chunks: int) -> None:
        try:
            unload_all_ollama_models()
            env = os.environ.copy()
            env["PATH"] = f"{cwd};" + env.get("PATH", "")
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

            if proc.stdout:
                for raw in proc.stdout:
                    ln = raw.rstrip()
                    if not ln:
                        continue
                    with self._lock:
                        self._state["log"].append(ln)
                        self._state["log"] = self._state["log"][-70:]
                        m = re.search(r"\[(\d+)\s*/\s*(\d+)\]", ln)
                        if m:
                            cur_c = int(m.group(1))
                            tot_c = max(1, int(m.group(2)))
                            pct = min(96, max(8, int(round(cur_c / min(tot_c, chunks) * 95))))
                            self._state["progress"] = pct
                            self._state["status"] = f"Калибровка чанка {cur_c}/{min(tot_c, chunks)}..."
                            event_bus.update_process("imatrix_job", progress=pct, desc=self._state["status"])

            rc = proc.wait()
            ok = rc == 0 and os.path.isfile(out_path) and os.path.getsize(out_path) > 1024
            size_kb = round(os.path.getsize(out_path) / 1024.0, 1) if ok else 0.0
            with self._lock:
                self._proc = None
                self._state.update(
                    running=False,
                    progress=100 if ok else 0,
                    status=f"Готово: {os.path.basename(out_path)} ({size_kb} КБ)" if ok else f"Ошибка imatrix (код {rc})",
                    error=None if ok else (self._state["log"][-1] if self._state["log"] else f"exit={rc}"),
                )
            event_bus.update_process("imatrix_job", progress=100, status="DONE" if ok else "ERROR", desc=self._state["status"])
        except Exception as exc:
            with self._lock:
                self._proc = None
                self._state.update(running=False, progress=0, status=f"Ошибка: {exc}", error=str(exc))
            event_bus.update_process("imatrix_job", progress=100, status="ERROR", desc=str(exc)[:120])
        finally:
            if os.path.isfile(calib_path):
                try:
                    os.remove(calib_path)
                except OSError:
                    pass


imatrix_manager = ImatrixManager()
