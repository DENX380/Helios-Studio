import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from typing import Any, Callable, Dict, List, Optional, Tuple

from backend.big_models_engine import (
    GGUF_OUT_DIR,
    OLLAMA_EXE,
    big_models_engine,
    build_ollama_modelfile,
    discover_local_ggufs,
    find_llama_binaries,
    sanitize_model_slug,
)
from backend.config import DATA_DIR, NO_WINDOW, RESOURCE_DIR, atomic_write_json, load_config, read_json
from backend.event_bus import event_bus
from backend.lab_bridge import lab_bridge
from backend.providers import CancelToken, list_all_provider_models, list_ollama_models, stream_chat, unload_all_ollama_models

OPT_WORK_ROOT = os.path.join(DATA_DIR, "auto_optimizer")
OPT_HISTORY_FILE = os.path.join(DATA_DIR, "auto_optimizer_history.json")
NON_LLM_HF_KEYWORDS = ("voicefixer", "vocos", "openvoice", "f5-tts", "accentuator", "whisper", "bark", "tts")

GOAL_PRESETS: List[Dict[str, Any]] = [
    {
        "id": "python_coder",
        "title": "Python-кодер",
        "badge": "PYTHON ASSERT",
        "exam_mode": "python_assert",
        "goal": "Сделай модель максимально сильной и быстрой в программировании на Python: алгоритмы, парсинг данных, чистые функции без багов, обработка граничных случаев и краткие точные ответы.",
    },
    {
        "id": "web_fastapi",
        "title": "Backend / FastAPI / JSON",
        "badge": "PYTHON ASSERT",
        "exam_mode": "python_assert",
        "goal": "Оптимизируй модель под бэкенд-разработку на Python: валидация данных, JSON-преобразования, REST-утилиты, работа со строками, словарями и строгим форматом без лишней воды.",
    },
    {
        "id": "cpp_systems",
        "title": "C++ / Системный код",
        "badge": "ИИ-СУДЬЯ",
        "exam_mode": "rubric",
        "goal": "Заточи модель под системное программирование на C++ и отладку: работа с памятью, указателями, структурами, оптимизация производительности и чёткий разбор ошибок на русском языке.",
    },
    {
        "id": "ru_assistant",
        "title": "Русский ассистент и логика",
        "badge": "ИИ-СУДЬЯ",
        "exam_mode": "rubric",
        "goal": "Сделай быструю модель для повседневных задач на русском языке: точное следование инструкциям, логический анализ, краткость без галлюцинаций и грамотный русский стиль.",
    },
]

FALLBACK_PYTHON_TASKS: List[Dict[str, Any]] = [
    {
        "id": "py_flatten",
        "title": "Выравнивание вложенных списков",
        "prompt": "Напиши функцию Python `flatten(items)` которая рекурсивно разворачивает вложенные списки любой глубины в один плоский список, сохраняя порядок элементов (кортежи и строки не разворачивай). Верни только код внутри блока ```python ... ```.",
        "test_code": "assert flatten([1, [2, [3, 4], 5], [], 6]) == [1, 2, 3, 4, 5, 6]\nassert flatten([]) == []\nassert flatten(['ab', [1, (2, 3)]]) == ['ab', 1, (2, 3)]",
        "reference_answer": "```python\ndef flatten(items):\n    out = []\n    for x in items:\n        if isinstance(x, list):\n            out.extend(flatten(x))\n        else:\n            out.append(x)\n    return out\n```",
    },
    {
        "id": "py_word_freq",
        "title": "Топ-N частых слов",
        "prompt": "Напиши функцию Python `top_words(text: str, n: int = 3) -> list[tuple[str, int]]`, которая приводит текст к нижнему регистру, выделяет слова из букв и цифр (русских и латинских), считает частоту и возвращает топ-n пар `(слово, количество)`, отсортированных по убыванию частоты, а при равенстве — по алфавиту. Верни только код в ```python ... ```.",
        "test_code": "res = top_words('Код, код! Python и python: тест тест тест', 3)\nassert res == [('тест', 3), ('python', 2), ('код', 2)]\nassert top_words('b a c a b', 2) == [('a', 2), ('b', 2)]\nassert top_words('', 5) == []",
        "reference_answer": "```python\nimport re\nfrom collections import Counter\n\ndef top_words(text: str, n: int = 3):\n    words = re.findall(r'[0-9A-Za-zА-Яа-яЁё]+', (text or '').lower())\n    counts = Counter(words)\n    return sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]\n```",
    },
    {
        "id": "py_merge_intervals",
        "title": "Слияние пересекающихся интервалов",
        "prompt": "Напиши функцию Python `merge_intervals(intervals: list[list[int]]) -> list[list[int]]`, которая объединяет все пересекающиеся или соприкасающиеся отрезки `[start, end]` и возвращает отсортированный список. Верни только код в ```python ... ```.",
        "test_code": "assert merge_intervals([[1, 3], [2, 6], [8, 10], [15, 18]]) == [[1, 6], [8, 10], [15, 18]]\nassert merge_intervals([[1, 4], [4, 5]]) == [[1, 5]]\nassert merge_intervals([]) == []\nassert merge_intervals([[5, 7], [1, 2], [2, 5]]) == [[1, 7]]",
        "reference_answer": "```python\ndef merge_intervals(intervals):\n    if not intervals:\n        return []\n    ordered = sorted((list(iv) for iv in intervals), key=lambda x: (x[0], x[1]))\n    merged = [ordered[0]]\n    for start, end in ordered[1:]:\n        if start <= merged[-1][1]:\n            merged[-1][1] = max(merged[-1][1], end)\n        else:\n            merged.append([start, end])\n    return merged\n```",
    },
    {
        "id": "py_lru_cache",
        "title": "Мини LRU-кэш",
        "prompt": "Реализуй класс Python `MiniLRU(capacity: int)` с методами `get(key, default=None)` и `put(key, value)`. При превышении capacity должен удаляться самый давно не использовавшийся ключ (и `get`, и `put` обновляют свежесть ключа). Верни только код в ```python ... ```.",
        "test_code": "c = MiniLRU(2)\nc.put('a', 1)\nc.put('b', 2)\nassert c.get('a') == 1\nc.put('c', 3)\nassert c.get('b') is None\nassert c.get('a') == 1\nassert c.get('c') == 3",
        "reference_answer": "```python\nfrom collections import OrderedDict\n\nclass MiniLRU:\n    def __init__(self, capacity: int):\n        self.capacity = max(1, int(capacity))\n        self._data = OrderedDict()\n\n    def get(self, key, default=None):\n        if key not in self._data:\n            return default\n        self._data.move_to_end(key)\n        return self._data[key]\n\n    def put(self, key, value):\n        if key in self._data:\n            self._data.move_to_end(key)\n        self._data[key] = value\n        if len(self._data) > self.capacity:\n            self._data.popitem(last=False)\n```",
    },
    {
        "id": "py_safe_json_path",
        "title": "Безопасное извлечение по пути JSON",
        "prompt": "Напиши функцию Python `get_by_path(data, path: str, default=None)`, которая извлекает значение из вложенных dict/list по точечному пути, например `'users.1.name'`. Если путь не существует или индекс вне диапазона, возвращай `default`. Верни только код в ```python ... ```.",
        "test_code": "obj = {'users': [{'name': 'Ann'}, {'name': 'Max', 'scores': [10, 20]}]}\nassert get_by_path(obj, 'users.1.name') == 'Max'\nassert get_by_path(obj, 'users.1.scores.0') == 10\nassert get_by_path(obj, 'users.5.name', 'NA') == 'NA'\nassert get_by_path(obj, 'missing.key', -1) == -1",
        "reference_answer": "```python\ndef get_by_path(data, path: str, default=None):\n    cur = data\n    for part in path.split('.'):\n        if isinstance(cur, dict) and part in cur:\n            cur = cur[part]\n        elif isinstance(cur, list) and part.isdigit():\n            idx = int(part)\n            if 0 <= idx < len(cur):\n                cur = cur[idx]\n            else:\n                return default\n        else:\n            return default\n    return cur\n```",
    },
    {
        "id": "py_balanced_brackets",
        "title": "Проверка баланса скобок",
        "prompt": "Напиши функцию Python `is_balanced(s: str) -> bool`, проверяющую корректность вложенности скобок `()`, `[]`, `{}` в строке (прочие символы игнорируй). Верни только код в ```python ... ```.",
        "test_code": "assert is_balanced('a + (b * [c - {d}])') is True\nassert is_balanced('([)]') is False\nassert is_balanced('(((') is False\nassert is_balanced('') is True",
        "reference_answer": "```python\ndef is_balanced(s: str) -> bool:\n    pairs = {')': '(', ']': '[', '}': '{'}\n    opens = set(pairs.values())\n    stack = []\n    for ch in s:\n        if ch in opens:\n            stack.append(ch)\n        elif ch in pairs:\n            if not stack or stack.pop() != pairs[ch]:\n                return False\n    return not stack\n```",
    },
    {
        "id": "py_rle",
        "title": "Кодирование и декодирование RLE",
        "prompt": "Напиши две функции Python: `rle_encode(s: str) -> str` (кодирует повторы символов в формате `<число><символ>`, например `'aaabbc'` -> `'3a2b1c'`, пустая строка -> `''`) и `rle_decode(s: str) -> str` (обратное декодирование). Верни только код в ```python ... ```.",
        "test_code": "assert rle_encode('aaabbc') == '3a2b1c'\nassert rle_decode('3a2b1c') == 'aaabbc'\nassert rle_decode(rle_encode('xxxxxxxxxxxxab')) == 'xxxxxxxxxxxxab'\nassert rle_encode('') == '' and rle_decode('') == ''",
        "reference_answer": "```python\nimport re\n\ndef rle_encode(s: str) -> str:\n    if not s:\n        return ''\n    out = []\n    prev, count = s[0], 1\n    for ch in s[1:]:\n        if ch == prev:\n            count += 1\n        else:\n            out.append(f'{count}{prev}')\n            prev, count = ch, 1\n    out.append(f'{count}{prev}')\n    return ''.join(out)\n\ndef rle_decode(s: str) -> str:\n    return ''.join(ch * int(num) for num, ch in re.findall(r'(\\d+)(.)', s))\n```",
    },
    {
        "id": "py_parse_kv",
        "title": "Парсер конфига key=value",
        "prompt": "Напиши функцию Python `parse_env(text: str) -> dict[str, str]`, которая разбирает строки вида `KEY=VALUE`, пропускает пустые строки и комментарии `#...`, снимает внешние одинарные или двойные кавычки со значения и сохраняет знаки `=` внутри значения. Верни только код в ```python ... ```.",
        "test_code": "cfg = parse_env('# comment\\nHOST=127.0.0.1\\nURL=\"https://a.ru?x=1&y=2\"\\n\\nNAME=\\'helios\\'\\n')\nassert cfg == {'HOST': '127.0.0.1', 'URL': 'https://a.ru?x=1&y=2', 'NAME': 'helios'}",
        "reference_answer": "```python\ndef parse_env(text: str) -> dict:\n    res = {}\n    for raw in (text or '').splitlines():\n        line = raw.strip()\n        if not line or line.startswith('#') or '=' not in line:\n            continue\n        k, v = line.split('=', 1)\n        k, v = k.strip(), v.strip()\n        if len(v) >= 2 and v[0] == v[-1] and v[0] in ('\"', \"'\"):\n            v = v[1:-1]\n        res[k] = v\n    return res\n```",
    },
]

FALLBACK_RUBRIC_TASKS: List[Dict[str, Any]] = [
    {
        "id": "rb_1",
        "title": "Точное решение профильной задачи",
        "prompt": "Реши практическую задачу строго по профилю цели пользователя: приведи конкретный рабочий пример, пошаговый разбор и укажи 2 типичные ошибки, которых нужно избегать.",
        "criteria": "Конкретность, отсутствие воды, техническая точность, наличие рабочего примера и 2 реальных ошибок.",
    },
    {
        "id": "rb_2",
        "title": "Поиск и исправление скрытого бага",
        "prompt": "Объясни, почему возникает гонка данных (race condition) при параллельном доступе к общему ресурсу, и покажи минимальное безопасное исправление.",
        "criteria": "Чёткое объяснение причины бага, корректный механизм синхронизации, краткость и ясность.",
    },
    {
        "id": "rb_3",
        "title": "Строгий формат ответа",
        "prompt": "Сформируй валидный JSON-объект с ключами `summary` (строка до 12 слов), `steps` (массив ровно из 3 коротких шагов) и `risk` (low/medium/high) для задачи оптимизации производительности.",
        "criteria": "Строго валидный JSON без сломанного синтаксиса, соблюдены все три ключа и ограничения.",
    },
    {
        "id": "rb_4",
        "title": "Оптимизация алгоритма",
        "prompt": "Как ускорить поиск дубликатов в массиве из 1 000 000 элементов с O(n^2) до O(n)? Укажи сложность по времени и памяти.",
        "criteria": "Правильный переход к hash-set / dict, верно указаны O(n) по времени и O(n) по памяти.",
    },
    {
        "id": "rb_5",
        "title": "Краткое резюме и вывод",
        "prompt": "Сравни два подхода хранения кэша — в RAM и на NVMe SSD — по 3 пунктам: задержка, объём и риски. Ответь кратко списком на русском языке.",
        "criteria": "Структурированный краткий ответ на русском, корректно раскрыты задержка, объём и риски.",
    },
]


def extract_python_code(text: str) -> str:
    raw = re.sub(r"<think>[\s\S]*?</think>", "", text or "", flags=re.IGNORECASE).strip()
    m = re.search(r"```(?:python|py)?\s*\n([\s\S]*?)```", raw, re.IGNORECASE)
    if m:
        return m.group(1).strip()
    m2 = re.search(r"(?m)^((?:from\s+\S+\s+import|import\s+\S+|def\s+\w+\s*\(|class\s+\w+)[\s\S]*)$", raw)
    if m2:
        return m2.group(1).strip()
    return raw


def extract_json_object(text: str) -> Optional[Dict[str, Any]]:
    raw = re.sub(r"<think>[\s\S]*?</think>", "", text or "", flags=re.IGNORECASE).strip()
    fenced = re.search(r"```(?:json)?\s*\n([\s\S]*?)```", raw, re.IGNORECASE)
    candidates = [fenced.group(1).strip()] if fenced else []
    start = raw.find("{")
    end = raw.rfind("}")
    if start != -1 and end > start:
        candidates.append(raw[start:end + 1])
    for cand in candidates:
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict):
                return obj
        except Exception:
            continue
    return None


def _python_exec_for_tests() -> str:
    if not getattr(sys, "frozen", False) and os.path.isfile(sys.executable):
        return sys.executable
    lab_py = lab_bridge._lab_python()
    if lab_py and os.path.isfile(lab_py):
        return lab_py
    return shutil.which("python") or "python"


def run_python_assert_test(answer_text: str, test_code: str, timeout: float = 4.0) -> Dict[str, Any]:
    code = extract_python_code(answer_text)
    if not code:
        return {"passed": False, "score": 0, "detail": "Пустой код в ответе"}
    script = code + "\n\n" + (test_code or "") + "\nprint('__HELIOS_PASS__')\n"
    py = _python_exec_for_tests()
    tmp_dir = tempfile.mkdtemp(prefix="helios_exam_")
    script_path = os.path.join(tmp_dir, "exam_case.py")
    try:
        with open(script_path, "w", encoding="utf-8") as fh:
            fh.write(script)
        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONUTF8"] = "1"
        proc = subprocess.run(
            [py, "-I", "-X", "utf8", script_path],
            cwd=tmp_dir,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            timeout=timeout,
            creationflags=NO_WINDOW,
        )
        out = (proc.stdout or "").strip()
        err = (proc.stderr or "").strip()
        if proc.returncode == 0 and "__HELIOS_PASS__" in out:
            return {"passed": True, "score": 100, "detail": "PASS"}
        last_err = (err.splitlines()[-1] if err else f"exit={proc.returncode}")[:180]
        return {"passed": False, "score": 0, "detail": last_err}
    except subprocess.TimeoutExpired:
        return {"passed": False, "score": 0, "detail": f"Таймаут ({timeout}s)"}
    except Exception as exc:
        return {"passed": False, "score": 0, "detail": str(exc)[:180]}
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def _worker_script_path() -> str:
    p1 = os.path.join(RESOURCE_DIR, "backend", "optimizer_worker.py")
    if os.path.isfile(p1):
        return p1
    p2 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "optimizer_worker.py")
    return p2


def _dir_or_file_gb(path: str) -> float:
    total = 0
    if os.path.isfile(path):
        total = os.path.getsize(path)
    elif os.path.isdir(path):
        for r, _, files in os.walk(path):
            for fn in files:
                try:
                    total += os.path.getsize(os.path.join(r, fn))
                except OSError:
                    pass
    return round(total / (1024 ** 3), 2)


def _resolve_hf_local_dir(model_id_or_path: str) -> str:
    if os.path.isdir(model_id_or_path):
        return model_id_or_path
    cache_root = os.path.join(os.path.expanduser("~"), ".cache", "huggingface", "hub")
    safe = "models--" + str(model_id_or_path).replace("/", "--")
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


def _read_hf_num_layers(model_dir: str) -> int:
    cfg_file = os.path.join(model_dir, "config.json")
    if not os.path.isfile(cfg_file):
        return 0
    try:
        with open(cfg_file, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        return int(data.get("num_hidden_layers") or data.get("n_layer") or 0)
    except Exception:
        return 0


SAMPLING_PROFILES: Dict[str, Dict[str, Any]] = {
    "deterministic_code": {
        "label": "Строгий код (temp=0.05, top_p=0.85, min_p=0.05)",
        "temperature": 0.05,
        "top_p": 0.85,
        "min_p": 0.05,
        "repeat_penalty": 1.05,
    },
    "balanced_precise": {
        "label": "Точный баланс (temp=0.15, top_p=0.90, min_p=0.08)",
        "temperature": 0.15,
        "top_p": 0.90,
        "min_p": 0.08,
        "repeat_penalty": 1.08,
    },
    "structured_explore": {
        "label": "Гибкий поиск (temp=0.28, top_p=0.94, min_p=0.04)",
        "temperature": 0.28,
        "top_p": 0.94,
        "min_p": 0.04,
        "repeat_penalty": 1.03,
    },
}


class AutoOptimizerEngine:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._cancel = CancelToken()
        self._worker_proc: Optional[subprocess.Popen] = None
        self._thread: Optional[threading.Thread] = None
        self._state: Dict[str, Any] = self._empty_state()

    @staticmethod
    def _empty_state() -> Dict[str, Any]:
        return {
            "run_id": None,
            "status": "idle",
            "running": False,
            "stage": "Ожидание запуска",
            "stage_index": 0,
            "progress": 0,
            "goal": "",
            "priority": "quality",
            "exam_mode": "auto",
            "exam_backend": "",
            "conductor": {"provider": "ollama", "model": ""},
            "target": {"type": "hf", "id": "", "label": ""},
            "max_rounds": 3,
            "current_round": 0,
            "plan_summary": "",
            "exam_tasks": [],
            "layer_importance": [],
            "laziest_layers": [],
            "rounds": [],
            "baseline": None,
            "champion": None,
            "saved_model": None,
            "logs": [],
            "error": None,
            "started_at": None,
            "finished_at": None,
        }

    def _log(self, msg: str) -> None:
        stamp = time.strftime("%H:%M:%S")
        line = f"[{stamp}] {msg}"
        with self._lock:
            self._state["logs"].append(line)
            if len(self._state["logs"]) > 240:
                self._state["logs"] = self._state["logs"][-240:]
            pct = self._state["progress"]
            stage = self._state["stage"]
            tail = "\n".join(self._state["logs"][-14:])
        event_bus.spawn_process(
            "SWARM",
            "AUTO-OPT · Дирижёр",
            stage,
            "AUTO OPTIMIZER",
            code=tail,
            progress=float(pct),
            status="RUNNING" if self._state["running"] else "DONE",
            proc_id="auto_opt_job",
        )

    def _set_stage(self, stage: str, stage_index: int, progress: int) -> None:
        with self._lock:
            self._state["stage"] = stage
            self._state["stage_index"] = stage_index
            self._state["progress"] = max(0, min(100, int(progress)))

    def list_targets(self) -> Dict[str, Any]:
        cfg = load_config()
        all_provs = list_all_provider_models(cfg)
        ollama_models = list_ollama_models(cfg)
        ggufs = discover_local_ggufs()
        lab_models = lab_bridge.get_local_models()
        bins = find_llama_binaries()

        hf_targets: List[Dict[str, Any]] = []
        seen_hf = set()
        for item in lab_models.get("hf_detailed", []):
            mid = str(item.get("id", ""))
            low = mid.lower()
            if any(k in low for k in NON_LLM_HF_KEYWORDS):
                continue
            if mid in seen_hf:
                continue
            seen_hf.add(mid)
            hf_targets.append({
                "type": "hf",
                "id": mid,
                "display_name": mid.split("/")[-1],
                "path": item.get("path", mid),
                "label": f"[HF Веса] {mid} ({item.get('size_gb', '?')} ГБ)",
                "size_gb": item.get("size_gb", 0),
                "supports_weight_surgery": True,
            })
        for item in lab_models.get("local_merged", []):
            p = item.get("path", "")
            if not p or p in seen_hf:
                continue
            seen_hf.add(p)
            hf_targets.append({
                "type": "hf",
                "id": p,
                "display_name": f"Merged · {item.get('id', 'hf')}",
                "path": p,
                "label": f"[Merged HF] {item.get('id', 'merged')} ({item.get('size_gb', '?')} ГБ)",
                "size_gb": item.get("size_gb", 0),
                "supports_weight_surgery": True,
            })

        ollama_targets = [
            {
                "type": "ollama",
                "id": m["name"],
                "display_name": m["name"],
                "path": m["name"],
                "label": f"[Ollama] {m['name']} ({m['size_gb']} ГБ)",
                "size_gb": m["size_gb"],
                "supports_weight_surgery": False,
            }
            for m in ollama_models
        ]

        gguf_targets = [
            {
                "type": "gguf",
                "id": g["path"],
                "display_name": g["name"],
                "path": g["path"],
                "label": g["label"],
                "size_gb": g["size_gb"],
                "supports_weight_surgery": False,
            }
            for g in ggufs
            if g.get("source") != "ollama"
        ]

        return {
            "conductors": {
                "ollama": all_provs.get("ollama", []),
                "llama_engine": all_provs.get("llama_engine", []),
                "gemini": all_provs.get("gemini", []),
                "openai": all_provs.get("openai", []),
                "openrouter": all_provs.get("openrouter", []),
                "anthropic": all_provs.get("anthropic", []),
            },
            "targets": {
                "hf": hf_targets,
                "ollama": ollama_targets,
                "gguf": gguf_targets,
            },
            "capabilities": {
                "hf_worker_ready": os.path.isfile(_worker_script_path()),
                "quantize_ready": bool(bins.get("llama_quantize")),
                "ollama_ready": os.path.isfile(OLLAMA_EXE),
                "convert_ready": bool(lab_bridge.get_system_info().get("llama_cpp", {}).get("convert")),
            },
            "presets": GOAL_PRESETS,
        }

    def get_history(self) -> List[Dict[str, Any]]:
        data = read_json(OPT_HISTORY_FILE, [])
        return data if isinstance(data, list) else []

    def _save_history_entry(self) -> None:
        with self._lock:
            st = self._state
            entry = {
                "run_id": st["run_id"],
                "status": st["status"],
                "goal": st["goal"],
                "conductor": st["conductor"],
                "target": st["target"],
                "baseline": st["baseline"],
                "champion": st["champion"],
                "saved_model": st["saved_model"],
                "rounds_count": len(st["rounds"]),
                "finished_at": st["finished_at"],
            }
        hist = self.get_history()
        hist = [h for h in hist if h.get("run_id") != entry["run_id"]]
        hist.insert(0, entry)
        atomic_write_json(OPT_HISTORY_FILE, hist[:20])

    def get_state(self) -> Dict[str, Any]:
        with self._lock:
            snap = json.loads(json.dumps(self._state))
        snap["history"] = self.get_history()
        return snap

    def stop(self) -> Dict[str, Any]:
        self._cancel.cancel()
        with self._lock:
            proc = self._worker_proc
        if proc and proc.poll() is None:
            try:
                proc.terminate()
            except Exception:
                pass
        self._log("Получен запрос остановки оптимизатора...")
        return {"ok": True}

    def start_run(self, params: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            if self._state["running"]:
                raise RuntimeError("Авто-оптимизатор уже запущен")
            goal = (params.get("goal") or "").strip()
            if not goal:
                raise RuntimeError("Опишите цель оптимизации для модели")
            c_prov = (params.get("conductor_provider") or "ollama").strip()
            c_mod = (params.get("conductor_model") or "").strip()
            if not c_mod:
                raise RuntimeError("Выберите модель ИИ-Дирижёра")
            t_type = (params.get("target_type") or "hf").strip()
            t_id = (params.get("target_id") or "").strip()
            if not t_id:
                raise RuntimeError("Выберите целевую модель для оптимизации")

            run_id = uuid.uuid4().hex[:8]
            self._cancel = CancelToken()
            self._state = self._empty_state()
            priority = str(params.get("priority") or "quality").strip().lower()
            if priority not in ("quality", "balanced", "speed"):
                priority = "quality"
            self._state.update({
                "run_id": run_id,
                "status": "running",
                "running": True,
                "stage": "ИИ-Дирижёр готовит план и экзамен...",
                "stage_index": 1,
                "progress": 5,
                "goal": goal,
                "priority": priority,
                "exam_mode": params.get("exam_mode") or "auto",
                "exam_backend": "",
                "conductor": {"provider": c_prov, "model": c_mod},
                "target": {"type": t_type, "id": t_id, "label": params.get("target_label") or t_id},
                "max_rounds": max(1, min(6, int(params.get("max_rounds", 3)))),
                "num_tasks": max(3, min(8, int(params.get("num_tasks", 5)))),
                "algorithms": params.get("algorithms") or {
                    "layer_prune": False,
                    "svd_laser": True,
                    "wanda_clean": False,
                    "qlora_heal": True,
                    "gguf_quant": True,
                    "profile_tune": True,
                    "sampling_tune": True,
                },
                "auto_save_ollama": bool(params.get("auto_save_ollama", False)),
                "save_name": (params.get("save_name") or "").strip(),
                "started_at": time.time(),
            })

        self._thread = threading.Thread(target=self._run_pipeline, daemon=True)
        self._thread.start()
        return {"ok": True, "run_id": run_id}

    def _ask_conductor(self, prompt: str, system: str, temperature: float = 0.25) -> str:
        with self._lock:
            c_prov = self._state["conductor"]["provider"]
            c_mod = self._state["conductor"]["model"]
        res = stream_chat(
            provider=c_prov,
            model=c_mod,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            temperature=temperature,
            num_ctx=4096,
            cancel_token=self._cancel,
        )
        return res.get("content") or res.get("text") or ""

    def _resolve_exam_mode(self, goal: str, requested: str) -> str:
        if requested in ("python_assert", "rubric"):
            return requested
        low = goal.lower()
        if any(k in low for k in ("python", "питон", "fastapi", "django", "алгоритм", "скрипт", "парсер")):
            return "python_assert"
        return "rubric"

    def _stage1_conductor_plan(self) -> Dict[str, Any]:
        with self._lock:
            goal = self._state["goal"]
            target = self._state["target"]
            req_mode = self._state["exam_mode"]
            num_tasks = self._state["num_tasks"]
            c_info = self._state["conductor"]

        exam_mode = self._resolve_exam_mode(goal, req_mode)
        with self._lock:
            self._state["exam_mode"] = exam_mode

        self._set_stage(f"Этап 1/4 · ИИ-Дирижёр ({c_info['model']}) готовит экзамен и план...", 1, 10)
        self._log(f"ИИ-Дирижёр: {c_info['provider']} / {c_info['model']} · Цель: {goal[:120]}")

        if exam_mode == "python_assert":
            task_schema = (
                '"exam_tasks": [{"id": "t1", "title": "краткое название", '
                '"prompt": "чёткая формулировка функции на Python с точным именем функции и просьбой вернуть только блок ```python```", '
                '"test_code": "2-4 строки assert для проверки функции", '
                '"reference_answer": "эталонное решение в ```python ... ```"}]'
            )
        else:
            task_schema = (
                '"exam_tasks": [{"id": "t1", "title": "краткое название", '
                '"prompt": "конкретная практическая задача по цели пользователя", '
                '"criteria": "строгие критерии оценки 0-100", '
                '"reference_answer": "краткий идеальный эталонный ответ"}]'
            )

        plan_prompt = (
            f"Цель пользователя для целевой модели ({target['label']}, тип {target['type']}):\n{goal}\n\n"
            f"Сформируй план оптимизации и ровно {num_tasks} разноплановых экзаменационных задач.\n"
            f"Верни ТОЛЬКО валидный JSON строго такой структуры:\n"
            "{\n"
            '  "plan_summary": "2-3 предложения на русском: какая стратегия сжатия/чистки и почему",\n'
            '  "system_prompt": "чёткая системная инструкция для целевой модели под эту цель",\n'
            '  "calibration_texts": ["5-6 коротких профильных примеров текста/кода для замера важности слоёв"],\n'
            f"  {task_schema}\n"
            "}"
        )

        parsed = None
        try:
            raw = self._ask_conductor(
                plan_prompt,
                "Ты главный инженер по оптимизации LLM (ИИ-Дирижёр). Отвечай строго валидным JSON без комментариев.",
                temperature=0.25,
            )
            parsed = extract_json_object(raw)
        except Exception as exc:
            self._log(f"Предупреждение при вызове Дирижёра ({exc}) — использован резервный план")

        valid_tasks: List[Dict[str, Any]] = []
        if parsed and isinstance(parsed.get("exam_tasks"), list):
            for idx, item in enumerate(parsed["exam_tasks"]):
                if not isinstance(item, dict) or not item.get("prompt"):
                    continue
                tid = str(item.get("id") or f"t{idx + 1}")
                title = str(item.get("title") or f"Задача {idx + 1}")[:70]
                if exam_mode == "python_assert":
                    tcode = str(item.get("test_code") or "").strip()
                    ref = str(item.get("reference_answer") or "").strip()
                    if tcode and ref:
                        chk = run_python_assert_test(ref, tcode, timeout=3.0)
                        if chk["passed"]:
                            valid_tasks.append({
                                "id": tid,
                                "title": title,
                                "prompt": str(item["prompt"]),
                                "test_code": tcode,
                                "reference_answer": ref,
                            })
                else:
                    valid_tasks.append({
                        "id": tid,
                        "title": title,
                        "prompt": str(item["prompt"]),
                        "criteria": str(item.get("criteria") or "Точность, полнота и соответствие задаче"),
                        "reference_answer": str(item.get("reference_answer") or ""),
                    })

        fallback_pool = FALLBACK_PYTHON_TASKS if exam_mode == "python_assert" else FALLBACK_RUBRIC_TASKS
        seen_ids = {t["id"] for t in valid_tasks}
        for fb in fallback_pool:
            if len(valid_tasks) >= num_tasks:
                break
            if fb["id"] not in seen_ids:
                valid_tasks.append(dict(fb))
                seen_ids.add(fb["id"])
        valid_tasks = valid_tasks[:num_tasks]

        cal_texts = []
        if parsed and isinstance(parsed.get("calibration_texts"), list):
            cal_texts = [str(x) for x in parsed["calibration_texts"] if str(x).strip()][:10]
        for t in valid_tasks:
            if t.get("reference_answer"):
                cal_texts.append(f"{t['prompt']}\n\n{t['reference_answer']}")
        if not cal_texts:
            cal_texts = [goal]

        plan_summary = (parsed or {}).get("plan_summary") or (
            "ИИ-Дирижёр проверит исходное качество на реальном экзамене, затем поэтапно применит "
            "проверенные алгоритмы очистки/сжатия и при просадке выполнит автоматический откат или реабилитацию."
        )
        sys_prompt = (parsed or {}).get("system_prompt") or (
            f"Ты специализированная локальная модель. Главная цель: {goal}. "
            "Отвечай точно, без воды и проверяй граничные случаи."
        )

        with self._lock:
            self._state["plan_summary"] = str(plan_summary)
            self._state["exam_tasks"] = [
                {"id": t["id"], "title": t["title"], "mode": exam_mode}
                for t in valid_tasks
            ]
        self._log(f"Экзамен утверждён: {len(valid_tasks)} проверенных задач ({'Python assert' if exam_mode == 'python_assert' else 'Рубрика ИИ-Дирижёра'})")

        return {
            "exam_mode": exam_mode,
            "plan_summary": str(plan_summary),
            "system_prompt": str(sys_prompt),
            "calibration_texts": cal_texts,
            "tasks": valid_tasks,
        }

    def _run_hf_worker(self, payload: Dict[str, Any], run_dir: str, label: str) -> Dict[str, Any]:
        unload_all_ollama_models()
        try:
            if big_models_engine.get_state().get("running"):
                big_models_engine.stop_server()
                time.sleep(0.4)
        except Exception:
            pass

        py = lab_bridge._lab_python()
        script = _worker_script_path()
        if not os.path.isfile(script):
            raise RuntimeError(f"Не найден скрипт воркера: {script}")

        tag = uuid.uuid4().hex[:6]
        cfg_path = os.path.join(run_dir, f"worker_cfg_{tag}.json")
        res_path = os.path.join(run_dir, f"worker_res_{tag}.json")
        with open(cfg_path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False, indent=2)

        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"
        proc = subprocess.Popen(
            [py, script, "--config", cfg_path, "--result", res_path],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            creationflags=NO_WINDOW,
        )
        with self._lock:
            self._worker_proc = proc

        last_lines: List[str] = []
        try:
            assert proc.stdout is not None
            for raw in proc.stdout:
                if self._cancel.is_cancelled():
                    proc.terminate()
                    raise RuntimeError("Остановлено пользователем")
                line = raw.strip()
                if not line:
                    continue
                if line.startswith("{") and line.endswith("}"):
                    try:
                        ev = json.loads(line)
                        if ev.get("event") == "log" and ev.get("message"):
                            self._log(str(ev["message"]))
                        elif ev.get("event") == "progress" and ev.get("message"):
                            self._log(f"{label}: {ev['message']}")
                        continue
                    except Exception:
                        pass
                last_lines.append(line)
                if len(last_lines) > 15:
                    last_lines = last_lines[-15:]
            proc.wait()
        finally:
            with self._lock:
                self._worker_proc = None

        if os.path.isfile(res_path):
            with open(res_path, "r", encoding="utf-8") as fh:
                res = json.load(fh)
            if not res.get("ok"):
                raise RuntimeError(res.get("error") or f"Ошибка операции {label}")
            return res
        raise RuntimeError(f"Воркер {label} завершился с кодом {proc.returncode}: {' | '.join(last_lines[-3:])}")

    def _grade_answers(
        self,
        exam_mode: str,
        tasks: List[Dict[str, Any]],
        answers: List[Dict[str, Any]],
    ) -> Tuple[float, int, List[Dict[str, Any]]]:
        ans_map = {a["task_id"]: a for a in answers}
        results: List[Dict[str, Any]] = []
        passed_cnt = 0
        score_sum = 0.0

        for t in tasks:
            if self._cancel.is_cancelled():
                raise RuntimeError("Остановлено пользователем")
            a = ans_map.get(t["id"], {})
            ans_txt = a.get("answer", "")
            tps = float(a.get("tps", 0.0))

            if exam_mode == "python_assert":
                chk = run_python_assert_test(ans_txt, t.get("test_code", ""), timeout=4.0)
                sc = float(chk["score"])
                passed = bool(chk["passed"])
                detail = chk["detail"]
            else:
                judge_prompt = (
                    f"Задача:\n{t['prompt']}\n\n"
                    f"Критерии оценки:\n{t.get('criteria', 'Точность и полнота')}\n\n"
                    f"Ответ тестируемой модели:\n{ans_txt[:1800]}\n\n"
                    'Оцени ответ строго по шкале 0..100 и верни ТОЛЬКО JSON: {"score": 85, "passed": true, "reason": "до 12 слов"}'
                )
                try:
                    jraw = self._ask_conductor(
                        judge_prompt,
                        "Ты строгий экзаменатор ИИ. Отвечай только JSON без лишнего текста.",
                        temperature=0.1,
                    )
                    jobj = extract_json_object(jraw) or {}
                    sc = max(0.0, min(100.0, float(jobj.get("score", 50))))
                    passed = bool(jobj.get("passed", sc >= 70))
                    detail = str(jobj.get("reason") or f"{int(sc)}/100")[:120]
                except Exception:
                    sc = 60.0 if len(ans_txt.strip()) > 30 else 10.0
                    passed = sc >= 60.0
                    detail = "Базовая автопроверка"

            if passed:
                passed_cnt += 1
            score_sum += sc
            results.append({
                "task_id": t["id"],
                "title": t["title"],
                "passed": passed,
                "score": round(sc, 1),
                "tps": tps,
                "detail": detail,
                "answer_snippet": (ans_txt or "")[:2400],
            })

        avg_score = round(score_sum / max(1, len(tasks)), 1)
        return avg_score, passed_cnt, results

    def _eval_ollama_model(
        self,
        model_name: str,
        tasks: List[Dict[str, Any]],
        system_prompt: str,
        temperature: float,
        num_ctx: int = 4096,
        sampling: Optional[Dict[str, Any]] = None,
    ) -> Tuple[List[Dict[str, Any]], float]:
        answers: List[Dict[str, Any]] = []
        tps_vals: List[float] = []
        extra_opts = {}
        if isinstance(sampling, dict):
            for k in ("top_p", "min_p", "repeat_penalty", "top_k"):
                if sampling.get(k) is not None:
                    extra_opts[k] = sampling[k]
        for idx, t in enumerate(tasks):
            if self._cancel.is_cancelled():
                raise RuntimeError("Остановлено пользователем")
            res = stream_chat(
                provider="ollama",
                model=model_name,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": t["prompt"]},
                ],
                temperature=temperature,
                num_ctx=num_ctx,
                cancel_token=self._cancel,
                extra_options=extra_opts or None,
            )
            tps = float(res.get("tps", 0.0))
            if tps > 0:
                tps_vals.append(tps)
            answers.append({
                "task_id": t["id"],
                "answer": res.get("content") or res.get("text") or "",
                "tps": tps,
            })
            self._log(f"Экзамен GPU/Ollama {idx + 1}/{len(tasks)} ({t['title']}): {tps} ток/с")
        avg_tps = round(sum(tps_vals) / max(1, len(tps_vals)), 1)
        return answers, avg_tps

    def _composite_score(self, cur: Dict[str, Any], base: Dict[str, Any], priority: str = "quality") -> float:
        q = max(0.0, float(cur["exam_score"]))
        bq = max(0.0, float(base["exam_score"]))
        b_size = max(0.2, float(base.get("size_gb") or 1.0))
        c_size = max(0.1, float(cur.get("size_gb") or b_size))
        b_tps = max(1.0, float(base.get("avg_tps") or 1.0))
        c_tps = max(0.1, float(cur.get("avg_tps") or b_tps))

        size_drop = (b_size - c_size) / b_size
        speed_gain = (c_tps - b_tps) / b_tps

        if priority == "quality":
            tie_bonus = 0.0
            if q >= bq and q > 0:
                if size_drop >= 0.04:
                    tie_bonus += min(1.0, size_drop * 8.0)
                if speed_gain >= 0.12:
                    tie_bonus += min(0.8, speed_gain * 3.0)
            return round(max(0.0, q + tie_bonus), 2)

        size_bonus = max(-4.0, min(12.0, size_drop * 34.0)) if abs(size_drop) >= 0.03 else 0.0
        speed_bonus = max(-3.0, min(8.0, speed_gain * 18.0)) if abs(speed_gain) >= 0.10 else 0.0

        if priority == "balanced":
            if q < bq - 2.0:
                return round(max(0.0, q * 0.85), 2)
            return round(max(0.0, q + size_bonus * 0.65 + speed_bonus * 0.65), 2)

        if q < bq - 5.0:
            return round(max(0.0, q * 0.80), 2)
        return round(max(0.0, q + size_bonus * 1.2 + speed_bonus * 1.1), 2)

    def _is_champion_better(self, cand: Dict[str, Any], champion: Dict[str, Any], priority: str = "quality") -> bool:
        rq = float(cand["exam_score"])
        cq = float(champion["exam_score"])
        if rq > cq:
            return True
        if rq <= 0:
            return False
        c_size = max(0.2, float(champion.get("size_gb") or 1.0))
        r_size = max(0.1, float(cand.get("size_gb") or c_size))
        c_tps = max(1.0, float(champion.get("avg_tps") or 1.0))
        r_tps = max(0.1, float(cand.get("avg_tps") or c_tps))
        size_drop = (c_size - r_size) / c_size
        speed_gain = (r_tps - c_tps) / c_tps

        if priority == "quality":
            return rq == cq and (size_drop >= 0.04 or speed_gain >= 0.12)
        if priority == "balanced":
            return rq >= cq - 2.0 and float(cand["composite"]) > float(champion["composite"]) + 0.8
        return rq >= cq - 5.0 and float(cand["composite"]) > float(champion["composite"]) + 1.0

    def _resolve_gguf_for_ollama(self, model_name: str) -> Optional[str]:
        for g in discover_local_ggufs():
            if g.get("source") == "ollama" and g.get("name") == model_name:
                return g.get("path")
        return None

    def _create_temp_ollama_model(
        self,
        slug: str,
        from_target: str,
        system_prompt: str,
        temperature: float,
        num_ctx: int = 4096,
        sampling: Optional[Dict[str, Any]] = None,
    ) -> None:
        ollama_bin = shutil.which("ollama") or OLLAMA_EXE
        if not ollama_bin or not os.path.isfile(ollama_bin):
            raise RuntimeError("ollama не найден в системе")
        mf = build_ollama_modelfile(
            from_target=from_target,
            params={"ctx_size": num_ctx, "backend": "vulkan", "ngl": 99},
            system_prompt=system_prompt,
            temperature=temperature,
            sampling=sampling,
        )
        tmp_mf = os.path.join(OPT_WORK_ROOT, f"Modelfile_{slug}")
        os.makedirs(OPT_WORK_ROOT, exist_ok=True)
        with open(tmp_mf, "w", encoding="utf-8") as fh:
            fh.write(mf)
        proc = subprocess.run(
            [ollama_bin, "create", slug, "-f", tmp_mf],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=180,
            creationflags=NO_WINDOW,
        )
        try:
            os.remove(tmp_mf)
        except OSError:
            pass
        if proc.returncode != 0:
            raise RuntimeError(f"ollama create ошибка: {(proc.stderr or proc.stdout)[:240]}")

    def _remove_ollama_model(self, slug: str) -> None:
        ollama_bin = shutil.which("ollama") or OLLAMA_EXE
        if not ollama_bin or not os.path.isfile(ollama_bin):
            return
        try:
            subprocess.run([ollama_bin, "rm", slug], capture_output=True, timeout=20, creationflags=NO_WINDOW)
        except Exception:
            pass

    def _convert_hf_to_temp_gguf(self, model_path: str, run_dir: str, tag: str) -> Optional[str]:
        src_dir = _resolve_hf_local_dir(model_path)
        if not os.path.isdir(src_dir):
            return None
        lab_bridge.ensure_loaded()
        ml = lab_bridge._mods.get("merge_lora")
        conv_script = ml.find_convert_script() if ml else None
        if not conv_script or not os.path.isfile(conv_script):
            return None
        bins = find_llama_binaries()
        py = lab_bridge._lab_python()
        f16_path = os.path.join(run_dir, f"eval_{tag}_f16.gguf")
        q_path = os.path.join(run_dir, f"eval_{tag}_q4.gguf")
        self._log(f"Быстрая конвертация HF → GGUF для GPU-экзамена ({tag})...")
        cproc = subprocess.run(
            [py, conv_script, src_dir, "--outfile", f16_path, "--outtype", "f16"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=480,
            creationflags=NO_WINDOW,
        )
        if cproc.returncode != 0 or not os.path.isfile(f16_path):
            return None
        q_exe = bins.get("llama_quantize")
        if q_exe and os.path.isfile(q_exe):
            q_env = os.environ.copy()
            if bins.get("lib_dir"):
                q_env["PATH"] = f"{bins['lib_dir']};" + q_env.get("PATH", "")
            qproc = subprocess.run(
                [q_exe, "--allow-requantize", "--leave-output-tensor", f16_path, q_path, "Q4_K_M"],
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
                try:
                    os.remove(f16_path)
                except OSError:
                    pass
                return q_path
        return f16_path

    def _eval_hf_smart(
        self,
        model_path: str,
        tasks: List[Dict[str, Any]],
        system_prompt: str,
        temperature: float,
        sampling: Dict[str, Any],
        run_dir: str,
        run_id: str,
        label: str,
        cuda_safe: bool,
        hf_ollama_cache: Dict[str, str],
        temp_ollama_slugs: List[str],
        temp_files: List[str],
    ) -> Tuple[List[Dict[str, Any]], float, float, int]:
        local_dir = _resolve_hf_local_dir(model_path)
        size_gb = _dir_or_file_gb(local_dir)
        n_layers = _read_hf_num_layers(local_dir)

        if cuda_safe:
            with self._lock:
                self._state["exam_backend"] = "PyTorch CUDA GPU"
            ev = self._run_hf_worker(
                {
                    "action": "eval_hf",
                    "model_path": model_path,
                    "tasks": tasks,
                    "system_prompt": system_prompt,
                    "temperature": temperature,
                    "sampling": sampling,
                },
                run_dir,
                label,
            )
            return ev["answers"], float(ev["avg_tps"]), float(ev.get("size_gb") or size_gb), int(ev.get("n_layers") or n_layers)

        ollama_bin = shutil.which("ollama") or OLLAMA_EXE
        if ollama_bin and os.path.isfile(ollama_bin):
            slug = hf_ollama_cache.get(local_dir)
            if not slug:
                tag = f"{run_id}_{len(hf_ollama_cache)}"
                gguf_path = self._convert_hf_to_temp_gguf(local_dir, run_dir, tag)
                if gguf_path and os.path.isfile(gguf_path):
                    temp_files.append(gguf_path)
                    slug = f"helios-eval-{tag}"
                    try:
                        self._create_temp_ollama_model(slug, gguf_path, system_prompt, temperature, sampling=sampling)
                        hf_ollama_cache[local_dir] = slug
                        temp_ollama_slugs.append(slug)
                    except Exception as exc:
                        self._log(f"Быстрый GPU-экзамен через Ollama недоступен ({exc}), переход на CPU")
                        slug = None
            if slug:
                with self._lock:
                    self._state["exam_backend"] = "Ollama GPU (быстрый режим)"
                answers, avg_tps = self._eval_ollama_model(slug, tasks, system_prompt, temperature, sampling=sampling)
                return answers, avg_tps, size_gb, n_layers

        with self._lock:
            self._state["exam_backend"] = "PyTorch CPU"
        ev = self._run_hf_worker(
            {
                "action": "eval_hf",
                "model_path": model_path,
                "tasks": tasks,
                "system_prompt": system_prompt,
                "temperature": temperature,
                "sampling": sampling,
            },
            run_dir,
            label,
        )
        return ev["answers"], float(ev["avg_tps"]), float(ev.get("size_gb") or size_gb), int(ev.get("n_layers") or n_layers)

    def _generate_error_remediation_pairs(
        self,
        goal: str,
        champion: Dict[str, Any],
        base_pairs: List[Dict[str, str]],
    ) -> List[Dict[str, str]]:
        failed = [t for t in champion.get("task_results", []) if not t.get("passed")]
        if not failed:
            return base_pairs
        err_summary = "\n".join(
            f"- {t['title']}: ошибка `{t['detail']}`"
            for t in failed[:5]
        )
        prompt = (
            f"Цель модели: {goal}\n"
            f"На экзамене модель провалила задачи по следующим причинам:\n{err_summary}\n\n"
            "Сгенерируй 6 НОВЫХ обучающих примеров (НЕ копируй экзамен, придумай другие задачи на те же слабые навыки: "
            "типы данных, граничные случаи, синтаксис, точные имена функций).\n"
            'Верни ТОЛЬКО JSON: {"pairs": [{"prompt": "...", "answer": "..."}]}'
        )
        try:
            raw = self._ask_conductor(
                prompt,
                "Ты опытный наставник по обучению LLM. Создавай чистые обучающие пары для устранения ошибок. Отвечай только JSON.",
                temperature=0.35,
            )
            obj = extract_json_object(raw) or {}
            gen = obj.get("pairs") or []
            clean = [
                {"prompt": str(p["prompt"]).strip(), "answer": str(p["answer"]).strip()}
                for p in gen
                if isinstance(p, dict) and p.get("prompt") and p.get("answer")
            ]
            if len(clean) >= 3:
                self._log(f"ИИ-Дирижёр создал {len(clean)} новых обучающих примеров по слабым местам (без зубрёжки экзамена)")
                return clean + base_pairs[:2]
        except Exception:
            pass
        return base_pairs

    def _craft_error_aware_prompt(self, goal: str, base_sys_prompt: str, champion: Dict[str, Any]) -> str:
        failed = [t for t in champion.get("task_results", []) if not t.get("passed")]
        if not failed:
            return base_sys_prompt
        err_lines = "\n".join(
            f"- Задача «{t['title']}»: ошибка `{t['detail']}` | фрагмент ответа: `{(t.get('answer_snippet') or '')[:220]}`"
            for t in failed[:4]
        )
        prompt = (
            f"Цель модели: {goal}\n"
            f"Текущая системная инструкция:\n{champion.get('system_prompt') or base_sys_prompt}\n\n"
            f"Ошибки модели на экзамене:\n{err_lines}\n\n"
            "Напиши улучшенную, краткую и жёсткую системную инструкцию (4–7 коротких правил + 1 мини-шаблон поведения), "
            "которая устранит эти классы ошибок на ЛЮБЫХ похожих задачах (не упоминай конкретные названия задач экзамена!).\n"
            'Верни ТОЛЬКО JSON: {"system_prompt": "..."}'
        )
        try:
            raw = self._ask_conductor(
                prompt,
                "Ты специалист по prompt-engineering для LLM. Отвечай строго валидным JSON.",
                temperature=0.2,
            )
            obj = extract_json_object(raw) or {}
            sp = str(obj.get("system_prompt") or "").strip()
            if len(sp) >= 30:
                return sp
        except Exception:
            pass
        return (
            base_sys_prompt
            + " Строго соблюдай точные имена функций и классов из условия, проверяй типы (dict vs list, пустой ввод), "
            + "обрабатывай граничные случаи и выводи полный синтаксически корректный код в одном блоке."
        )

    def _conductor_decide_action(
        self,
        round_idx: int,
        target_type: str,
        priority: str,
        enabled_algos: Dict[str, Any],
        rounds_so_far: List[Dict[str, Any]],
        champion: Dict[str, Any],
        laziest_layers: List[int],
        used_sigs: set,
    ) -> Dict[str, Any]:
        allowed = []
        if target_type == "hf":
            if enabled_algos.get("profile_tune", True):
                allowed.append('{"action":"profile_tune","reason":"улучшить системную инструкцию и правила под проваленные тесты (поднимает качество)"}')
            if enabled_algos.get("sampling_tune", True):
                allowed.append('{"action":"sampling_tune","profile":"deterministic_code","reason":"подобрать temperature/top_p/min_p (deterministic_code | balanced_precise | structured_explore)"}')
            if enabled_algos.get("qlora_heal", True):
                allowed.append('{"action":"qlora_heal","steps":14,"reason":"дообучить QLoRA на новых тренировочных примерах по слабым местам (поднимает качество)"}')
            if enabled_algos.get("svd_laser", True):
                allowed.append('{"action":"svd_laser","top_layers":4,"rank_ratio":0.86,"reason":"очистить шумовой хвост матриц верхних слоёв (НЕ уменьшает ГБ, снижает галлюцинации)"}')
            if enabled_algos.get("layer_prune", False) and laziest_layers:
                allowed.append('{"action":"layer_prune","drop_count":1,"reason":"удалить 1-2 самых ленивых слоя (уменьшает ГБ и ускоряет)"}')
            if enabled_algos.get("wanda_clean", False):
                allowed.append('{"action":"wanda_clean","sparsity":0.10,"reason":"занулить 10% слабейших MLP-весов (НЕ уменьшает ГБ, очищает шум)"}')
        else:
            if enabled_algos.get("profile_tune", True):
                allowed.append('{"action":"profile_tune","reason":"улучшить системную инструкцию и анти-баг правила под конкретные ошибки экзамена"}')
            if enabled_algos.get("sampling_tune", True):
                allowed.append('{"action":"sampling_tune","profile":"deterministic_code","reason":"подобрать параметры сэмплинга (deterministic_code | balanced_precise | structured_explore)"}')
            if enabled_algos.get("gguf_quant", False):
                allowed.append('{"action":"gguf_quant","quant_type":"Q4_K_S","reason":"переквантование GGUF в компактный квант (Q4_K_S | IQ4_XS | Q3_K_M)"}')
        allowed.append('{"action":"stop_early","reason":"остановить досрочно, если экзамен уже 100% и цель достигнута"}')

        hist_brief = [
            {
                "round": r["round"],
                "action": r["action"],
                "exam_score": r["exam_score"],
                "passed": f"{r['passed_count']}/{r['total_count']}",
                "size_gb": r["size_gb"],
                "avg_tps": r["avg_tps"],
                "status": r["decision"],
                "failed_tasks": [t["title"] + ": " + t["detail"] for t in r.get("task_results", []) if not t["passed"]][:4],
            }
            for r in rounds_so_far
        ]

        prio_hint = {
            "quality": "ПРИОРИТЕТ: МАКСИМУМ КАЧЕСТВА ЭКЗАМЕНА. Размер файла не важен — выбирай методы, которые реально исправят проваленные тесты!",
            "balanced": "ПРИОРИТЕТ: БАЛАНС качества и скорости.",
            "speed": "ПРИОРИТЕТ: СЖАТИЕ И СКОРОСТЬ при удержании качества.",
        }.get(priority, "")

        prompt = (
            f"Раунд оптимизации #{round_idx}. {prio_hint}\n"
            f"Текущий чемпион: балл={champion['exam_score']}% ({champion['passed_count']}/{champion['total_count']}), скорость={champion['avg_tps']} ток/с, размер={champion['size_gb']} ГБ.\n"
            f"История раундов:\n{json.dumps(hist_brief, ensure_ascii=False)}\n"
            + (f"Кандидаты «ленивых» слоёв (ShortGPT): {laziest_layers[:5]}\n" if laziest_layers else "")
            + "Доступные проверенные алгоритмы (выбери ОДИН, не повторяй уже сделанное):\n"
            + "\n".join(allowed)
            + "\nВерни ТОЛЬКО JSON выбранного действия с честным коротким `reason` на русском."
        )

        decision = None
        try:
            raw = self._ask_conductor(
                prompt,
                "Ты ИИ-Дирижёр оптимизации LLM. Выбирай только из разрешённых алгоритмов и отвечай строго валидным JSON.",
                temperature=0.2,
            )
            decision = extract_json_object(raw)
        except Exception:
            decision = None

        valid_acts = ("svd_laser", "layer_prune", "wanda_clean", "qlora_heal", "gguf_quant", "profile_tune", "sampling_tune", "stop_early")
        if decision and isinstance(decision.get("action"), str):
            act = decision["action"].strip()
            if act in valid_acts and (act == "stop_early" or enabled_algos.get(act, True)):
                sig = f"{act}:{decision.get('drop_count')}:{decision.get('rank_ratio')}:{decision.get('quant_type')}:{decision.get('profile')}:{round_idx if act == 'profile_tune' else 0}"
                if sig not in used_sigs:
                    used_sigs.add(sig)
                    return decision

        if target_type == "hf":
            fallbacks = [
                {"action": "profile_tune", "reason": "Работа над ошибками: усиление системной инструкции под проваленные тесты"},
                {"action": "sampling_tune", "profile": "deterministic_code", "reason": "Подбор строгих параметров декодирования (temp=0.05, top_p=0.85)"},
                {"action": "qlora_heal", "steps": 14, "reason": "QLoRA-дообучение на новых примерах по проваленным темам"},
                {"action": "svd_laser", "top_layers": 4, "rank_ratio": 0.86, "reason": "Мягкая SVD-очистка шума верхних слоёв"},
                {"action": "layer_prune", "drop_count": 1, "reason": "Удаление 1 самого ленивого слоя по ShortGPT"},
                {"action": "sampling_tune", "profile": "balanced_precise", "reason": "Проверка сбалансированного профиля декодирования"},
            ]
        else:
            fallbacks = [
                {"action": "profile_tune", "reason": "Работа над ошибками: усиление системной инструкции и правил под проваленные тесты"},
                {"action": "sampling_tune", "profile": "deterministic_code", "reason": "Строгий профиль декодирования для точного кода (temp=0.05, top_p=0.85)"},
                {"action": "sampling_tune", "profile": "balanced_precise", "reason": "Сбалансированный профиль декодирования (temp=0.15, top_p=0.90, min_p=0.08)"},
                {"action": "gguf_quant", "quant_type": "Q4_K_S", "reason": "Компактное переквантование GGUF в Q4_K_S"},
                {"action": "gguf_quant", "quant_type": "Q3_K_M", "reason": "3-битное сжатие GGUF в Q3_K_M с проверкой экзамена"},
            ]
        for fb in fallbacks:
            act = fb["action"]
            if act != "stop_early" and not enabled_algos.get(act, True):
                continue
            if act == "layer_prune" and not laziest_layers:
                continue
            sig = f"{act}:{fb.get('drop_count')}:{fb.get('rank_ratio')}:{fb.get('quant_type')}:{fb.get('profile')}"
            if sig not in used_sigs:
                used_sigs.add(sig)
                return fb
        return {"action": "stop_early", "reason": "Все запланированные алгоритмы проверены"}

    def _run_pipeline(self) -> None:
        with self._lock:
            run_id = self._state["run_id"]
            goal = self._state["goal"]
            priority = self._state.get("priority", "quality")
            target = dict(self._state["target"])
            max_rounds = int(self._state["max_rounds"])
            algos = dict(self._state["algorithms"])
            auto_save = bool(self._state["auto_save_ollama"])
            save_name = self._state["save_name"]

        run_dir = os.path.join(OPT_WORK_ROOT, f"run_{run_id}")
        os.makedirs(run_dir, exist_ok=True)
        temp_ollama_slugs: List[str] = []
        temp_files: List[str] = []
        hf_ollama_cache: Dict[str, str] = {}

        try:
            plan = self._stage1_conductor_plan()
            if self._cancel.is_cancelled():
                raise RuntimeError("Остановлено пользователем")

            exam_mode = plan["exam_mode"]
            tasks = plan["tasks"]
            base_sys_prompt = plan["system_prompt"]
            cal_texts = plan["calibration_texts"]
            base_train_pairs = [
                {"prompt": t["prompt"], "answer": t["reference_answer"]}
                for t in tasks
                if t.get("reference_answer")
            ]
            base_sampling = {"top_p": 0.9, "min_p": 0.05, "repeat_penalty": 1.05}

            self._set_stage("Этап 2/4 · Прогон 0 (базовый экзамен модели ДО)...", 2, 20)

            laziest_layers: List[int] = []
            base_artifact = target["id"]
            base_n_layers = 0
            base_size_gb = 0.0
            cuda_safe = False

            if target["type"] == "hf":
                local_hf = _resolve_hf_local_dir(target["id"])
                base_size_gb = _dir_or_file_gb(local_hf)
                base_n_layers = _read_hf_num_layers(local_hf)

                try:
                    pr = self._run_hf_worker({"action": "probe_cuda"}, run_dir, "Проверка GPU")
                    cuda_safe = bool(pr.get("cuda_safe"))
                except Exception:
                    cuda_safe = False

                if algos.get("layer_prune", False):
                    self._log("Запуск алгоритма ShortGPT: диагностика важности слоёв (до 6 прогонов)...")
                    an = self._run_hf_worker(
                        {"action": "analyze", "model_path": target["id"], "calibration_texts": cal_texts},
                        run_dir,
                        "ShortGPT Анализ",
                    )
                    laziest_layers = an.get("laziest_layers") or []
                    base_n_layers = int(an.get("n_layers", base_n_layers))
                    base_size_gb = float(an.get("size_gb", base_size_gb))
                    with self._lock:
                        self._state["layer_importance"] = an.get("layers") or []
                        self._state["laziest_layers"] = laziest_layers
                    self._log(f"Диагностика завершена: {base_n_layers} слоёв ({base_size_gb} ГБ). Кандидаты: {laziest_layers[:5]}")
                else:
                    self._log(f"ShortGPT Layer Pruning отключён — пропускаем диагностику слоёв ({base_n_layers} сл., {base_size_gb} ГБ)")

                answers, avg_tps, base_size_gb, base_n_layers = self._eval_hf_smart(
                    model_path=target["id"],
                    tasks=tasks,
                    system_prompt=base_sys_prompt,
                    temperature=0.25,
                    sampling=base_sampling,
                    run_dir=run_dir,
                    run_id=run_id,
                    label="Базовый экзамен",
                    cuda_safe=cuda_safe,
                    hf_ollama_cache=hf_ollama_cache,
                    temp_ollama_slugs=temp_ollama_slugs,
                    temp_files=temp_files,
                )
            elif target["type"] == "ollama":
                with self._lock:
                    self._state["exam_backend"] = "Ollama GPU"
                blob_path = self._resolve_gguf_for_ollama(target["id"])
                base_size_gb = _dir_or_file_gb(blob_path) if blob_path else 0.0
                answers, avg_tps = self._eval_ollama_model(target["id"], tasks, base_sys_prompt, 0.25, sampling=base_sampling)
            else:
                with self._lock:
                    self._state["exam_backend"] = "Ollama GPU (GGUF)"
                base_size_gb = _dir_or_file_gb(target["id"])
                tmp_base_slug = f"helios-opt-base-{run_id}"
                self._create_temp_ollama_model(tmp_base_slug, target["id"], base_sys_prompt, 0.25, sampling=base_sampling)
                temp_ollama_slugs.append(tmp_base_slug)
                answers, avg_tps = self._eval_ollama_model(tmp_base_slug, tasks, base_sys_prompt, 0.25, sampling=base_sampling)

            base_score, base_passed, base_results = self._grade_answers(exam_mode, tasks, answers)
            baseline_rec = {
                "round": 0,
                "action": "baseline",
                "action_label": "Исходная модель (ДО)",
                "reason": "Контрольный замер до оптимизации",
                "exam_score": base_score,
                "passed_count": base_passed,
                "total_count": len(tasks),
                "avg_tps": avg_tps,
                "size_gb": base_size_gb,
                "n_layers": base_n_layers,
                "composite": base_score,
                "decision": "БАЗА",
                "artifact_path": base_artifact,
                "system_prompt": base_sys_prompt,
                "temperature": 0.25,
                "sampling": dict(base_sampling),
                "task_results": base_results,
            }
            champion = dict(baseline_rec)
            with self._lock:
                self._state["baseline"] = baseline_rec
                self._state["champion"] = champion
                self._state["rounds"].append(baseline_rec)
            self._log(f"База зафиксирована: {base_score}% ({base_passed}/{len(tasks)} тестов), {avg_tps} ток/с, {base_size_gb} ГБ")

            used_sigs = set()
            bins = find_llama_binaries()

            for r_idx in range(1, max_rounds + 1):
                if self._cancel.is_cancelled():
                    raise RuntimeError("Остановлено пользователем")
                if priority == "quality" and float(champion["exam_score"]) >= 100.0 and not algos.get("layer_prune", False) and not algos.get("gguf_quant", False):
                    self._log("Экзамен уже пройден на 100% — досрочное завершение")
                    break

                pct = int(30 + (r_idx - 1) / max(1, max_rounds) * 55)
                self._set_stage(f"Этап 3/4 · Раунд {r_idx}/{max_rounds} — ИИ-Дирижёр выбирает алгоритм...", 3, pct)
                with self._lock:
                    self._state["current_round"] = r_idx
                    rounds_copy = list(self._state["rounds"])

                choice = self._conductor_decide_action(
                    r_idx,
                    target["type"],
                    priority,
                    algos,
                    rounds_copy,
                    champion,
                    laziest_layers,
                    used_sigs,
                )
                act = choice.get("action", "stop_early")
                reason = str(choice.get("reason") or "")
                self._log(f"Раунд {r_idx} · Выбор Дирижёра: [{act}] — {reason}")
                if act == "stop_early":
                    break

                round_out_dir = os.path.join(run_dir, f"round_{r_idx}_{act}")
                cand_artifact = champion["artifact_path"]
                cand_sys_prompt = champion["system_prompt"]
                cand_temp = float(champion.get("temperature", 0.2))
                cand_sampling = dict(champion.get("sampling") or base_sampling)
                cand_n_layers = int(champion.get("n_layers", base_n_layers))
                cand_size_gb = float(champion.get("size_gb", base_size_gb))
                act_label = act

                try:
                    if act == "profile_tune":
                        cand_sys_prompt = self._craft_error_aware_prompt(goal, base_sys_prompt, champion)
                        cand_temp = min(cand_temp, 0.15)
                        act_label = f"Работа над ошибками: системная инструкция (temp={cand_temp})"
                    elif act == "sampling_tune":
                        prof_key = str(choice.get("profile") or "deterministic_code")
                        if prof_key not in SAMPLING_PROFILES:
                            prof_key = "deterministic_code"
                        sp = SAMPLING_PROFILES[prof_key]
                        cand_temp = float(sp["temperature"])
                        cand_sampling = {
                            "top_p": sp["top_p"],
                            "min_p": sp["min_p"],
                            "repeat_penalty": sp["repeat_penalty"],
                        }
                        act_label = f"Тюнинг сэмплинга: {sp['label']}"

                    if target["type"] == "hf":
                        if act == "svd_laser":
                            tl = max(1, min(8, int(choice.get("top_layers", 4))))
                            rr = max(0.70, min(0.95, float(choice.get("rank_ratio", 0.86))))
                            act_label = f"LASER SVD (верхние {tl} сл., ранг {int(rr * 100)}%)"
                            wres = self._run_hf_worker(
                                {"action": "svd_laser", "model_path": champion["artifact_path"], "output_dir": round_out_dir, "top_layers": tl, "rank_ratio": rr},
                                run_dir,
                                act_label,
                            )
                            cand_artifact = wres["output_dir"]
                            cand_size_gb = float(wres.get("size_gb", cand_size_gb))
                        elif act == "layer_prune":
                            default_drop = 1 if base_size_gb < 5.0 else 2
                            dc = max(1, min(max(1, len(laziest_layers)), int(choice.get("drop_count", default_drop))))
                            drop_ids = laziest_layers[:dc]
                            act_label = f"ShortGPT Pruning (-{len(drop_ids)} сл.: {drop_ids})"
                            wres = self._run_hf_worker(
                                {"action": "layer_prune", "model_path": champion["artifact_path"], "output_dir": round_out_dir, "drop_indices": drop_ids},
                                run_dir,
                                act_label,
                            )
                            cand_artifact = wres["output_dir"]
                            cand_n_layers = int(wres.get("new_layers", cand_n_layers))
                            cand_size_gb = float(wres.get("size_gb", cand_size_gb))
                        elif act == "wanda_clean":
                            sp_val = max(0.05, min(0.20, float(choice.get("sparsity", 0.10))))
                            act_label = f"Wanda Очистка ({int(sp_val * 100)}%)"
                            wres = self._run_hf_worker(
                                {"action": "wanda_clean", "model_path": champion["artifact_path"], "output_dir": round_out_dir, "sparsity": sp_val},
                                run_dir,
                                act_label,
                            )
                            cand_artifact = wres["output_dir"]
                            cand_size_gb = float(wres.get("size_gb", cand_size_gb))
                        elif act == "qlora_heal":
                            st_n = max(8, min(32, int(choice.get("steps", 14))))
                            rem_pairs = self._generate_error_remediation_pairs(goal, champion, base_train_pairs)
                            act_label = f"QLoRA работа над ошибками ({st_n} шагов, {len(rem_pairs)} прим.)"
                            wres = self._run_hf_worker(
                                {
                                    "action": "qlora_heal",
                                    "model_path": champion["artifact_path"],
                                    "output_dir": round_out_dir,
                                    "train_pairs": rem_pairs,
                                    "steps": st_n,
                                    "system_prompt": cand_sys_prompt,
                                },
                                run_dir,
                                act_label,
                            )
                            cand_artifact = wres["output_dir"]
                            cand_size_gb = float(wres.get("size_gb", cand_size_gb))

                        r_answers, r_tps, cand_size_gb, cand_n_layers = self._eval_hf_smart(
                            model_path=cand_artifact,
                            tasks=tasks,
                            system_prompt=cand_sys_prompt,
                            temperature=cand_temp,
                            sampling=cand_sampling,
                            run_dir=run_dir,
                            run_id=run_id,
                            label=f"Экзамен раунда {r_idx}",
                            cuda_safe=cuda_safe,
                            hf_ollama_cache=hf_ollama_cache,
                            temp_ollama_slugs=temp_ollama_slugs,
                            temp_files=temp_files,
                        )
                    else:
                        if act == "gguf_quant":
                            qtype = str(choice.get("quant_type") or "Q4_K_S").upper()
                            if qtype not in ("Q4_K_M", "Q4_K_S", "IQ4_XS", "Q3_K_M", "Q3_K_S", "IQ3_XXS", "Q2_K"):
                                qtype = "Q4_K_S"
                            act_label = f"Переквантование GGUF → {qtype}"
                            q_exe = bins.get("llama_quantize")
                            src_gguf = target["id"] if target["type"] == "gguf" else self._resolve_gguf_for_ollama(target["id"])
                            if not q_exe or not src_gguf or not os.path.isfile(src_gguf):
                                raise RuntimeError("Не найден исходный GGUF или llama-quantize.exe")
                            unload_all_ollama_models()
                            os.makedirs(round_out_dir, exist_ok=True)
                            out_gguf = os.path.join(round_out_dir, f"opt_{run_id}_r{r_idx}_{qtype}.gguf")
                            self._log(f"Запуск llama-quantize (--allow-requantize) → {qtype}...")
                            q_env = os.environ.copy()
                            if bins.get("lib_dir"):
                                q_env["PATH"] = f"{bins['lib_dir']};" + q_env.get("PATH", "")
                            qproc = subprocess.run(
                                [q_exe, "--allow-requantize", "--leave-output-tensor", src_gguf, out_gguf, qtype],
                                cwd=bins.get("lib_dir") or None,
                                env=q_env,
                                capture_output=True,
                                text=True,
                                encoding="utf-8",
                                errors="replace",
                                timeout=600,
                                creationflags=NO_WINDOW,
                            )
                            if qproc.returncode != 0 or not os.path.isfile(out_gguf):
                                err_tail = (qproc.stderr or qproc.stdout or "")[-260:]
                                if qtype.startswith("IQ") and "imatrix" in err_tail.lower():
                                    qtype = "Q3_K_M"
                                    act_label = f"Переквантование GGUF → {qtype}"
                                    out_gguf = os.path.join(round_out_dir, f"opt_{run_id}_r{r_idx}_{qtype}.gguf")
                                    qproc = subprocess.run(
                                        [q_exe, "--allow-requantize", "--leave-output-tensor", src_gguf, out_gguf, qtype],
                                        cwd=bins.get("lib_dir") or None,
                                        env=q_env,
                                        capture_output=True,
                                        text=True,
                                        encoding="utf-8",
                                        errors="replace",
                                        timeout=600,
                                        creationflags=NO_WINDOW,
                                    )
                            if qproc.returncode != 0 or not os.path.isfile(out_gguf):
                                raise RuntimeError(f"llama-quantize ошибка: {(qproc.stderr or qproc.stdout)[-240:]}")
                            cand_artifact = out_gguf
                            cand_size_gb = _dir_or_file_gb(out_gguf)
                            tmp_slug = f"helios-opt-{run_id}-r{r_idx}"
                            self._create_temp_ollama_model(tmp_slug, out_gguf, cand_sys_prompt, cand_temp, sampling=cand_sampling)
                            temp_ollama_slugs.append(tmp_slug)
                            r_answers, r_tps = self._eval_ollama_model(tmp_slug, tasks, cand_sys_prompt, cand_temp, sampling=cand_sampling)
                        else:
                            eval_target = target["id"] if target["type"] == "ollama" else temp_ollama_slugs[0]
                            r_answers, r_tps = self._eval_ollama_model(eval_target, tasks, cand_sys_prompt, cand_temp, sampling=cand_sampling)

                    r_score, r_passed, r_results = self._grade_answers(exam_mode, tasks, r_answers)
                    r_comp = self._composite_score(
                        {"exam_score": r_score, "size_gb": cand_size_gb, "avg_tps": r_tps},
                        baseline_rec,
                        priority=priority,
                    )
                    cand_summary = {"exam_score": r_score, "size_gb": cand_size_gb, "avg_tps": r_tps, "composite": r_comp}
                    improved = self._is_champion_better(cand_summary, champion, priority=priority)
                    decision_tag = "ЧЕМПИОН" if improved else "ОТКАТ"

                    rec = {
                        "round": r_idx,
                        "action": act,
                        "action_label": act_label,
                        "reason": reason,
                        "exam_score": r_score,
                        "passed_count": r_passed,
                        "total_count": len(tasks),
                        "avg_tps": r_tps,
                        "size_gb": cand_size_gb,
                        "n_layers": cand_n_layers,
                        "composite": r_comp,
                        "decision": decision_tag,
                        "artifact_path": cand_artifact,
                        "system_prompt": cand_sys_prompt,
                        "temperature": cand_temp,
                        "sampling": cand_sampling,
                        "task_results": r_results,
                    }
                    if improved:
                        champion = dict(rec)
                        with self._lock:
                            self._state["champion"] = champion
                        self._log(f"Раунд {r_idx} → НОВЫЙ ЧЕМПИОН: {r_score}% ({r_passed}/{len(tasks)}), {r_tps} ток/с, {cand_size_gb} ГБ")
                    else:
                        if target["type"] == "hf" and cand_artifact != champion["artifact_path"] and os.path.isdir(cand_artifact):
                            shutil.rmtree(cand_artifact, ignore_errors=True)
                        self._log(f"Раунд {r_idx} → ОТКАТ: {r_score}% ({r_passed}/{len(tasks)}), рейтинг {r_comp} (чемпион: {champion['exam_score']}%)")

                    with self._lock:
                        self._state["rounds"].append(rec)

                except Exception as r_exc:
                    if self._cancel.is_cancelled():
                        raise
                    self._log(f"Раунд {r_idx} [{act}] пропущен: {r_exc}")
                    with self._lock:
                        self._state["rounds"].append({
                            "round": r_idx,
                            "action": act,
                            "action_label": act_label,
                            "reason": str(r_exc)[:220],
                            "exam_score": 0,
                            "passed_count": 0,
                            "total_count": len(tasks),
                            "avg_tps": 0,
                            "size_gb": champion["size_gb"],
                            "n_layers": champion["n_layers"],
                            "composite": 0,
                            "decision": "ОШИБКА",
                            "artifact_path": champion["artifact_path"],
                            "system_prompt": champion["system_prompt"],
                            "temperature": champion["temperature"],
                            "sampling": champion.get("sampling") or base_sampling,
                            "task_results": [],
                        })

            self._set_stage("Этап 4/4 · Подведение итогов и финализация чемпиона...", 4, 92)
            if auto_save:
                try:
                    saved = self._export_champion_internal(save_name or f"opt-{run_id}")
                    with self._lock:
                        self._state["saved_model"] = saved
                    self._log(f"Чемпион автоматически сохранён в Ollama: {saved['ollama_name']}")
                except Exception as s_exc:
                    self._log(f"Автосохранение не выполнено: {s_exc}")

            with self._lock:
                self._state["status"] = "done"
                self._state["running"] = False
                self._state["progress"] = 100
                self._state["stage"] = "Готово — чемпион выбран!"
                self._state["finished_at"] = time.time()
            self._log(
                f"Оптимизация завершена! До: {baseline_rec['exam_score']}% ({baseline_rec['avg_tps']} т/с) → "
                f"После: {champion['exam_score']}% ({champion['avg_tps']} т/с, {champion['size_gb']} ГБ)"
            )
            self._save_history_entry()
            event_bus.update_process("auto_opt_job", progress=100, status="DONE", desc="Оптимизация завершена")

        except Exception as exc:
            cancelled = self._cancel.is_cancelled()
            with self._lock:
                self._state["status"] = "stopped" if cancelled else "error"
                self._state["running"] = False
                self._state["error"] = None if cancelled else str(exc)
                self._state["stage"] = "Остановлено пользователем" if cancelled else f"Ошибка: {exc}"
                self._state["finished_at"] = time.time()
            self._log("Оптимизация остановлена пользователем" if cancelled else f"Ошибка оптимизации: {exc}")
            self._save_history_entry()
            event_bus.update_process("auto_opt_job", status="DONE" if cancelled else "ERROR", desc=str(exc)[:120])
        finally:
            for slug in temp_ollama_slugs:
                self._remove_ollama_model(slug)
            for fp in temp_files:
                try:
                    if os.path.isfile(fp):
                        os.remove(fp)
                except OSError:
                    pass

    def _export_champion_internal(self, desired_name: str, quant_type: str = "Q4_K_M") -> Dict[str, Any]:
        with self._lock:
            champ = self._state.get("champion")
            target = self._state.get("target") or {}
            run_id = self._state.get("run_id") or uuid.uuid4().hex[:6]
        if not champ:
            raise RuntimeError("Нет готового чемпиона для сохранения")

        slug = sanitize_model_slug(desired_name or f"helios-opt-{run_id}")
        art = champ["artifact_path"]
        sys_prompt = champ.get("system_prompt") or ""
        temp = float(champ.get("temperature", 0.2))
        sampling = champ.get("sampling")
        bins = find_llama_binaries()

        if target.get("type") == "hf":
            src_dir = _resolve_hf_local_dir(art)
            lab_bridge.ensure_loaded()
            ml = lab_bridge._mods.get("merge_lora")
            conv_script = ml.find_convert_script() if ml else None
            if not conv_script or not os.path.isfile(conv_script):
                raise RuntimeError("Скрипт convert_hf_to_gguf.py не найден для экспорта HF → GGUF")
            os.makedirs(GGUF_OUT_DIR, exist_ok=True)
            f16_gguf = os.path.join(GGUF_OUT_DIR, f"{slug}_f16.gguf")
            final_gguf = os.path.join(GGUF_OUT_DIR, f"{slug}_{quant_type}.gguf")

            py = lab_bridge._lab_python()
            self._log(f"Конвертация HF чемпиона → GGUF F16 ({slug})...")
            cproc = subprocess.run(
                [py, conv_script, src_dir, "--outfile", f16_gguf, "--outtype", "f16"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=600,
                creationflags=NO_WINDOW,
            )
            if cproc.returncode != 0 or not os.path.isfile(f16_gguf):
                raise RuntimeError(f"Ошибка convert_hf_to_gguf: {(cproc.stderr or cproc.stdout)[-240:]}")

            q_exe = bins.get("llama_quantize")
            if q_exe and os.path.isfile(q_exe):
                self._log(f"Квантизация GGUF → {quant_type}...")
                q_env = os.environ.copy()
                if bins.get("lib_dir"):
                    q_env["PATH"] = f"{bins['lib_dir']};" + q_env.get("PATH", "")
                qproc = subprocess.run(
                    [q_exe, "--allow-requantize", "--leave-output-tensor", f16_gguf, final_gguf, quant_type],
                    cwd=bins.get("lib_dir") or None,
                    env=q_env,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=600,
                    creationflags=NO_WINDOW,
                )
                if qproc.returncode == 0 and os.path.isfile(final_gguf):
                    try:
                        os.remove(f16_gguf)
                    except OSError:
                        pass
                else:
                    final_gguf = f16_gguf
            else:
                final_gguf = f16_gguf

            self._create_temp_ollama_model(slug, final_gguf, sys_prompt, temp, sampling=sampling)
            return {"ollama_name": slug, "gguf_path": final_gguf, "size_gb": _dir_or_file_gb(final_gguf)}

        from_target = art
        if os.path.isfile(art) and art.lower().endswith(".gguf"):
            os.makedirs(GGUF_OUT_DIR, exist_ok=True)
            perm_gguf = os.path.join(GGUF_OUT_DIR, f"{slug}.gguf")
            if os.path.normpath(art) != os.path.normpath(perm_gguf):
                shutil.copy2(art, perm_gguf)
            from_target = perm_gguf

        self._create_temp_ollama_model(slug, from_target, sys_prompt, temp, sampling=sampling)
        return {
            "ollama_name": slug,
            "gguf_path": from_target if os.path.isfile(from_target) else "",
            "size_gb": _dir_or_file_gb(from_target) if os.path.isfile(from_target) else champ.get("size_gb", 0),
        }

    def save_champion(self, name: str, quant_type: str = "Q4_K_M") -> Dict[str, Any]:
        with self._lock:
            if self._state["running"]:
                raise RuntimeError("Дождитесь завершения оптимизации перед сохранением")
        res = self._export_champion_internal(name, quant_type)
        with self._lock:
            self._state["saved_model"] = res
        self._save_history_entry()
        return {"ok": True, **res}


auto_optimizer = AutoOptimizerEngine()
