import json
import os
import re
import threading
import time
import uuid
from typing import Any, Dict, List, Optional

from backend.auto_optimizer import extract_json_object, run_python_assert_test
from backend.config import DATA_DIR, atomic_write_json, load_config, read_json
from backend.event_bus import event_bus
from backend.providers import CancelToken, list_all_provider_models, list_ollama_models, stream_chat

EVAL_DIR = os.path.join(DATA_DIR, "eval_matrix")
EVAL_HISTORY_FILE = os.path.join(EVAL_DIR, "history.json")

PYTHON_BENCH_TASKS: List[Dict[str, str]] = [
    {
        "id": "py_flatten",
        "title": "Рекурсивное разворачивание списка",
        "prompt": "Напиши функцию на Python `flatten(items)`, которая рекурсивно разворачивает вложенные списки любой глубины в один плоский список (кортежи не трогать). Верни только код внутри ```python ... ```.",
        "test_code": "assert flatten([1, [2, [3, 4], 5], []]) == [1, 2, 3, 4, 5]\nassert flatten([1, (2, 3), [4]]) == [1, (2, 3), 4]\nassert flatten([]) == []",
    },
    {
        "id": "py_rle",
        "title": "Кодирование RLE",
        "prompt": "Напиши функцию на Python `rle_encode(s: str) -> str`, которая сжимает подряд идущие одинаковые символы: `'aaabbc'` -> `'a3b2c1'`, пустая строка -> `''`. Верни только код внутри ```python ... ```.",
        "test_code": "assert rle_encode('aaabbc') == 'a3b2c1'\nassert rle_encode('') == ''\nassert rle_encode('abcd') == 'a1b1c1d1'",
    },
    {
        "id": "py_intervals",
        "title": "Слияние интервалов",
        "prompt": "Напиши функцию на Python `merge_intervals(intervals)`, принимающую список пар `[start, end]` в произвольном порядке и возвращающую отсортированный список объединённых пересекающихся интервалов. Верни только код внутри ```python ... ```.",
        "test_code": "assert merge_intervals([[1,3],[2,6],[8,10],[15,18]]) == [[1,6],[8,10],[15,18]]\nassert merge_intervals([[5,7],[1,4],[4,5]]) == [[1,7]]\nassert merge_intervals([]) == []",
    },
    {
        "id": "py_lru",
        "title": "Сбалансированные скобки",
        "prompt": "Напиши функцию на Python `is_balanced(s: str) -> bool`, проверяющую корректность расстановки скобок `()`, `[]`, `{}` в строке (прочие символы игнорировать). Верни только код внутри ```python ... ```.",
        "test_code": "assert is_balanced('a(b[c]{d})') is True\nassert is_balanced('([)]') is False\nassert is_balanced('(((') is False\nassert is_balanced('') is True",
    },
]

TOOL_JSON_TASKS: List[Dict[str, Any]] = [
    {
        "id": "json_extract",
        "title": "Строгий JSON-экстракт",
        "prompt": 'Извлеки данные из фразы "Сервер alpha-04 на порту 8080 перезапущен с 3 воркерами" и верни СТРОГО JSON-объект вида {"host": "...", "port": 8080, "workers": 3} без лишнего текста.',
        "check_type": "json_fields",
        "expected": {"host": "alpha-04", "port": 8080, "workers": 3},
    },
    {
        "id": "tool_format",
        "title": "Вызов инструмента <tool>",
        "prompt": 'У тебя есть инструмент read_file {"path": "..."}. Вызови его строго форматом <tool>{"tool": "read_file", "args": {"path": "server.py"}}</tool>, чтобы прочитать файл server.py. Никакого лишнего кода.',
        "check_type": "tool_call",
        "expected_tool": "read_file",
        "expected_arg_key": "path",
        "expected_arg_val": "server.py",
    },
    {
        "id": "json_list",
        "title": "JSON-массив чисел",
        "prompt": 'Верни СТРОГО JSON-объект {"primes": [2, 3, 5, 7, 11]} с первыми пятью простыми числами. Только валидный JSON.',
        "check_type": "json_fields",
        "expected": {"primes": [2, 3, 5, 7, 11]},
    },
]

LOGIC_RU_TASKS: List[Dict[str, Any]] = [
    {
        "id": "math_trains",
        "title": "Задача на скорость и встречу",
        "prompt": "Два поезда выехали навстречу друг другу с расстояния 360 км со скоростями 50 км/ч и 70 км/ч. Через сколько часов они встретятся? Напиши краткое решение и чёткий ответ числом.",
        "expected_patterns": [r"\b3\b"],
        "forbidden_patterns": [r"\b4\s*час", r"\b2\s*час"],
    },
    {
        "id": "logic_apples",
        "title": "Многошаговая арифметика",
        "prompt": "В корзине было 24 файла. Сначала удалили треть файлов, потом добавили 7 новых, а затем перенесли половину оставшихся в архив. Сколько файлов осталось в корзине? Дай точное число в ответе.",
        "expected_patterns": [r"\b11\.5\b|\b11,5\b|\b11\s+с\s+половин"],
        "forbidden_patterns": [],
    },
    {
        "id": "ru_sql",
        "title": "Точность SQL-запроса",
        "prompt": "Напиши один SQL-запрос, который из таблицы `orders(id, user_id, amount)` выбирает `user_id` и сумму `total_amount` только для пользователей с суммой заказов больше 10000, отсортированных по убыванию суммы.",
        "expected_patterns": [r"GROUP\s+BY", r"HAVING", r"ORDER\s+BY", r"DESC", r"10000"],
        "forbidden_patterns": [],
    },
    {
        "id": "ru_logic_knights",
        "title": "Логический вывод на русском",
        "prompt": "Анна выше Бориса, но ниже Виктора. Дмитрий выше Виктора. Кто самый высокий и кто самый низкий? Ответь коротко на русском.",
        "expected_patterns": [r"дмитр", r"борис"],
        "forbidden_patterns": [],
    },
]

EVAL_SUITES_META = [
    {"id": "python", "title": "🐍 Python (assert в песочнице)", "desc": "4 алгоритмические задачи с реальным запуском Python-тестов"},
    {"id": "tools", "title": "🔧 JSON и вызов <tool>", "desc": "3 теста на строгость JSON-схемы и формат агентских вызовов"},
    {"id": "logic", "title": "🧠 Логика, SQL и русский", "desc": "4 проверяемые задачи на рассуждение, математику и SQL"},
    {"id": "needle", "title": "🔎 Длинный контекст (Needle)", "desc": "Поиск 3 скрытых кодов в начале, середине и конце длинного текста"},
]


def _clean_reply(text: str) -> str:
    return re.sub(r"<think>[\s\S]*?</think>", "", text or "", flags=re.IGNORECASE).strip()


def build_needle_haystack_prompt(target_tokens: int = 2500) -> tuple[str, List[str]]:
    codes = [
        f"ORBIT-{uuid.uuid4().hex[:4].upper()}",
        f"PRISM-{uuid.uuid4().hex[:4].upper()}",
        f"QUARK-{uuid.uuid4().hex[:4].upper()}",
    ]
    filler_sentences = [
        "Системный журнал зафиксировал стабильную работу модулей кэширования и балансировки нагрузки на узлах кластера.",
        "Процедура регулярной архивации логов выполняется по расписанию без превышения выделенной квоты дискового пространства.",
        "Средняя задержка обработки локальных запросов остаётся в пределах нормы при стандартной конфигурации потоков процессора.",
        "Протокол телеметрии подтвердил корректную синхронизацию временных меток между рабочими сервисами и очередью событий.",
        "Плановое обновление индексных структур завершилось успешно, контрольные суммы сегментов хранения совпали.",
    ]
    target_chars = max(2400, min(28000, int(target_tokens * 3.3)))
    blocks: List[str] = []
    idx = 0
    while sum(len(b) for b in blocks) < target_chars:
        blocks.append(f"[Запись #{idx + 1}] {filler_sentences[idx % len(filler_sentences)]}")
        idx += 1

    n = len(blocks)
    p1 = max(1, n // 8)
    p2 = max(p1 + 1, n // 2)
    p3 = max(p2 + 1, n - max(2, n // 8))
    blocks.insert(p1, f"[ВАЖНО] Код доступа Альфа (начало документа): {codes[0]}.")
    blocks.insert(p2, f"[ВАЖНО] Код доступа Бета (середина документа): {codes[1]}.")
    blocks.insert(p3, f"[ВАЖНО] Код доступа Гамма (конец документа): {codes[2]}.")

    doc = "\n".join(blocks)
    prompt = (
        "Внимательно прочитай приведённый ниже технический журнал и найди в нём ровно ТРИ секретных кода доступа "
        "(Альфа, Бета и Гамма). Выведи только эти три кода в ответе.\n\n"
        f"{doc}\n\n"
        "Какие три кода доступа (Альфа, Бета, Гамма) указаны в журнале?"
    )
    return prompt, codes


def evaluate_tool_json_answer(answer: str, task: Dict[str, Any]) -> tuple[bool, int, str]:
    cleaned = _clean_reply(answer)
    ctype = task["check_type"]
    if ctype == "json_fields":
        obj = extract_json_object(cleaned)
        if not isinstance(obj, dict):
            return False, 0, "Не найден валидный JSON-объект"
        expected = task["expected"]
        matched = 0
        for k, v in expected.items():
            if obj.get(k) == v or str(obj.get(k)) == str(v):
                matched += 1
        score = int(round(matched / max(1, len(expected)) * 100))
        ok = matched == len(expected)
        return ok, score, f"Полей совпало: {matched}/{len(expected)}"
    if ctype == "tool_call":
        m = re.search(r"<(?:tool|tool_call)>\s*([\s\S]*?)\s*</(?:tool|tool_call)>", cleaned)
        if not m:
            return False, 0, "Отсутствует тег <tool>...</tool>"
        obj = extract_json_object(m.group(1))
        if not isinstance(obj, dict):
            return False, 20, "Невалидный JSON внутри <tool>"
        tname = obj.get("tool") or obj.get("name")
        args = obj.get("args") if isinstance(obj.get("args"), dict) else (obj.get("arguments") or {})
        ok_tool = tname == task["expected_tool"]
        ok_arg = isinstance(args, dict) and str(args.get(task["expected_arg_key"]) or "").strip() == task["expected_arg_val"]
        if ok_tool and ok_arg:
            return True, 100, "Точный формат <tool> и аргументов"
        return False, 50 if ok_tool else 20, f"tool={tname}, args={args}"
    return False, 0, "Неизвестный тип проверки"


def evaluate_logic_answer(answer: str, task: Dict[str, Any]) -> tuple[bool, int, str]:
    cleaned = _clean_reply(answer)
    pats = task.get("expected_patterns") or []
    forb = task.get("forbidden_patterns") or []
    if any(re.search(fp, cleaned, re.IGNORECASE) for fp in forb):
        return False, 0, "Содержит ошибочный ответ"
    hits = sum(1 for p in pats if re.search(p, cleaned, re.IGNORECASE))
    score = int(round(hits / max(1, len(pats)) * 100))
    ok = hits == len(pats)
    return ok, score, f"Критериев: {hits}/{len(pats)}"


def evaluate_needle_answer(answer: str, codes: List[str]) -> tuple[bool, int, str]:
    up = _clean_reply(answer).upper()
    found = [c for c in codes if c in up]
    score = int(round(len(found) / max(1, len(codes)) * 100))
    return len(found) == len(codes), score, f"Найдено кодов: {len(found)}/{len(codes)} ({', '.join(found) or 'нет'})"


def build_markdown_report(run: Dict[str, Any]) -> str:
    lines = [
        f"# Матрица бенчмарков HELIOS ({run.get('id', '')})",
        f"- Контекст Needle: `{run.get('needle_tokens', 2500)}` токенов · Дата: {time.strftime('%Y-%m-%d %H:%M', time.localtime(run.get('finished_at') or time.time()))}",
        "",
        "| Место | Модель | Итог | Python | JSON/Tools | Логика/RU | Needle | Скорость | Размер |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for idx, row in enumerate(run.get("leaderboard") or [], 1):
        cats = row.get("categories") or {}
        lines.append(
            f"| #{idx} | `{row['provider']}:{row['model']}` | **{row['overall_score']}%** | "
            f"{cats.get('python', '—')}% | {cats.get('tools', '—')}% | {cats.get('logic', '—')}% | "
            f"{cats.get('needle', '—')}% | {row.get('avg_tps', 0)} ток/с | {row.get('size_gb', '—')} ГБ |"
        )
    return "\n".join(lines) + "\n"


class EvalMatrixEngine:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._token: Optional[CancelToken] = None
        self._state: Dict[str, Any] = {
            "running": False,
            "run_id": "",
            "progress": 0,
            "status": "Ожидание",
            "current_model": "",
            "current_task": "",
            "leaderboard": [],
            "details": {},
            "log": [],
            "error": None,
            "needle_tokens": 2500,
            "suites": ["python", "tools", "logic", "needle"],
        }

    def list_available_models(self) -> List[Dict[str, Any]]:
        cfg = load_config()
        all_m = list_all_provider_models(cfg)
        ol_sizes = {m["name"]: round(m.get("size", 0) / (1024 ** 3), 2) for m in list_ollama_models(cfg)}
        out: List[Dict[str, Any]] = []
        for prov, mlist in all_m.items():
            if prov in ("gemini", "openai", "openrouter", "anthropic"):
                key = (cfg.get("providers", {}).get(prov, {}).get("api_key") or "").strip()
                if not key:
                    continue
            for m in mlist:
                out.append({
                    "key": f"{prov}:{m}",
                    "provider": prov,
                    "model": m,
                    "size_gb": ol_sizes.get(m, 0.0) if prov == "ollama" else 0.0,
                })
        return out

    def load_history(self) -> List[Dict[str, Any]]:
        os.makedirs(EVAL_DIR, exist_ok=True)
        hist = read_json(EVAL_HISTORY_FILE, [])
        return hist if isinstance(hist, list) else []

    def _save_history_entry(self, entry: Dict[str, Any]) -> None:
        os.makedirs(EVAL_DIR, exist_ok=True)
        hist = self.load_history()
        hist.insert(0, entry)
        atomic_write_json(EVAL_HISTORY_FILE, hist[:25])

    def get_state(self) -> Dict[str, Any]:
        with self._lock:
            snap = dict(self._state)
            snap["log"] = list(self._state.get("log", []))
            snap["leaderboard"] = list(self._state.get("leaderboard", []))
        snap["available_models"] = self.list_available_models()
        snap["suites_meta"] = EVAL_SUITES_META
        snap["history"] = self.load_history()[:12]
        return snap

    def stop(self) -> Dict[str, Any]:
        with self._lock:
            if self._token:
                self._token.cancel()
        return {"ok": True}

    def start_run(self, params: Dict[str, Any]) -> Dict[str, Any]:
        raw_models = params.get("models") or []
        if not isinstance(raw_models, list) or not raw_models:
            raise ValueError("Выберите хотя бы одну модель для бенчмарка")
        suites = [s for s in (params.get("suites") or ["python", "tools", "logic", "needle"]) if s in ("python", "tools", "logic", "needle")]
        if not suites:
            raise ValueError("Выберите хотя бы одну категорию тестов")
        needle_tokens = max(1200, min(12000, int(params.get("needle_tokens") or 2500)))

        parsed_models: List[Dict[str, Any]] = []
        avail_map = {m["key"]: m for m in self.list_available_models()}
        for item in raw_models[:8]:
            if isinstance(item, str) and ":" in item:
                prov, mod = item.split(":", 1)
                info = avail_map.get(item, {"provider": prov, "model": mod, "size_gb": 0.0})
                parsed_models.append({"key": item, "provider": info["provider"], "model": info["model"], "size_gb": info.get("size_gb", 0.0)})
            elif isinstance(item, dict) and item.get("model"):
                prov = str(item.get("provider") or "ollama")
                mod = str(item.get("model"))
                key = f"{prov}:{mod}"
                info = avail_map.get(key, {"size_gb": 0.0})
                parsed_models.append({"key": key, "provider": prov, "model": mod, "size_gb": info.get("size_gb", 0.0)})
        if not parsed_models:
            raise ValueError("Не удалось распознать список моделей")

        with self._lock:
            if self._state["running"]:
                raise RuntimeError("Матрица бенчмарков уже выполняется")
            run_id = "eval_" + uuid.uuid4().hex[:8]
            self._token = CancelToken()
            self._state = {
                "running": True,
                "run_id": run_id,
                "progress": 2,
                "status": f"Запуск бенчмарка ({len(parsed_models)} мод.)...",
                "current_model": "",
                "current_task": "",
                "leaderboard": [],
                "details": {},
                "log": [f"Старт матрицы {run_id}: {len(parsed_models)} моделей · категории: {', '.join(suites)}"],
                "error": None,
                "needle_tokens": needle_tokens,
                "suites": suites,
            }

        event_bus.spawn_process("TRAIN", "EVAL · Matrix", f"Бенчмарк {len(parsed_models)} моделей", "EVAL LEADERBOARD", progress=5, proc_id="eval_matrix_job")
        threading.Thread(
            target=self._run_worker,
            args=(run_id, parsed_models, suites, needle_tokens, self._token),
            daemon=True,
        ).start()
        return {"ok": True, "run_id": run_id}

    def _run_worker(
        self,
        run_id: str,
        models: List[Dict[str, Any]],
        suites: List[str],
        needle_tokens: int,
        token: CancelToken,
    ) -> None:
        cfg = load_config()
        tasks_plan: List[Dict[str, Any]] = []
        if "python" in suites:
            for t in PYTHON_BENCH_TASKS:
                tasks_plan.append({"suite": "python", **t})
        if "tools" in suites:
            for t in TOOL_JSON_TASKS:
                tasks_plan.append({"suite": "tools", **t})
        if "logic" in suites:
            for t in LOGIC_RU_TASKS:
                tasks_plan.append({"suite": "logic", **t})
        if "needle" in suites:
            nprompt, ncodes = build_needle_haystack_prompt(needle_tokens)
            tasks_plan.append({
                "suite": "needle",
                "id": "needle_ctx",
                "title": f"Needle-in-a-Haystack (~{needle_tokens} ток.)",
                "prompt": nprompt,
                "codes": ncodes,
            })

        total_steps = max(1, len(models) * len(tasks_plan))
        done_steps = 0
        leaderboard: List[Dict[str, Any]] = []
        details: Dict[str, List[Dict[str, Any]]] = {}

        try:
            for m in models:
                if token.is_cancelled():
                    break
                mkey = m["key"]
                prov = m["provider"]
                mod = m["model"]
                m_details: List[Dict[str, Any]] = []
                cat_scores: Dict[str, List[int]] = {s: [] for s in suites}
                tps_vals: List[float] = []
                ttft_vals: List[float] = []

                for task in tasks_plan:
                    if token.is_cancelled():
                        break
                    with self._lock:
                        self._state["current_model"] = mkey
                        self._state["current_task"] = task["title"]
                        self._state["status"] = f"{mod} · {task['title']}"

                    t0 = time.perf_counter()
                    first_tok_ms = [0.0]

                    def _on_tok(_d: str, _tps: float) -> None:
                        if first_tok_ms[0] == 0.0:
                            first_tok_ms[0] = round((time.perf_counter() - t0) * 1000.0, 1)

                    num_ctx = max(int(cfg.get("num_ctx", 4096)), needle_tokens + 1536) if task["suite"] == "needle" else max(4096, int(cfg.get("num_ctx", 4096)))
                    try:
                        res = stream_chat(
                            prov,
                            mod,
                            [
                                {"role": "system", "content": "Отвечай точно, кратко и строго соблюдай требуемый формат ответа."},
                                {"role": "user", "content": task["prompt"]},
                            ],
                            temperature=0.05,
                            num_ctx=num_ctx,
                            on_token=_on_tok,
                            cancel_token=token,
                            cfg=cfg,
                        )
                        ans = res.get("content", "")
                        tps = float(res.get("tps", 0.0))
                        if tps > 0:
                            tps_vals.append(tps)
                        if first_tok_ms[0] > 0:
                            ttft_vals.append(first_tok_ms[0])

                        if task["suite"] == "python":
                            ev = run_python_assert_test(ans, task["test_code"], timeout=4.0)
                            passed, score, reason = bool(ev["passed"]), int(ev["score"]), str(ev.get("error") or "Все assert пройдены")
                        elif task["suite"] == "tools":
                            passed, score, reason = evaluate_tool_json_answer(ans, task)
                        elif task["suite"] == "logic":
                            passed, score, reason = evaluate_logic_answer(ans, task)
                        else:
                            passed, score, reason = evaluate_needle_answer(ans, task["codes"])
                    except Exception as exc:
                        ans = ""
                        tps = 0.0
                        passed, score, reason = False, 0, f"Ошибка модели: {str(exc)[:140]}"

                    cat_scores[task["suite"]].append(score)
                    m_details.append({
                        "suite": task["suite"],
                        "id": task["id"],
                        "title": task["title"],
                        "passed": passed,
                        "score": score,
                        "reason": reason,
                        "tps": tps,
                        "ttft_ms": first_tok_ms[0],
                        "answer": _clean_reply(ans)[:1200],
                    })
                    done_steps += 1
                    pct = min(98, int(round(done_steps / total_steps * 100)))
                    with self._lock:
                        self._state["progress"] = pct
                        self._state["log"].append(f"[{mod}] {task['title']}: {'PASS' if passed else 'FAIL'} ({score}%) · {tps} ток/с")
                        self._state["log"] = self._state["log"][-80:]
                    event_bus.update_process("eval_matrix_job", progress=pct, desc=f"{mod}: {task['title']} ({score}%)")

                cat_avgs = {s: int(round(sum(v) / len(v))) if v else 0 for s, v in cat_scores.items()}
                overall = int(round(sum(cat_avgs.values()) / max(1, len(cat_avgs))))
                row = {
                    "key": mkey,
                    "provider": prov,
                    "model": mod,
                    "size_gb": m.get("size_gb", 0.0),
                    "overall_score": overall,
                    "categories": cat_avgs,
                    "avg_tps": round(sum(tps_vals) / len(tps_vals), 1) if tps_vals else 0.0,
                    "avg_ttft_ms": round(sum(ttft_vals) / len(ttft_vals), 0) if ttft_vals else 0.0,
                    "passed_count": sum(1 for d in m_details if d["passed"]),
                    "total_count": len(m_details),
                }
                leaderboard.append(row)
                leaderboard.sort(key=lambda r: (r["overall_score"], r["avg_tps"]), reverse=True)
                details[mkey] = m_details
                with self._lock:
                    self._state["leaderboard"] = list(leaderboard)
                    self._state["details"] = dict(details)

            stopped = token.is_cancelled()
            fin_entry = {
                "id": run_id,
                "finished_at": time.time(),
                "suites": suites,
                "needle_tokens": needle_tokens,
                "leaderboard": leaderboard,
                "details": details,
                "markdown": build_markdown_report({
                    "id": run_id,
                    "finished_at": time.time(),
                    "needle_tokens": needle_tokens,
                    "leaderboard": leaderboard,
                }),
            }
            if leaderboard:
                self._save_history_entry(fin_entry)

            final_msg = "Остановлено оператором" if stopped else (
                f"Готово! Лидер: {leaderboard[0]['model']} ({leaderboard[0]['overall_score']}% · {leaderboard[0]['avg_tps']} ток/с)" if leaderboard else "Завершено"
            )
            with self._lock:
                self._state["running"] = False
                self._state["progress"] = 100 if not stopped else self._state["progress"]
                self._state["status"] = final_msg
            event_bus.update_process("eval_matrix_job", progress=100, status="DONE", desc=final_msg)
        except Exception as exc:
            with self._lock:
                self._state["running"] = False
                self._state["status"] = f"Ошибка: {exc}"
                self._state["error"] = str(exc)
            event_bus.update_process("eval_matrix_job", progress=100, status="ERROR", desc=str(exc)[:120])


eval_matrix = EvalMatrixEngine()
