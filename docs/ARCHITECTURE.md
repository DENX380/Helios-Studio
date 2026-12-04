# 🏗 Техническая архитектура HELIOS // Atomic AI Studio

Документ описывает внутреннюю архитектуру, модульную структуру, механизмы безопасности, алгоритмы лаборатории моделей и полный REST/SSE API.

---

## 1. Высокоуровневая архитектура

```mermaid
flowchart TD
    UI["PySide6 QtWebEngine Desktop UI (frontend/*.js, index.html, styles.css)"]
    HTTP["FastAPI Server + Localhost Guard (server.py :8742)"]
    SSE["EventBus SSE Stream (/api/events)"]

    AGENT["AgentEngine (agent_engine.py)"]
    POLICY["AccessPolicy Engine (access_policy.py)"]
    TOOLS["Workspace, Media & Docker Tools (workspace_tools.py)"]

    PROVIDERS["LLM Providers (providers.py: Ollama / Big Engine / OpenAI / Gemini / Claude / OpenRouter)"]
    TOPO["Model Topology & 3D Weights (model_topology.py + neural_engine.js)"]

    LAB["Lab Suite: DatasetStudio, EvalMatrix, HardwareAdvisor, LabBridge"]
    OPT["Auto-Optimizer (auto_optimizer.py + isolated optimizer_worker.py)"]
    UNL["Selective Unlearning (unlearn_engine.py + isolated unlearn_worker.py)"]
    BIG["Big Models Engine (big_models_engine.py + imatrix_manager.py)"]
    MEDIA["Media Hub (media_hub.py: VoiceStudio, Kokoro, TTS, Synth, Pollinations, ComfyUI, Forge)"]
    DOCKER["Docker Manager (docker_manager.py)"]
    STORE["Local Storage (data/: config.json, sessions, artifacts, snapshots, audit.jsonl)"]

    UI <-->|"REST API"| HTTP
    SSE -->|"Live events, telemetry, neural_pulse"| UI
    HTTP --> AGENT
    HTTP --> LAB
    HTTP --> OPT
    HTTP --> UNL
    HTTP --> BIG
    HTTP --> MEDIA
    HTTP --> DOCKER
    HTTP --> TOPO

    AGENT --> POLICY
    AGENT --> PROVIDERS
    AGENT --> TOOLS
    TOOLS --> POLICY
    TOOLS --> MEDIA
    TOOLS --> DOCKER
    TOOLS --> STORE
    AGENT --> SSE
    OPT --> SSE
    UNL --> SSE
    BIG --> SSE
```

### Ключевой архитектурный принцип: разделение GUI-ядра и тяжёлых ML-воркеров
- **Основной процесс** (`desktop_app.py` → `server.py`) использует только лёгкие библиотеки (`FastAPI`, `httpx`, `psutil`, `PySide6`) — приложение запускается быстро и компилируется в компактный `.exe` (~215 МБ без 4 ГБ `torch`/`cuda`).
- **Тяжёлые PyTorch-задачи** (`optimizer_worker.py`, `unlearn_worker.py`, QLoRA) запускаются в **изолированных дочерних процессах** поверх Python-окружения лаборатории (`lab_dir/.venv`), обмениваясь структурированными JSON-событиями через `stdout`. Это гарантирует:
  - отсутствие утечек VRAM/RAM в основном приложении (память 100% освобождается ОС при завершении воркера);
  - устойчивость GUI при любых CUDA-ошибках или отмене задачи;
  - безопасную предварительную проверку совместимости CUDA (`is_cuda_matmul_safe()`) в микропроцессе-зонде перед загрузкой весов.

---

## 2. Структура проекта

```text
helios_studio/
├── desktop_app.py             # Нативная оболочка PySide6 + QtWebEngine + встроенный Uvicorn
├── server.py                  # FastAPI-сервер, Localhost Guard middleware, все REST/SSE роуты
├── build_exe.py               # Генератор иконки + сборка PyInstaller onefile EXE
├── Launch_Helios.bat          # Портативный лаунчер для Windows (автозапуск Ollama + GUI)
├── requirements.txt           # Базовые зависимости приложения
├── requirements-lab.txt       # Расширенные зависимости GPU-лаборатории (PyTorch, PEFT, Transformers)
├── examples/
│   └── arch_linux_finetune.jsonl  # Готовый QLoRA-датасет (79 примеров по Arch Linux)
├── backend/
│   ├── config.py              # Портативные пути, атомарная запись JSON, конфиг по умолчанию
│   ├── event_bus.py           # Потокобезопасный SSE pub/sub, процессы, Permission Gate, neural_pulse
│   ├── storage.py             # Сессии чатов, Time-Travel чекпоинты (diff/rollback), артефакты, audit.jsonl
│   ├── providers.py           # Единый потоковый клиент (Ollama, OpenAI-compat, Gemini, Anthropic) + CancelToken
│   ├── access_policy.py       # 5 пресетов прав доступа к ПК, 13 флагов, динамическая генерация схемы <tool>
│   ├── workspace_tools.py     # Исполнитель инструментов агента, песочница путей, shell blacklist, media & docker tools
│   ├── agent_engine.py        # Многошаговый цикл агента, парсер <tool>/<tool_call>, slash-команды, субагенты
│   ├── mcp_manager.py         # Клиент внешних MCP-серверов по протоколу JSON-RPC (stdio)
│   ├── model_topology.py      # Парсинг архитектуры LLM (слои, головы, MoE, квант, GPU/RAM/SSD) для 3D-карты
│   ├── hardware_advisor.py    # Диагностика GPU/CPU/RAM/диска + бенчмарк скорости и автоподбор моделей
│   ├── lab_bridge.py          # Мост к локальной QLoRA-лаборатории и Микшеру весов (TIES/DARE/SLERP)
│   ├── dataset_studio.py      # Студия датасетов: ИИ-учитель, Doc-to-QA, импорт чатов/файлов, очистка, JSONL
│   ├── eval_matrix.py         # Матрица бенчмарков (Python assert, JSON/Tools, Logic/RU, Needle-in-a-Haystack)
│   ├── auto_optimizer.py      # Оркестратор Авто-оптимизатора (AI Conductor + реальный экзамен + экспорт чемпиона)
│   ├── optimizer_worker.py    # Изолированный PyTorch-воркер (ShortGPT BI, LASER SVD, Wanda, QLoRA remediation)
│   ├── unlearn_engine.py      # Менеджер выборочного забывания знаний (пресеты, история, экспорт в Ollama)
│   ├── unlearn_worker.py      # Изолированный PyTorch-воркер (RMU и NPO через LoRA + disable_adapter)
│   ├── big_models_engine.py   # Управление llama-server, HF-загрузчик с докачкой, квантизация, профили, RPC, Disk-Offload
│   ├── imatrix_manager.py     # Портативная загрузка llama-imatrix с GitHub, калибровочные корпуса, сбор imatrix.gguf
│   ├── media_hub.py           # 11 бесплатных медиа-движков (VoiceStudio, Kokoro, TTS, Synth, Pollinations, ComfyUI, Forge, Wan2GP)
│   └── docker_manager.py      # Docker CLI/Daemon инспектор, управление контейнерами, 7 шаблонов ИИ-стека
├── frontend/
│   ├── index.html             # Одностраничный интерфейс всех разделов студии
│   ├── styles.css             # 3 темы («Космос», «Реактор», «Кристалл») и адаптивная сетка
│   ├── app.js                 # Ядро SPA, SSE-клиент, чат с inline-медиа, инспектор процессов и весов
│   ├── neural_engine.js       # 3D-рендерер весов трансформера (перспективная проекция, орбита, зум, импульсы)
│   ├── lab_ui.js              # UI Подбора под ПК, Обзора GPU, QLoRA, Микшера весов и Арены
│   ├── lab_suite_ui.js        # UI Студии датасетов, Матрицы бенчмарков и Авто-imatrix
│   ├── optimizer_ui.js        # UI Авто-оптимизатора и diff-просмотрщика экзамена
│   ├── unlearn_ui.js          # UI Выборочного забывания знаний (RMU / NPO)
│   ├── big_models_ui.js       # UI Big Engine (запуск, профили, вшивка, квантизация, кластер)
│   ├── integrations_ui.js     # UI Бесплатной Медиа-студии ИИ и Docker-менеджера
│   └── access_ui.js           # UI карты и тонкой настройки прав доступа моделей к ПК
└── tests/
    └── test_helios.py         # 16 модульных и интеграционных тестов
```

---

## 3. Технические детали ключевых подсистем

### 3.1. 3D-визуализатор весов трансформера (`model_topology.py` + `neural_engine.js`)
1. При выборе модели сервер извлекает её реальную топологию из Ollama `/api/show` + `/api/ps` или метаданных GGUF (число слоёв `n_layers`, число голов внимания `n_head / n_head_kv`, признак **MoE** и долю активных экспертов, квантизацию, реальный процент размещения слоёв в `GPU_VRAM` vs `CPU_RAM` vs `STANDBY`).
2. `NeuralWeightEngine` строит 3D-пластины слоёв с матричной проекцией (`yaw`/`pitch` вращение ЛКМ, зум колесом) и подписывает реальный статус каждого блока.
3. Во время инференса `AgentEngine` публикует SSE-события `neural_pulse` (`EMBED` → `PREFILL` → `THINKING` → `DECODE` → `TOOL` → `IDLE`), анимируя потоки активаций между слоями и активные эксперты.

### 3.2. Авто-оптимизатор с ИИ-Дирижёром (`auto_optimizer.py` + `optimizer_worker.py`)
Вместо ненадёжного «самопереписывания кода модели» используется замкнутый цикл верификации:
1. **ИИ-Дирижёр** (выбранная сильная локальная или облачная модель) генерирует набор проверяемых задач с реальными `assert`-тестами и на каждом раунде выбирает следующий проверенный алгоритм:
   - **Профиль и работа над ошибками:** анализ провалов экзамена и усиление системной инструкции.
   - **Тюнинг сэмплинга:** подбор `temperature`, `top_p`, `min_p`, `repeat_penalty` с вшивкой в Ollama Modelfile.
   - **QLoRA Remediation:** генерация новых тренировочных примеров по слабым темам (без копирования экзамена!) и дообучение адаптера.
   - **LASER SVD-очистка:** мягкая фильтрация шумовых сингулярных компонент верхних матриц весов.
   - **ShortGPT Layer Pruning:** оценка косинусного Block Influence ($BI_l = 1 - \cos(h_l, h_{l+1})$) и удаление наименее значимых слоёв.
   - **Wanda / Magnitude Pruning** и **переквантование GGUF (`--allow-requantize --leave-output-tensor`)**.
2. **Изолированный экзамен:** каждый кандидат прогоняется через песочницу `run_python_assert_test()` с жёстким таймаутом. Если кандидат хуже чемпиона — выполняется откат.

### 3.3. Выборочное забывание знаний (`unlearn_worker.py` + `unlearn_engine.py`)
Реализованы два современных метода с нулевым дублированием весов в памяти (эталонная модель получается через `with model.disable_adapter():`):

- **RMU (Representation Misdirection for Unlearning):**
  - Выбираются 3–4 промежуточных слоя (~22%–36% глубины трансформера), на которые вешается LoRA (`down_proj`, `o_proj`).
  - Для каждого целевого слоя $l$ вычисляется масштаб активаций $s_l = \text{RMS}(h_l)$ и случайный единичный вектор направления $u_l$, масштабируемый коэффициентом `steering_coeff`.
  - Функция потерь нормирована по масштабу слоя (работает одинаково стабильно на моделях от 0.5B до 32B):
    $$\mathcal{L}_{\text{RMU}} = \frac{1}{|L|}\sum_{l \in L} \frac{\|h_l^{\text{forget}} - c_l u_l\|_2^2}{s_l^2} + 40\alpha \cdot \frac{1}{|L|}\sum_{l \in L} \frac{\|h_l^{\text{retain}} - h_{l,\text{ref}}^{\text{retain}}\|_2^2}{s_l^2}$$
  - При превышении порога дрейфа на Retain автоматически срабатывает **Retain Guard** (плавное снижение `lr`).

- **NPO (Negative Preference Optimization):**
  - Вычисляются средние лог-вероятности токенов текущей ($\log \pi_\theta$) и эталонной ($\log \pi_{\text{ref}}$) моделей на Forget Set:
    $$\mathcal{L}_{\text{NPO}} = -\frac{2}{\beta}\mathbb{E}\left[\log \sigma\left(-\beta(\log \pi_\theta(x_f) - \log \pi_{\text{ref}}(x_f))\right)\right] + \alpha \cdot \mathcal{L}_{\text{CE}}(x_r)$$
  - В отличие от классического Gradient Ascent, лосс ограничен и не приводит к мгновенному рассыпанию речи.
- После `merge_and_unload()` чекпоинт сохраняется в компактном `FP16`, замеряется `ΔNLL` и реальные ответы **ДО → ПОСЛЕ** на Forget Probes и Retain Probes.

### 3.4. Безопасность и контроль доступа
1. **Localhost Guard Middleware (`server.py`):** жёстко блокирует HTTP-запросы с любыми внешними `Host` или `Origin` (`403 Forbidden`) — защита от DNS-rebinding и CSRF из браузера.
2. **Per-Model Access Policy (`access_policy.py`):** 13 независимых возможностей, применяемых **одновременно** на двух уровнях:
   - фильтрация системного промпта (в `chat_only` инструменты не передаются вообще);
   - жёсткая проверка на сервере внутри `execute_tool()` перед выполнением любого вызова.
3. **Песочница путей и Time-Travel:** `safe_workspace_path()` проверяет `os.path.commonpath` против выхода из папки проекта (`../`), если не включены `read_full_pc`/`write_full_pc`. Любая запись `write_file`/`edit_file` предварительно сохраняет снапшот и унифицированный `diff` с мгновенным откатом.
4. **Shell Blacklist & Permission Gate:** разрушительные команды (`rm -rf`, `format`, `diskpart`, `shutdown`, `reg delete`, пути `C:\Windows`) заблокированы по умолчанию; не-readonly команды и мутирующие действия Docker запрашивают интерактивное подтверждение через SSE `permission_request`.

---

## 4. Справочник основных REST и SSE эндпоинтов

| Группа | Эндпоинты |
| :--- | :--- |
| **Система и SSE** | `GET /api/health`, `GET /api/events` (SSE), `GET/POST /api/config`, `GET /api/models`, `GET /api/model/topology` |
| **Чат и агент** | `GET/POST /api/sessions`, `GET/DELETE /api/sessions/{id}`, `POST /api/chat/send`, `POST /api/chat/cancel`, `POST /api/permissions/{id}/decide` |
| **Файлы и откат** | `GET /api/workspace/tree`, `GET /api/workspace/file`, `POST /api/checkpoints/{id}/rollback`, `GET /api/artifacts/{id}`, `GET /api/audit` |
| **Права доступа** | `GET /api/access/policy`, `POST /api/access/policy`, `DELETE /api/access/policy/model` |
| **Лаборатория и QLoRA** | `GET /api/lab/system`, `GET /api/lab/models`, `POST /api/lab/train`, `POST /api/lab/train/stop`, `GET /api/lab/train/status`, `POST /api/lab/mixer/run`, `GET /api/advisor/state`, `POST /api/advisor/run` |
| **Студия датасетов** | `GET/POST /api/datasets`, `GET/DELETE /api/datasets/{id}`, `POST /api/datasets/{id}/items`, `POST /api/datasets/{id}/clean`, `POST /api/datasets/{id}/import_chats`, `POST /api/datasets/{id}/import_file`, `GET /api/datasets/{id}/download`, `POST /api/datasets/generate` |
| **Матрица бенчмарков** | `GET /api/eval/state`, `POST /api/eval/start`, `POST /api/eval/stop` |
| **Авто-оптимизатор** | `GET /api/optimizer/targets`, `GET /api/optimizer/state`, `POST /api/optimizer/start`, `POST /api/optimizer/stop`, `POST /api/optimizer/save_champion` |
| **Забывание знаний** | `GET /api/unlearn/state`, `POST /api/unlearn/start`, `POST /api/unlearn/stop`, `POST /api/unlearn/export_ollama`, `DELETE /api/unlearn/history/{run_id}` |
| **Большие модели и imatrix** | `GET /api/big/state`, `POST /api/big/start`, `POST /api/big/stop`, `POST /api/big/quantize`, `POST /api/big/profiles/bake`, `POST /api/big/hf/download`, `POST /api/big/rpc/check`, `POST /api/big/offload/run`, `GET /api/big/imatrix/state`, `POST /api/big/imatrix/download_tool`, `POST /api/big/imatrix/start` |
| **Медиа-студия ИИ** | `GET /api/media/state`, `POST /api/media/config`, `GET /api/media/voices`, `POST /api/media/voice`, `POST /api/media/image`, `POST /api/media/music`, `POST /api/media/video`, `GET /api/media/file/{filename}`, `DELETE /api/media/gallery/{id}` |
| **Docker** | `GET /api/docker/state`, `POST /api/docker/container/{cid}/{action}`, `GET /api/docker/container/{cid}/logs`, `POST /api/docker/pull`, `POST /api/docker/deploy_template`, `POST /api/docker/run` |
