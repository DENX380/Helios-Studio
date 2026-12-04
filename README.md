<div align="center">

<img src="assets/helios_256.png" alt="HELIOS Studio Logo" width="128" height="128" />

# ⚛ HELIOS // Atomic AI Studio

**Локальная ИИ-студия, агентская IDE и научная лаборатория для работы с нейросетями на собственном ПК**

[![Python](https://img.shields.io/badge/Python-3.10%20|%203.11%20|%203.12-38BDF8?style=flat-square&logo=python&logoColor=white)](https://python.org)
[![FastAPI](https://img.shields.io/badge/Backend-FastAPI%20%2B%20SSE-10B981?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![PySide6](https://img.shields.io/badge/Desktop-PySide6%20QtWebEngine-818CF8?style=flat-square&logo=qt&logoColor=white)](https://doc.qt.io/qtforpython-6/)
[![Local AI](https://img.shields.io/badge/AI-Ollama%20%7C%20llama.cpp%20%7C%20HF-F59E0B?style=flat-square)](https://ollama.com)
[![License: MIT](https://img.shields.io/badge/License-MIT-A78BFA?style=flat-square)](LICENSE)

*100% локально и приватно · Без телеметрии · Без привязки к конкретному железу · Сборка в один `.exe`*

[Возможности](#-ключевые-возможности) · [Галерея интерфейса](#-галерея-интерфейса) · [Быстрый старт](#-быстрый-старт) · [Медиа и Docker](#-бесплатная-медиа-студия-и-docker) · [Права доступа](#-права-доступа-моделей-к-пк) · [Архитектура](docs/ARCHITECTURE.md)

</div>

---

## Что такое HELIOS Studio?

**HELIOS // Atomic AI Studio** объединяет в одном настольном приложении весь жизненный цикл локального ИИ:
- **Агентский кокпит с 3D-визуализацией весов трансформера**, Time-Travel откатом правок файлов и гибкой матрицей прав доступа к ПК.
- **Лабораторию обучения и инженерии моделей:** QLoRA, Студию датасетов, Микшер весов (TIES/DARE/SLERP), Авто-оптимизатор с ИИ-Дирижёром и реальным Python-экзаменом, Выборочное забывание знаний (RMU / NPO) и Матрицу объективных бенчмарков.
- **Движок больших моделей (`llama.cpp`):** запуск 14B–70B+ моделей на потребительских GPU через MoE-офлоад, гибрид GPU+RAM, сжатие KV-кэша (Q4/Q8), Flash Attention, Speculative Decoding, RPC-кластер, NVMe Disk-Offload и **Авто-генератор `imatrix.dat`**.
- **Бесплатную Медиа-студию ИИ и Docker-менеджер:** озвучка (VoiceStudio, Kokoro, встроенный TTS), музыка/SFX (ACE-Step, MusicGen, встроенный синтезатор), изображения (Pollinations FLUX, ComfyUI, SD WebUI Forge, Fooocus), видео (Wan/LTX/ComfyUI) и 1-клик шаблоны Docker — доступные **и в UI, и самому ИИ-агенту прямо в чате**.

---

## 📸 Галерея интерфейса

### 1. Главный кокпит и 3D-нейросеть весов + вывод медиа в чат
Интерактивная 3D-проекция слоёв трансформера (вращение мышью, зум, живая пульсация этапов `EMBED → PREFILL → THINKING → DECODE → TOOL`, отображение MoE-экспертов и GPU/RAM/SSD размещения), агентский чат с инструментами, встроенными картинками/аудиоплеерами и откатом правок Time-Travel.

![Главный кокпит и 3D-карта весов](docs/screenshots/01-cockpit-3d.png)

### 2. Авто-оптимизатор модели под задачу (ИИ-Дирижёр + Экзамен)
Описываешь цель — выбранный **ИИ-Дирижёр** строит план и по раундам прогоняет проверенные алгоритмы (работа над ошибками QLoRA, тюнинг сэмплинга, LASER SVD-очистка, ShortGPT Layer Pruning, Wanda, переквантование GGUF), проверяя каждый раунд **реальным Python-экзаменом `assert` в песочнице** с diff ответов ДО → ПОСЛЕ и автоматическим отбором чемпиона.

![Авто-оптимизатор](docs/screenshots/02-auto-optimizer.png)

### 3. Студия датасетов (Synthetic → QLoRA / imatrix)
Создание и чистка датасетов `JSONL`: генерация пар `учитель → ученик`, **Doc-to-QA** по твоим текстам/коду, импорт удачных диалогов из чатов HELIOS, удаление дублей и шаблонных отказов, и отправка в 1 клик в **Обучение QLoRA** или как калибровочный корпус **imatrix**. В репозитории уже лежит готовый пример [examples/arch_linux_finetune.jsonl](examples/arch_linux_finetune.jsonl) (79 примеров по Arch Linux).

![Студия датасетов](docs/screenshots/03-dataset-studio.png)

### 4. Матрица объективных бенчмарков и Лидерборд
Сравнение 2–8 локальных и облачных моделей за один прогон по 4 проверяемым категориям: **Python-код (`assert`)**, **строгий JSON / `<tool>`**, **логика + SQL + русский язык** и тест длинного контекста **Needle-in-a-Haystack** (`1.8K–8.5K` токенов) с экспортом таблицы в Markdown.

![Матрица бенчмарков](docs/screenshots/04-eval-matrix.png)

### 5. Выборочное забывание знаний (Machine Unlearning — RMU / NPO)
Удаление устаревших API (Python 2, legacy SQL), личных/конфиденциальных данных (PII) или узких доменных тем из локальных HF-моделей методами **RMU** (сдвиг промежуточных слоёв + удержание Retain Set) и **NPO** (ограниченная негативная оптимизация через `disable_adapter()` без удвоения памяти) с отчётом **ДО → ПОСЛЕ** и экспортом в Ollama.

![Выборочное забывание знаний](docs/screenshots/05-unlearning.png)

### 6. Большие модели: Запуск, Ускорение, Квантизация GGUF и Авто-`imatrix`
Запуск тяжёлых GGUF-моделей с гибридным распределением GPU+RAM, MoE-офлоадом, KV Q4/Q8, Flash Attention, Speculative Decoding, вшивкой параметров в постоянную модель (Ollama + портативный `.bat`), плюс квантизация (`Q4_K_M`, `IQ4_XS`, `IQ3_XXS`, `IQ2_XXS`) с **автоматическим сбором матрицы важности `imatrix.dat`** (и 1-клик загрузкой официального `llama-imatrix` с GitHub).

| Запуск и ускорение (Big Engine) | Квантизация GGUF + Авто-imatrix |
| :---: | :---: |
| ![Большие модели](docs/screenshots/06-big-models-launcher.png) | ![Квантизация и imatrix](docs/screenshots/07-quant-imatrix.png) |

### 7. Бесплатная Медиа-студия ИИ, Docker-стек и Права доступа к ПК
| Медиа-студия ИИ (11 движков) | Docker (7 ИИ-шаблонов) | Права доступа моделей к ПК |
| :---: | :---: | :---: |
| ![Медиа-студия](docs/screenshots/08-media-studio.png) | ![Docker](docs/screenshots/09-docker.png) | ![Права доступа](docs/screenshots/10-access-control.png) |

---

## ✨ Ключевые возможности

| Раздел | Инструменты и технологии |
| :--- | :--- |
| **⚛ Главный кокпит** | 3D-карта весов трансформера (Canvas 3D orbit/zoom), чат с потоковой генерацией, `@файл`-вложения, команды `/plan`, `/build`, `/overdrive`, `/diff`, `/undo`, `/compact`, `/clear`, Time-Travel откат правок, HTML/Markdown артефакты, озвучка ответов в 1 клик. |
| **🎯 Подбор под ПК** | Автодиагностика GPU/VRAM/CPU/RAM/SSD, живой бенчмарк скорости `ток/с`, динамические рекомендации моделей под реальное железо, скачивание моделей Ollama в 1 клик. |
| **🔥 Лаборатория обучения** | **QLoRA** (график Loss + экспорт GGUF → Ollama), **Студия датасетов** (ИИ-учитель, Doc-to-QA, импорт чатов, очистка), **Микшер весов** (`TIES`, `DARE`, `SLERP`, `Task Arithmetic`). |
| **🧠 Инженерия и тесты** | **Авто-оптимизатор** (AI Conductor + ShortGPT / LASER SVD / Wanda / QLoRA / сэмплинг + Python-экзамен), **Забывание знаний** (`RMU` / `NPO` с замером ДО→ПОСЛЕ), **Матрица бенчмарков** (`Python assert`, `JSON/Tools`, `Logic/RU`, `Needle-in-a-Haystack`), **Арена** сравнения моделей. |
| **🚀 Большие модели** | `llama-server` (Vulkan / CUDA / CPU), `--cpu-moe`, `--fit on`, KV `q8_0`/`q4_0`, Flash Attention, Speculative Decoding (`ngram-simple` / `draft-simple`), вшивка сборок в Ollama и `.bat`, квантизация GGUF + **Авто-imatrix**, RPC-кластер нескольких ПК и послойный **NVMe Disk-Offload**. |
| **🎨 Медиа-студия ИИ** | **4 движка работают сразу из коробки** (Онлайн TTS RU/EN, Офлайн Голос ОС SAPI, HELIOS стерео-синтезатор музыки и SFX, Pollinations.ai FLUX) + интеграции с **VoiceStudio (`:3900`)**, **Kokoro (`:8880`)**, **ACE-Step / MusicGen (`:7865`)**, **ComfyUI (`:8188`)**, **SD WebUI Forge (`:7860`)**, **Fooocus (`:8888`)**, **Wan2GP (`:7862`)**. |
| **🐳 Docker-менеджер** | Автоопределение Docker Engine и NVIDIA GPU Runtime, управление контейнерами и логами, `docker pull`, запуск своих контейнеров и **7 бесплатных ИИ-шаблонов в 1 клик** (VoiceStudio, Kokoro, ComfyUI, MusicGen, Ollama, Open WebUI, Qdrant). |
| **🔐 Права доступа и Расширения** | 5 уровней доступа к ПК по моделям (`chat_only` → `full_pc`), 13 гранулярных флагов, чёрный список опасных shell-команд, интерактивное окно подтверждения команд, постоянные **Rules**, **Skills**, **MCP-серверы (stdio)** и полный журнал аудита `audit.jsonl`. |

---

## 🚀 Быстрый старт

### Требования
- **Python 3.10 – 3.12**
- **[Ollama](https://ollama.com/)** — для локальных LLM (рекомендуется скачать хотя бы одну модель, например `ollama pull qwen3:8b` или `ollama pull qwen2.5-coder:7b`)
- *(Опционально)* NVIDIA / AMD / Intel GPU с актуальными драйверами Vulkan или CUDA
- *(Опционально)* **Docker Desktop / Docker Engine** для развёртывания локальных ИИ-стеков в 1 клик

### 1. Установка и запуск из исходников

#### Windows (готовый `.exe` без установки Python)
Скачайте последний автономный `HELIOS_Studio.exe` со страницы [**Releases**](https://github.com/DENX380/Helios-Studio/releases/latest) и запустите его — все локальные данные автоматически создадутся рядом в папке `data/`.

#### Windows (из исходников, PowerShell)
```powershell
git clone https://github.com/DENX380/Helios-Studio.git
cd Helios-Studio
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python desktop_app.py
```

#### Linux / macOS
```bash
git clone https://github.com/DENX380/Helios-Studio.git
cd Helios-Studio
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python desktop_app.py
```

Также можно запустить только веб-сервер без Qt-оболочки и открыть в любом браузере:
```bash
python server.py
# Откройте http://127.0.0.1:8742
```

> Порт сервера по умолчанию `8742` можно переопределить переменной окружения `HELIOS_PORT=8746`.

### 2. Установка зависимостей GPU-лаборатории (опционально)
Для локального обучения **QLoRA**, **Выборочного забывания (RMU/NPO)**, **Авто-оптимизатора HF-весов** и **NVMe Disk-Offload** установите расширенный набор:
```bash
pip install -r requirements-lab.txt
```
*(Для видеокарт NVIDIA установите PyTorch с поддержкой CUDA с [pytorch.org](https://pytorch.org/get-started/locally/). При несовместимости CUDA cuBLAS с CPU воркеры автоматически и безопасно переключаются на многопоточный CPU-режим.)*

### 3. Сборка автономного `HELIOS_Studio.exe` (Windows)
```powershell
python build_exe.py
```
Скрипт автоматически сгенерирует иконку `assets/helios.ico`, исключит тяжёлые ML-библиотеки из бандла (они запускаются в изолированных воркерах) и соберёт готовый однофайловый `HELIOS_Studio.exe` (~215 МБ).

---

## 🎨 Бесплатная Медиа-студия и Docker

### Работает сразу без установки (4 встроенных движка)
| Категория | Движок | Режим |
| :--- | :--- | :--- |
| 🎙 Озвучка | **Онлайн-озвучка TTS (RU / EN)** | Бесплатно, без ключа |
| 🎙 Озвучка | **Голос ОС (Windows SAPI / espeak / say)** | 100% офлайн |
| 🎵 Музыка и SFX | **HELIOS Синтезатор музыки и SFX** | 100% офлайн (synthwave, lofi, ambient, piano, 8-bit, techno, дождь, лазер, взрыв) |
| 🖼 Изображения | **Pollinations.ai (FLUX / Turbo)** | Бесплатно, без ключа |

### Локальные Open-Source серверы (подхватываются автоматически в режиме `Авто`)
| Приложение | Порт по умолчанию | API | Назначение |
| :--- | :---: | :--- | :--- |
| **VoiceStudio (OmniVoice)** | `:3900` | `/v1/audio/speech`, `/v1/audio/voices` | Нейроозвучка и клонирование голоса |
| **Kokoro-FastAPI / Piper** | `:8880` | `/v1/audio/speech` | Сверхбыстрая TTS (работает даже на CPU) |
| **ACE-Step / AudioCraft / MusicGen** | `:7865` | `/api/generate` | Нейросетевая генерация музыки и вокала |
| **ComfyUI** | `:8188` | `/prompt`, `/history`, `/view` | Нодовый движок для FLUX, SDXL, Wan 2.1/2.2, LTX-Video |
| **SD WebUI Forge / Automatic1111** | `:7860` | `/sdapi/v1/txt2img` (`--api`) | Генерация изображений SDXL / FLUX / LoRA |
| **Fooocus API** | `:8888` | `/v1/generation/text-to-image` | Простая генерация SDXL |
| **Wan2GP / LTX-Video / FramePack** | `:7862` | `/api/generate` | Локальная генерация видео (от 6–8 ГБ VRAM) |

Все 7 популярных Docker-стеков (**VoiceStudio**, **Kokoro-FastAPI**, **ComfyUI**, **AudioCraft**, **Ollama**, **Open WebUI**, **Qdrant**) можно развернуть в 1 клик (или скопировать готовые команды `docker run`) во вкладке **«🐳 Docker и контейнеры»**.

---

## 🔐 Права доступа моделей к ПК

В разделе **«Настройки → 🔐 Права доступа к ПК»** можно задать общий профиль по умолчанию и **отдельные правила для каждой модели** (например, облачные модели перевести в 1 клик в «Только чат», а проверенной локальной выдать расширенные права):

| Уровень | Файлы проекта | Весь ПК | Терминал / Docker | Запуск программ | Медиа-ИИ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **💬 Только чат (`chat_only`)** | ✗ | ✗ | ✗ | ✗ | ✗ |
| **👁 Чтение проекта (`read_project`)** | Чтение | ✗ | ✗ | ✗ | ✓ |
| **🛠 Проект (`workspace_safe`)** *(по умолч.)* | Чтение + запись | ✗ | С подтверждением | ✗ | ✓ |
| **⚡ Авто-проект (`workspace_auto`)** | Чтение + запись | ✗ | Автономно | ✗ | ✓ |
| **🔓 Полный доступ к ПК (`full_pc`)** | Чтение + запись | Чтение + запись | Автономно | ✓ (`launch_app`) | ✓ |

**Доступные инструменты агента (`<tool>` и нативный `<tool_call>` Qwen3):**
`list_files`, `read_file`, `grep_search`, `write_file`, `edit_file`, `run_command`, `system_info`, `launch_app`, `web_search`, `create_artifact`, `update_steps`, `spawn_subagent`, `mcp_call`, `media_info`, `generate_voice`, `generate_image`, `generate_music`, `generate_video`, `docker_action`.

---

## 🧪 Тестирование

Проект покрыт 16 автоматическими модульными и интеграционными тестами (FastAPI TestClient, политика безопасности, Time-Travel откат, песочница Python `assert`, права доступа, медиа-хаб, Docker, Студия датасетов, Матрица бенчмарков, imatrix и Unlearning):

```bash
python -m unittest discover -s tests -v
```

---

## 🏗 Техническая документация

Подробная схема архитектуры, описание всех модулей `backend/` и `frontend/`, математика алгоритмов **Auto-Optimizer**, **Selective Unlearning (RMU/NPO)**, **3D Weight Topology** и полный справочник REST/SSE API вынесены в отдельный документ:

👉 **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)**

---

## 📄 Лицензия

Распространяется под лицензией [MIT](LICENSE).
