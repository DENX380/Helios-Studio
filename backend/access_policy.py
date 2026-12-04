from typing import Any, Dict, List, Optional

CAPABILITY_KEYS = (
    "read_workspace",
    "write_workspace",
    "read_full_pc",
    "write_full_pc",
    "run_shell",
    "shell_require_confirm",
    "allow_dangerous_shell",
    "allow_launch_apps",
    "allow_web_search",
    "allow_mcp",
    "allow_subagents",
    "allow_artifacts",
    "allow_media_tools",
)

ACCESS_PRESETS: List[Dict[str, Any]] = [
    {
        "id": "chat_only",
        "title": "Только чат",
        "short": "Чат",
        "icon": "💬",
        "risk": "safe",
        "risk_label": "БЕЗОПАСНО",
        "desc": "Никакого доступа к файлам, терминалу и сети. Модель просто общается текстом без вызова инструментов.",
        "caps": {
            "read_workspace": False,
            "write_workspace": False,
            "read_full_pc": False,
            "write_full_pc": False,
            "run_shell": False,
            "shell_require_confirm": True,
            "allow_dangerous_shell": False,
            "allow_launch_apps": False,
            "allow_web_search": False,
            "allow_mcp": False,
            "allow_subagents": False,
            "allow_artifacts": False,
            "allow_media_tools": False,
        },
    },
    {
        "id": "read_project",
        "title": "Чтение проекта",
        "short": "Чтение",
        "icon": "👁",
        "risk": "safe",
        "risk_label": "ТОЛЬКО ЧТЕНИЕ",
        "desc": "Чтение и поиск файлов строго внутри рабочей папки проекта, веб-поиск, медиа-ИИ и артефакты. Запись и команды заблокированы.",
        "caps": {
            "read_workspace": True,
            "write_workspace": False,
            "read_full_pc": False,
            "write_full_pc": False,
            "run_shell": False,
            "shell_require_confirm": True,
            "allow_dangerous_shell": False,
            "allow_launch_apps": False,
            "allow_web_search": True,
            "allow_mcp": False,
            "allow_subagents": True,
            "allow_artifacts": True,
            "allow_media_tools": True,
        },
    },
    {
        "id": "workspace_safe",
        "title": "Проект (с подтверждением)",
        "short": "Проект",
        "icon": "🛠",
        "risk": "medium",
        "risk_label": "РЕКОМЕНДУЕТСЯ",
        "desc": "Чтение и правка файлов с откатом строго в папке проекта; потенциально опасные команды спрашивают подтверждение.",
        "caps": {
            "read_workspace": True,
            "write_workspace": True,
            "read_full_pc": False,
            "write_full_pc": False,
            "run_shell": True,
            "shell_require_confirm": True,
            "allow_dangerous_shell": False,
            "allow_launch_apps": False,
            "allow_web_search": True,
            "allow_mcp": True,
            "allow_subagents": True,
            "allow_artifacts": True,
            "allow_media_tools": True,
        },
    },
    {
        "id": "workspace_auto",
        "title": "Автономно в проекте",
        "short": "Авто-проект",
        "icon": "⚡",
        "risk": "elevated",
        "risk_label": "АВТОНОМНО",
        "desc": "Полная автономность внутри рабочей папки (правка файлов и команды без подтверждений), но без выхода за пределы проекта.",
        "caps": {
            "read_workspace": True,
            "write_workspace": True,
            "read_full_pc": False,
            "write_full_pc": False,
            "run_shell": True,
            "shell_require_confirm": False,
            "allow_dangerous_shell": False,
            "allow_launch_apps": False,
            "allow_web_search": True,
            "allow_mcp": True,
            "allow_subagents": True,
            "allow_artifacts": True,
            "allow_media_tools": True,
        },
    },
    {
        "id": "full_pc",
        "title": "Полный доступ к ПК",
        "short": "Полный ПК",
        "icon": "🔓",
        "risk": "high",
        "risk_label": "ПОЛНЫЙ ДОСТУП",
        "desc": "Чтение и запись файлов на всём компьютере, системная диагностика, запуск приложений и команд терминала без ограничений папки.",
        "caps": {
            "read_workspace": True,
            "write_workspace": True,
            "read_full_pc": True,
            "write_full_pc": True,
            "run_shell": True,
            "shell_require_confirm": False,
            "allow_dangerous_shell": False,
            "allow_launch_apps": True,
            "allow_web_search": True,
            "allow_mcp": True,
            "allow_subagents": True,
            "allow_artifacts": True,
            "allow_media_tools": True,
        },
    },
]

PRESET_BY_ID: Dict[str, Dict[str, Any]] = {p["id"]: p for p in ACCESS_PRESETS}


def model_policy_key(provider: str, model: str) -> str:
    return f"{(provider or 'ollama').strip().lower()}:{(model or '').strip()}"


def normalize_policy(raw: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    raw = raw if isinstance(raw, dict) else {}
    lvl = str(raw.get("level") or "workspace_safe").strip().lower()
    if lvl not in PRESET_BY_ID and lvl != "custom":
        lvl = "workspace_safe"
    base_preset = PRESET_BY_ID.get(lvl, PRESET_BY_ID["workspace_safe"])
    caps = dict(base_preset["caps"])
    for key in CAPABILITY_KEYS:
        if key in raw:
            caps[key] = bool(raw[key])
    if caps["read_full_pc"]:
        caps["read_workspace"] = True
    if caps["write_full_pc"]:
        caps["write_workspace"] = True
        caps["read_workspace"] = True

    matched_level = "custom"
    for preset in ACCESS_PRESETS:
        if all(caps[k] == preset["caps"][k] for k in CAPABILITY_KEYS):
            matched_level = preset["id"]
            break

    meta = PRESET_BY_ID.get(matched_level)
    return {
        "level": matched_level,
        "title": meta["title"] if meta else "Индивидуальные права",
        "short": meta["short"] if meta else "Свои права",
        "icon": meta["icon"] if meta else "⚙",
        "risk": meta["risk"] if meta else ("high" if (caps["write_full_pc"] or caps["allow_dangerous_shell"] or caps["allow_launch_apps"]) else "medium"),
        **caps,
    }


def resolve_model_access_policy(cfg: Dict[str, Any], provider: Optional[str] = None, model: Optional[str] = None) -> Dict[str, Any]:
    ap = cfg.get("access_policy") if isinstance(cfg.get("access_policy"), dict) else {}
    default_pol = normalize_policy(ap.get("default"))
    prov = (provider or cfg.get("provider") or "ollama").strip().lower()
    mod = (model or cfg.get("model") or "").strip()
    key = model_policy_key(prov, mod)
    overrides = ap.get("models") if isinstance(ap.get("models"), dict) else {}
    if mod and key in overrides and isinstance(overrides[key], dict):
        pol = normalize_policy(overrides[key])
        pol["source"] = "model"
        pol["model_key"] = key
        return pol
    default_pol["source"] = "default"
    default_pol["model_key"] = key
    return default_pol


def has_any_tools(policy: Dict[str, Any]) -> bool:
    return any(
        bool(policy.get(k))
        for k in (
            "read_workspace",
            "write_workspace",
            "read_full_pc",
            "write_full_pc",
            "run_shell",
            "allow_launch_apps",
            "allow_web_search",
            "allow_mcp",
            "allow_subagents",
            "allow_artifacts",
            "allow_media_tools",
        )
    )


def is_tool_allowed(tool_name: str, policy: Dict[str, Any]) -> tuple[bool, str]:
    name = (tool_name or "").strip()
    if policy.get("level") == "chat_only" or not has_any_tools(policy):
        return False, "Доступ к инструментам и ПК отключён (режим «Только чат»)."
    if name in ("list_files", "read_file", "grep_search"):
        if policy.get("read_workspace") or policy.get("read_full_pc"):
            return True, ""
        return False, "Чтение файлов запрещено настройками прав доступа модели."
    if name in ("write_file", "edit_file"):
        if policy.get("write_workspace") or policy.get("write_full_pc"):
            return True, ""
        return False, "Запись и изменение файлов запрещены настройками прав доступа модели."
    if name == "run_command":
        if policy.get("run_shell"):
            return True, ""
        return False, "Запуск команд терминала запрещён настройками прав доступа модели."
    if name == "docker_action":
        if policy.get("run_shell"):
            return True, ""
        return False, "Управление Docker-контейнерами требует права на запуск команд терминала."
    if name == "system_info":
        if policy.get("read_full_pc") or policy.get("run_shell"):
            return True, ""
        return False, "Просмотр системной информации ПК запрещён настройками прав доступа модели."
    if name == "launch_app":
        if policy.get("allow_launch_apps"):
            return True, ""
        return False, "Запуск программ и открытие файлов ПК запрещены настройками прав доступа модели."
    if name == "web_search":
        if policy.get("allow_web_search"):
            return True, ""
        return False, "Веб-поиск запрещён настройками прав доступа модели."
    if name == "create_artifact":
        if policy.get("allow_artifacts"):
            return True, ""
        return False, "Создание артефактов запрещено настройками прав доступа модели."
    if name in ("media_info", "generate_voice", "generate_image", "generate_music", "generate_video"):
        if policy.get("allow_media_tools"):
            return True, ""
        return False, "Генерация медиа (голос, музыка, фото, видео) запрещена настройками прав доступа модели."
    if name == "update_steps":
        return True, ""
    if name == "spawn_subagent":
        if policy.get("allow_subagents"):
            return True, ""
        return False, "Запуск субагентов запрещён настройками прав доступа модели."
    if name == "mcp_call":
        if policy.get("allow_mcp"):
            return True, ""
        return False, "Вызов MCP-серверов запрещён настройками прав доступа модели."
    return False, f"Неизвестный инструмент: {name}"


def build_dynamic_tool_schema(policy: Dict[str, Any]) -> str:
    if policy.get("level") == "chat_only" or not has_any_tools(policy):
        return ""
    lines = [
        'Доступные инструменты (вызывай строго блоком <tool>{"tool": "имя", "args": {...}}</tool>, по одному за шаг, затем жди результат; когда задача готова — отвечай обычным текстом БЕЗ тега <tool>):'
    ]
    if policy.get("read_workspace") or policy.get("read_full_pc"):
        scope = "любой путь на ПК или относительный путь" if policy.get("read_full_pc") else "внутри рабочей папки"
        lines.append(f'- list_files {{"path": "."}} — список файлов и папок ({scope})')
        lines.append(f'- read_file {{"path": "path", "start_line": 1, "end_line": 250}} — прочитать файл ({scope})')
        lines.append(f'- grep_search {{"query": "regex", "path": "."}} — поиск текста по файлам ({scope})')
    if policy.get("write_workspace") or policy.get("write_full_pc"):
        wscope = "любой путь на ПК" if policy.get("write_full_pc") else "внутри рабочей папки"
        lines.append(f'- write_file {{"path": "path", "content": "..."}} — создать или перезаписать файл ({wscope}, с чекпоинтом отката)')
        lines.append(f'- edit_file {{"path": "path", "target": "точный фрагмент", "replacement": "новый фрагмент"}} — точечно изменить файл ({wscope})')
    if policy.get("run_shell"):
        cwd_hint = ', "cwd": "опциональная_папка"' if policy.get("read_full_pc") else ""
        conf_hint = " (опасные команды требуют подтверждения)" if policy.get("shell_require_confirm") else " (автономно)"
        lines.append(f'- run_command {{"command": "..."{cwd_hint}}} — выполнить shell-команду{conf_hint}')
        lines.append('- docker_action {"action": "status|list|templates|logs|start|stop|restart|rm|deploy_template|pull", "target": "имя_контейнера_шаблона_или_образа", "use_gpu": true} — управление Docker, список ИИ-шаблонов и развёртывание контейнеров')
    if policy.get("read_full_pc") or policy.get("run_shell"):
        lines.append('- system_info {} — получить информацию об ОС, CPU, RAM, дисках, процессах и папках пользователя')
    if policy.get("allow_launch_apps"):
        lines.append('- launch_app {"target": "путь_к_программе_файлу_или_URL", "args": []} — открыть приложение, папку, файл или ссылку на ПК')
    if policy.get("allow_web_search"):
        lines.append('- web_search {"query": "..."} — поиск актуальной информации в интернете')
    if policy.get("allow_artifacts"):
        lines.append('- create_artifact {"title": "...", "kind": "markdown|html", "summary": "...", "content": "..."} — создать отчёт, план или HTML-артефакт')
    if policy.get("allow_media_tools"):
        lines.append('- media_info {"action": "status|voices", "engine": "auto|voicestudio|kokoro_tts|free_tts|system_tts"} — проверить какие медиа-сервисы онлайн и какие голоса доступны')
        lines.append('- generate_voice {"text": "текст для озвучки", "engine": "auto"} — озвучить текст (автоматически выбирает VoiceStudio/Kokoro или встроенный бесплатный TTS; плеер сразу появится в чате)')
        lines.append('- generate_image {"prompt": "описание", "engine": "auto", "width": 768, "height": 768} — сгенерировать изображение (картинка сразу появится в чате)')
        lines.append('- generate_music {"prompt": "жанр, темп, настроение или SFX", "engine": "auto", "duration": 15} — сгенерировать музыку или звуковой эффект (ACE-Step/MusicGen или встроенный синтезатор; плеер сразу появится в чате)')
        lines.append('- generate_video {"prompt": "описание сцены", "engine": "comfyui|video_server", "frames": 33} — сгенерировать видеоклип (плеер появится в чате)')
    lines.append('- update_steps {"steps": [{"title": "Краткий шаг", "status": "in_progress|done|pending"}]} — обновить живой чек-лист выполнения')
    if policy.get("allow_subagents"):
        lines.append('- spawn_subagent {"role": "Код-ревьюер", "prompt": "..."} — запустить параллельного субагента')
    if policy.get("allow_mcp"):
        lines.append('- mcp_call {"server": "имя_сервера", "tool": "имя_инструмента", "arguments": {...}} — вызвать инструмент MCP-сервера')
    return "\n".join(lines)
