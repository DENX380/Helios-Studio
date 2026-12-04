import json
import os
import re
import shutil
import subprocess
import threading
import time
from typing import Any, Dict, List, Optional

from backend.config import NO_WINDOW
from backend.event_bus import event_bus

DOCKER_AI_TEMPLATES: List[Dict[str, Any]] = [
    {
        "id": "voicestudio",
        "title": "VoiceStudio (OmniVoice)",
        "category": "Озвучка / TTS",
        "image": "ghcr.io/omnivoice/voicestudio:latest",
        "container_name": "helios-voicestudio",
        "ports": ["127.0.0.1:3900:3900"],
        "gpu": True,
        "env": [],
        "volumes": ["helios_voicestudio_data:/app/data"],
        "desc": "Локальная студия озвучки и клонирования голоса с OpenAI API на порту 3900 (автоматически подключается к Медиа-студии HELIOS).",
        "connect_service": "voicestudio",
    },
    {
        "id": "kokoro_tts",
        "title": "Kokoro-FastAPI TTS",
        "category": "Озвучка / TTS",
        "image": "ghcr.io/remsky/kokoro-fastapi-cpu:latest",
        "container_name": "helios-kokoro-tts",
        "ports": ["127.0.0.1:8880:8880"],
        "gpu": False,
        "env": [],
        "volumes": [],
        "desc": "Сверхбыстрая бесплатная нейроозвучка на 82M параметрах — работает даже без видеокарты на CPU (порт 8880).",
        "connect_service": "kokoro_tts",
    },
    {
        "id": "comfyui",
        "title": "ComfyUI (FLUX / SDXL / Wan / LTX)",
        "category": "Изображения и Видео",
        "image": "yanwk/comfyui-boot:cu124-slim",
        "container_name": "helios-comfyui",
        "ports": ["127.0.0.1:8188:8188"],
        "gpu": True,
        "env": ["CLI_ARGS=--listen 0.0.0.0"],
        "volumes": ["helios_comfyui_storage:/root"],
        "desc": "Главный бесплатный движок для генерации изображений (FLUX, SDXL), видео (Wan 2.1, LTX-Video) и музыки (ACE-Step) на порту 8188.",
        "connect_service": "comfyui",
    },
    {
        "id": "musicgen",
        "title": "AudioCraft / MusicGen API",
        "category": "Музыка и SFX",
        "image": "ghcr.io/facebookresearch/audiocraft:latest",
        "container_name": "helios-musicgen",
        "ports": ["127.0.0.1:7865:7865"],
        "gpu": True,
        "env": [],
        "volumes": ["helios_music_cache:/root/.cache"],
        "desc": "Бесплатная генерация музыки и звуковых эффектов от Meta AudioCraft (порт 7865).",
        "connect_service": "music_server",
    },
    {
        "id": "ollama_docker",
        "title": "Ollama (LLM в контейнере)",
        "category": "Локальные LLM",
        "image": "ollama/ollama:latest",
        "container_name": "helios-ollama",
        "ports": ["127.0.0.1:11434:11434"],
        "gpu": True,
        "env": [],
        "volumes": ["helios_ollama_models:/root/.ollama"],
        "desc": "Изолированный сервер локальных языковых моделей Ollama в Docker.",
        "connect_service": "",
    },
    {
        "id": "open_webui",
        "title": "Open WebUI",
        "category": "Веб-интерфейс ИИ",
        "image": "ghcr.io/open-webui/open-webui:main",
        "container_name": "helios-open-webui",
        "ports": ["127.0.0.1:3000:8080"],
        "gpu": False,
        "env": ["OLLAMA_BASE_URL=http://host.docker.internal:11434"],
        "volumes": ["helios_openwebui_data:/app/backend/data"],
        "desc": "Популярный бесплатный веб-клиент с доступом по локальной сети (порт 3000).",
        "connect_service": "",
    },
    {
        "id": "qdrant",
        "title": "Qdrant Vector DB (RAG)",
        "category": "Память / Векторная БД",
        "image": "qdrant/qdrant:latest",
        "container_name": "helios-qdrant",
        "ports": ["127.0.0.1:6333:6333"],
        "gpu": False,
        "env": [],
        "volumes": ["helios_qdrant_data:/qdrant/storage"],
        "desc": "Быстрая бесплатная векторная база данных для локального RAG и поиска по документам (порт 6333).",
        "connect_service": "",
    },
]

SAFE_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:/-]{0,120}$")


def find_docker_exe() -> Optional[str]:
    found = shutil.which("docker")
    if found:
        return found
    if os.name == "nt":
        candidates = [
            r"C:\Program Files\Docker\Docker\resources\bin\docker.exe",
            os.path.join(os.path.expanduser("~"), "AppData", "Local", "Programs", "Docker", "Docker", "resources", "bin", "docker.exe"),
        ]
        for c in candidates:
            if os.path.isfile(c):
                return c
    return None


def build_template_command(tpl: Dict[str, Any], use_gpu: Optional[bool] = None) -> List[str]:
    gpu_flag = tpl.get("gpu", False) if use_gpu is None else bool(use_gpu)
    cmd = ["docker", "run", "-d", "--name", tpl["container_name"], "--restart", "unless-stopped"]
    if gpu_flag:
        cmd += ["--gpus", "all"]
    for p in tpl.get("ports", []):
        cmd += ["-p", p]
    for e in tpl.get("env", []):
        cmd += ["-e", e]
    for v in tpl.get("volumes", []):
        cmd += ["-v", v]
    cmd.append(tpl["image"])
    return cmd


class DockerManager:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._job: Dict[str, Any] = {
            "running": False,
            "action": "",
            "status": "Ожидание",
            "log": [],
            "error": None,
        }

    def _run(self, args: List[str], timeout: int = 20) -> subprocess.CompletedProcess:
        exe = find_docker_exe()
        if not exe:
            raise RuntimeError("Docker CLI не найден. Установите Docker Desktop (winget install Docker.DockerDesktop) или Docker Engine.")
        return subprocess.run(
            [exe] + args,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            creationflags=NO_WINDOW,
        )

    def get_state(self) -> Dict[str, Any]:
        exe = find_docker_exe()
        templates = [
            {**t, "command_preview": " ".join(build_template_command(t))}
            for t in DOCKER_AI_TEMPLATES
        ]
        with self._lock:
            job_snap = dict(self._job)
            job_snap["log"] = list(self._job.get("log", []))

        if not exe:
            return {
                "installed": False,
                "daemon_running": False,
                "version": "",
                "gpu_runtime": False,
                "containers": [],
                "images": [],
                "templates": templates,
                "job": job_snap,
                "install_hint": "Готовые 1-клик шаблоны для VoiceStudio, Kokoro TTS, ComfyUI, MusicGen, Ollama, Open WebUI и Qdrant.",
            }

        version = ""
        daemon_running = False
        gpu_runtime = False
        containers: List[Dict[str, Any]] = []
        images: List[Dict[str, Any]] = []

        try:
            vr = self._run(["version", "--format", "{{.Client.Version}}"], timeout=4)
            if vr.returncode == 0:
                version = vr.stdout.strip()
        except Exception:
            pass

        try:
            ir = self._run(["info", "--format", "{{json .Runtimes}}"], timeout=5)
            if ir.returncode == 0:
                daemon_running = True
                gpu_runtime = "nvidia" in (ir.stdout or "").lower()
        except Exception:
            daemon_running = False

        if daemon_running:
            try:
                pr = self._run(["ps", "-a", "--format", "{{json .}}"], timeout=8)
                if pr.returncode == 0:
                    for ln in pr.stdout.splitlines():
                        ln = ln.strip()
                        if not ln:
                            continue
                        try:
                            obj = json.loads(ln)
                            containers.append({
                                "id": obj.get("ID", ""),
                                "name": obj.get("Names", ""),
                                "image": obj.get("Image", ""),
                                "state": obj.get("State", ""),
                                "status": obj.get("Status", ""),
                                "ports": obj.get("Ports", ""),
                            })
                        except ValueError:
                            continue
            except Exception:
                pass

            try:
                imr = self._run(["images", "--format", "{{json .}}"], timeout=8)
                if imr.returncode == 0:
                    for ln in imr.stdout.splitlines():
                        ln = ln.strip()
                        if not ln:
                            continue
                        try:
                            obj = json.loads(ln)
                            images.append({
                                "id": obj.get("ID", ""),
                                "repo": obj.get("Repository", ""),
                                "tag": obj.get("Tag", ""),
                                "size": obj.get("Size", ""),
                            })
                        except ValueError:
                            continue
            except Exception:
                pass

        return {
            "installed": True,
            "daemon_running": daemon_running,
            "version": version,
            "gpu_runtime": gpu_runtime,
            "containers": containers,
            "images": images,
            "templates": templates,
            "job": job_snap,
            "install_hint": "" if daemon_running else "Docker установлен, но демон не запущен. Откройте Docker Desktop и нажмите «Обновить».",
        }

    def container_action(self, container_id: str, action: str) -> Dict[str, Any]:
        cid = (container_id or "").strip()
        if not cid or not SAFE_NAME_RE.match(cid):
            raise ValueError("Некорректный идентификатор контейнера")
        act = (action or "").strip().lower()
        if act not in ("start", "stop", "restart", "rm"):
            raise ValueError(f"Неизвестное действие: {action}")
        args = ["rm", "-f", cid] if act == "rm" else [act, cid]
        res = self._run(args, timeout=45)
        if res.returncode != 0:
            raise RuntimeError((res.stderr or res.stdout or f"exit={res.returncode}").strip()[:280])
        return {"ok": True, "container": cid, "action": act, "output": (res.stdout or "").strip()}

    def container_logs(self, container_id: str, tail: int = 120) -> Dict[str, Any]:
        cid = (container_id or "").strip()
        if not cid or not SAFE_NAME_RE.match(cid):
            raise ValueError("Некорректный идентификатор контейнера")
        n = max(10, min(500, int(tail)))
        res = self._run(["logs", "--tail", str(n), cid], timeout=12)
        out = ((res.stdout or "") + ("\n" + res.stderr if res.stderr else "")).strip()
        return {"ok": res.returncode == 0, "container": cid, "logs": out[:18000]}

    def _start_bg_cmd(self, action_label: str, args: List[str]) -> Dict[str, Any]:
        exe = find_docker_exe()
        if not exe:
            raise RuntimeError("Docker не установлен в системе")
        with self._lock:
            if self._job["running"]:
                raise RuntimeError("Другая операция Docker уже выполняется")
            self._job = {
                "running": True,
                "action": action_label,
                "status": f"Выполняется: {action_label}...",
                "log": [f"$ docker {' '.join(args)}"],
                "error": None,
            }

        event_bus.spawn_process("SHELL", f"DOCKER · {action_label[:16]}", action_label, "DOCKER", progress=25, proc_id="docker_bg_job")

        def worker() -> None:
            try:
                proc = subprocess.Popen(
                    [exe] + args,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    creationflags=NO_WINDOW,
                )
                if proc.stdout:
                    for raw in proc.stdout:
                        ln = raw.rstrip()
                        if not ln:
                            continue
                        with self._lock:
                            self._job["log"].append(ln)
                            self._job["log"] = self._job["log"][-80:]
                rc = proc.wait()
                ok = rc == 0
                with self._lock:
                    self._job["running"] = False
                    self._job["status"] = f"Готово: {action_label}" if ok else f"Ошибка ({rc}): {action_label}"
                    self._job["error"] = None if ok else (self._job["log"][-1] if self._job["log"] else f"exit={rc}")
                event_bus.update_process("docker_bg_job", progress=100, status="DONE" if ok else "ERROR", desc=self._job["status"])
            except Exception as exc:
                with self._lock:
                    self._job["running"] = False
                    self._job["status"] = f"Ошибка: {exc}"
                    self._job["error"] = str(exc)
                event_bus.update_process("docker_bg_job", progress=100, status="ERROR", desc=str(exc)[:120])

        threading.Thread(target=worker, daemon=True).start()
        return {"ok": True, "action": action_label}

    def pull_image(self, image: str) -> Dict[str, Any]:
        img = (image or "").strip()
        if not img or not SAFE_NAME_RE.match(img):
            raise ValueError("Некорректное имя Docker-образа")
        return self._start_bg_cmd(f"Pull {img}", ["pull", img])

    def deploy_template(self, template_id: str, use_gpu: Optional[bool] = None) -> Dict[str, Any]:
        tpl = next((t for t in DOCKER_AI_TEMPLATES if t["id"] == template_id), None)
        if not tpl:
            raise ValueError(f"Неизвестный шаблон: {template_id}")
        cmd = build_template_command(tpl, use_gpu=use_gpu)
        return self._start_bg_cmd(f"Развёртывание {tpl['title']}", cmd[1:])

    def run_custom_container(self, params: Dict[str, Any]) -> Dict[str, Any]:
        img = str(params.get("image") or "").strip()
        if not img or not SAFE_NAME_RE.match(img):
            raise ValueError("Укажите корректное имя образа")
        name = str(params.get("name") or "").strip()
        args = ["run", "-d", "--restart", "unless-stopped"]
        if name:
            if not SAFE_NAME_RE.match(name):
                raise ValueError("Некорректное имя контейнера")
            args += ["--name", name]
        if params.get("gpu"):
            args += ["--gpus", "all"]
        for p in (params.get("ports") or []):
            ps = str(p).strip()
            if ps:
                args += ["-p", ps]
        for e in (params.get("env") or []):
            es = str(e).strip()
            if es and "=" in es:
                args += ["-e", es]
        for v in (params.get("volumes") or []):
            vs = str(v).strip()
            if vs:
                args += ["-v", vs]
        args.append(img)
        return self._start_bg_cmd(f"Запуск {name or img}", args)


docker_manager = DockerManager()
