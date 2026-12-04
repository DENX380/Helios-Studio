import asyncio
import os
from contextlib import asynccontextmanager
from typing import Any, Callable, Dict, List, Optional
from urllib.parse import urlsplit

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from backend.access_policy import ACCESS_PRESETS, model_policy_key, normalize_policy, resolve_model_access_policy
from backend.agent_engine import agent_engine
from backend.auto_optimizer import auto_optimizer
from backend.big_models_engine import big_models_engine, build_llama_server_command
from backend.config import APP_DIR, RESOURCE_DIR, ensure_dirs, load_config, replace_access_policy, save_config
from backend.dataset_studio import DATASET_PRESETS, dataset_studio
from backend.docker_manager import docker_manager
from backend.eval_matrix import eval_matrix
from backend.event_bus import event_bus
from backend.hardware_advisor import hardware_advisor
from backend.imatrix_manager import imatrix_manager
from backend.lab_bridge import lab_bridge
from backend.mcp_manager import mcp_manager
from backend.media_hub import (
    MEDIA_OUT_DIR,
    delete_gallery_item,
    fetch_voice_catalog,
    generate_image,
    generate_music,
    generate_video,
    generate_voice,
    get_media_state,
    save_media_config,
)
from backend.model_topology import get_model_topology
from backend.providers import list_all_provider_models, ollama_ps, unload_ollama_model
from backend.unlearn_engine import unlearn_engine
from backend.storage import (
    create_session,
    delete_rule,
    delete_session,
    delete_skill,
    get_or_create_session,
    get_session,
    list_rules,
    list_sessions,
    list_skills,
    read_artifact,
    read_audit,
    rollback_checkpoint,
    save_rule,
    save_skill,
)
from backend.workspace_tools import get_workspace_tree, safe_workspace_path

FRONTEND_DIR = os.path.join(RESOURCE_DIR, "frontend")
LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}
folder_picker_callback: Optional[Callable[[str], Optional[str]]] = None


@asynccontextmanager
async def lifespan(_app: FastAPI):
    ensure_dirs()
    lab_bridge.ensure_loaded()
    yield
    auto_optimizer.stop()
    dataset_studio.stop_generation()
    eval_matrix.stop()
    imatrix_manager.stop()
    unlearn_engine.stop()
    big_models_engine.stop_server()
    mcp_manager.shutdown_all()


app = FastAPI(title="HELIOS Atomic AI Studio", lifespan=lifespan)


@app.middleware("http")
async def localhost_guard(request: Request, call_next):
    host = urlsplit("//" + request.headers.get("host", "")).hostname
    origin = request.headers.get("origin")
    bad_origin = origin is not None and (origin == "null" or urlsplit(origin).hostname not in LOCAL_HOSTS)
    if host not in LOCAL_HOSTS or bad_origin:
        return JSONResponse({"detail": "Access restricted to localhost"}, status_code=403)
    return await call_next(request)


os.makedirs(FRONTEND_DIR, exist_ok=True)
app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")


@app.get("/")
def serve_index():
    index_path = os.path.join(FRONTEND_DIR, "index.html")
    return FileResponse(index_path, headers={"Cache-Control": "no-cache, no-store, must-revalidate"})


@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    return Response(status_code=204)


@app.get("/api/health")
def health():
    return {"ok": True, "lab_connected": lab_bridge.ensure_loaded()}


@app.get("/api/events")
async def sse_events(request: Request):
    loop = asyncio.get_running_loop()
    queue = event_bus.subscribe(loop)

    async def gen():
        try:
            yield event_bus.format_sse({"event": "state_sync", "data": event_bus.snapshot()})
            while True:
                if await request.is_disconnected():
                    break
                try:
                    frame = await asyncio.wait_for(queue.get(), timeout=15.0)
                    yield event_bus.format_sse(frame)
                except asyncio.TimeoutError:
                    yield ": keepalive\n\n"
        finally:
            event_bus.unsubscribe(queue)

    return StreamingResponse(
        gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/api/state")
def get_atom_state():
    return event_bus.snapshot()


@app.post("/api/processes/clear")
def clear_processes():
    event_bus.clear_completed()
    return {"ok": True}


@app.get("/api/config")
def api_get_config():
    return load_config()


@app.post("/api/config")
def api_save_config(patch: Dict[str, Any]):
    updated = save_config(patch)
    event_bus.publish("config_updated", {"theme": updated.get("theme"), "mode": updated.get("mode"), "workspace": updated.get("workspace")})
    return updated


@app.get("/api/models")
def api_models():
    cfg = load_config()
    return {**list_all_provider_models(cfg), "ollama_ps": ollama_ps(cfg)}


@app.get("/api/access/policy")
def api_get_access_policy(provider: Optional[str] = None, model: Optional[str] = None):
    cfg = load_config()
    ap = cfg.get("access_policy") if isinstance(cfg.get("access_policy"), dict) else {}
    default_pol = normalize_policy(ap.get("default"))
    raw_models = ap.get("models") if isinstance(ap.get("models"), dict) else {}
    norm_models = {k: normalize_policy(v) for k, v in raw_models.items() if isinstance(v, dict)}
    active_pol = resolve_model_access_policy(cfg, provider, model)
    return {
        "presets": ACCESS_PRESETS,
        "default": default_pol,
        "models": norm_models,
        "active": active_pol,
    }


class AccessPolicyUpdateBody(BaseModel):
    scope: str = "default"
    provider: Optional[str] = None
    model: Optional[str] = None
    policy: Dict[str, Any]


@app.post("/api/access/policy")
def api_save_access_policy(body: AccessPolicyUpdateBody):
    cfg = load_config()
    ap = cfg.get("access_policy") if isinstance(cfg.get("access_policy"), dict) else {}
    default_raw = dict(ap.get("default") or {"level": "workspace_safe"})
    models_map = dict(ap.get("models") or {})
    clean_pol = normalize_policy(body.policy)
    stored = {k: clean_pol[k] for k in clean_pol if k not in ("title", "short", "icon", "risk", "source", "model_key")}
    if body.scope == "model":
        if not (body.model or "").strip():
            raise HTTPException(400, "Не указана модель для индивидуального правила")
        key = model_policy_key(body.provider or cfg.get("provider") or "ollama", body.model or "")
        models_map[key] = stored
    else:
        default_raw = stored
    updated = replace_access_policy(default_raw, models_map)
    event_bus.publish("config_updated", {"access_policy": True})
    return {
        "ok": True,
        "default": normalize_policy(updated["access_policy"]["default"]),
        "models": {k: normalize_policy(v) for k, v in updated["access_policy"]["models"].items()},
        "active": resolve_model_access_policy(updated, body.provider, body.model),
    }


@app.delete("/api/access/policy/model")
def api_delete_model_access_policy(provider: str, model: str):
    cfg = load_config()
    ap = cfg.get("access_policy") if isinstance(cfg.get("access_policy"), dict) else {}
    default_raw = dict(ap.get("default") or {"level": "workspace_safe"})
    models_map = dict(ap.get("models") or {})
    key = model_policy_key(provider, model)
    models_map.pop(key, None)
    updated = replace_access_policy(default_raw, models_map)
    event_bus.publish("config_updated", {"access_policy": True})
    return {
        "ok": True,
        "removed": key,
        "active": resolve_model_access_policy(updated, provider, model),
    }


@app.get("/api/model/topology")
def api_model_topology(provider: Optional[str] = None, model: Optional[str] = None):
    return get_model_topology(provider, model)


class UnloadBody(BaseModel):
    model: str


@app.post("/api/ollama/unload")
def api_ollama_unload(body: UnloadBody):
    ok = unload_ollama_model(body.model)
    return {"ok": ok}


@app.get("/api/workspace/tree")
def api_workspace_tree():
    cfg = load_config()
    return get_workspace_tree(cfg["workspace"])


@app.get("/api/workspace/file")
def api_workspace_file(path: str):
    cfg = load_config()
    try:
        full = safe_workspace_path(cfg["workspace"], path)
        if not os.path.isfile(full):
            raise HTTPException(404, "Файл не найден")
        with open(full, "r", encoding="utf-8", errors="replace") as handle:
            content = handle.read(120_000)
        return {"path": path, "content": content}
    except PermissionError as exc:
        raise HTTPException(403, str(exc))


@app.post("/api/workspace/pick")
def api_workspace_pick():
    cfg = load_config()
    if folder_picker_callback is None:
        return {"picked": False, "workspace": cfg["workspace"], "detail": "Нативный диалог доступен в десктоп-окне"}
    chosen = folder_picker_callback(cfg["workspace"])
    if chosen and os.path.isdir(chosen):
        updated = save_config({"workspace": chosen})
        return {"picked": True, "workspace": updated["workspace"]}
    return {"picked": False, "workspace": cfg["workspace"]}


@app.get("/api/sessions")
def api_list_sessions():
    items = list_sessions()
    if not items:
        cfg = load_config()
        create_session("Основная сессия", cfg["workspace"])
        items = list_sessions()
    return items


class SessionCreateBody(BaseModel):
    title: str = "Новая сессия"


@app.post("/api/sessions")
def api_create_session(body: SessionCreateBody):
    cfg = load_config()
    return create_session(body.title, cfg["workspace"])


@app.get("/api/sessions/{session_id}")
def api_get_session(session_id: str):
    sess = get_session(session_id)
    if not sess:
        raise HTTPException(404, "Сессия не найдена")
    return sess


@app.delete("/api/sessions/{session_id}")
def api_delete_session(session_id: str):
    if not delete_session(session_id):
        raise HTTPException(404, "Сессия не найдена")
    return {"ok": True}


class ChatRequest(BaseModel):
    session_id: Optional[str] = None
    message: str
    provider: Optional[str] = None
    model: Optional[str] = None
    mode: Optional[str] = None


@app.post("/api/chat/send")
def api_chat_send(body: ChatRequest):
    if not body.message.strip():
        raise HTTPException(400, "Пустое сообщение")
    cfg = load_config()
    sess = get_or_create_session(body.session_id, cfg["workspace"])
    try:
        return agent_engine.start_chat_turn(
            session_id=sess["id"],
            user_message=body.message.strip(),
            provider=body.provider,
            model=body.model,
            mode=body.mode,
        )
    except RuntimeError as exc:
        raise HTTPException(409, str(exc))


@app.post("/api/chat/{session_id}/cancel")
def api_chat_cancel(session_id: str):
    return {"ok": agent_engine.cancel(session_id)}


class PermissionDecision(BaseModel):
    allow: bool
    allow_session: bool = False


@app.post("/api/permissions/{perm_id}")
def api_resolve_permission(perm_id: str, body: PermissionDecision):
    ok = event_bus.resolve_permission(perm_id, body.allow, body.allow_session)
    if not ok:
        raise HTTPException(404, "Запрос разрешения уже закрыт")
    return {"ok": True}


@app.post("/api/checkpoints/{cp_id}/rollback")
def api_rollback_checkpoint(cp_id: str):
    try:
        res = rollback_checkpoint(cp_id)
        event_bus.publish("checkpoint_rolled_back", res)
        return res
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc))


@app.get("/api/artifacts/{art_id}")
def api_read_artifact(art_id: str):
    art = read_artifact(art_id)
    if not art:
        raise HTTPException(404, "Артефакт не найден")
    return art


@app.get("/api/rules")
def api_list_rules():
    return list_rules()


@app.post("/api/rules")
def api_save_rule(rule: Dict[str, Any]):
    return save_rule(rule)


@app.delete("/api/rules/{rule_id}")
def api_delete_rule(rule_id: str):
    return {"ok": delete_rule(rule_id)}


@app.get("/api/skills")
def api_list_skills():
    return list_skills()


@app.post("/api/skills")
def api_save_skill(skill: Dict[str, Any]):
    return save_skill(skill)


@app.delete("/api/skills/{skill_id}")
def api_delete_skill(skill_id: str):
    return {"ok": delete_skill(skill_id)}


@app.get("/api/audit")
def api_audit(limit: int = 120):
    return read_audit(min(500, max(10, limit)))


@app.get("/api/mcp/servers")
def api_mcp_list():
    return mcp_manager.list_servers()


@app.post("/api/mcp/servers")
def api_mcp_save(server: Dict[str, Any]):
    if not server.get("name") or not server.get("command"):
        raise HTTPException(400, "Укажите name и command")
    return mcp_manager.save_server(server)


@app.delete("/api/mcp/servers/{name}")
def api_mcp_remove(name: str):
    return mcp_manager.remove_server(name)


@app.post("/api/mcp/servers/{name}/connect")
def api_mcp_connect(name: str):
    try:
        return mcp_manager.connect(name)
    except Exception as exc:
        raise HTTPException(400, str(exc))


@app.post("/api/mcp/servers/{name}/disconnect")
def api_mcp_disconnect(name: str):
    mcp_manager.disconnect(name)
    return {"ok": True}


@app.get("/api/lab/system")
def api_lab_system():
    return lab_bridge.get_system_info()


@app.get("/api/lab/models")
def api_lab_models():
    return lab_bridge.get_local_models()


@app.get("/api/lab/agents")
def api_lab_agents():
    return lab_bridge.list_lab_agents()


@app.delete("/api/lab/agents/{agent_id}")
def api_lab_delete_agent(agent_id: str):
    try:
        return lab_bridge.delete_lab_agent(agent_id)
    except KeyError as exc:
        raise HTTPException(404, str(exc))
    except Exception as exc:
        raise HTTPException(400, str(exc))


@app.get("/api/lab/agents/{agent_id}/report")
def api_lab_get_report(agent_id: str):
    rep = lab_bridge.get_training_report(agent_id)
    if not rep:
        raise HTTPException(404, "Отчёт не найден")
    return rep


@app.post("/api/lab/agents/{agent_id}/report")
def api_lab_build_report(agent_id: str, level: str = "standard"):
    try:
        return lab_bridge.build_training_report(agent_id, level)
    except Exception as exc:
        raise HTTPException(400, str(exc))


@app.post("/api/lab/datasets/preview")
def api_lab_preview_dataset(lang: str = Form("ru"), dataset_file: UploadFile = File(...)):
    try:
        raw = dataset_file.file.read(50 * 1024 * 1024)
        return lab_bridge.preview_dataset(dataset_file.filename or "dataset.jsonl", raw, lang)
    except Exception as exc:
        raise HTTPException(400, str(exc))


@app.post("/api/lab/train")
def api_lab_train(
    name: str = Form(...),
    prompt: str = Form(...),
    base_model: str = Form(...),
    gen_model: str = Form(""),
    topic: str = Form(""),
    dataset_mode: str = Form("ai"),
    num_examples: int = Form(80),
    epochs: int = Form(3),
    max_seq_len: int = Form(512),
    lora_r: int = Form(16),
    gguf_quant: str = Form("auto"),
    lang: str = Form("ru"),
    report_level: str = Form("standard"),
    studio_dataset_id: str = Form(""),
    dataset_file: UploadFile = File(None),
):
    upload = None
    if dataset_file and dataset_file.filename:
        upload = (dataset_file.filename, dataset_file.file.read(50 * 1024 * 1024))
    elif studio_dataset_id.strip():
        try:
            upload = dataset_studio.get_jsonl_bytes(studio_dataset_id.strip())
        except Exception as exc:
            raise HTTPException(400, str(exc))
    try:
        agent = lab_bridge.start_qlora_training(
            {
                "name": name,
                "prompt": prompt,
                "base_model": base_model,
                "gen_model": gen_model,
                "topic": topic,
                "dataset_mode": dataset_mode,
                "num_examples": num_examples,
                "epochs": epochs,
                "max_seq_len": max_seq_len,
                "lora_r": lora_r,
                "gguf_quant": gguf_quant,
                "lang": lang,
                "report_level": report_level,
            },
            upload=upload,
        )
        return {"ok": True, "agent": agent}
    except Exception as exc:
        raise HTTPException(400, str(exc))


@app.get("/api/lab/train/status")
def api_lab_train_status():
    return lab_bridge.get_training_status()


@app.post("/api/lab/train/stop")
def api_lab_train_stop(clear_queue: bool = True):
    return lab_bridge.stop_training(clear_queue)


@app.get("/api/lab/mixer/adapters")
def api_lab_mixer_adapters():
    return lab_bridge.list_mixer_adapters()


@app.get("/api/lab/mixer/status")
def api_lab_mixer_status():
    return lab_bridge.get_mixer_status()


@app.post("/api/lab/mixer/merge")
def api_lab_mixer_merge(params: Dict[str, Any]):
    try:
        return lab_bridge.start_mixer_merge(params)
    except Exception as exc:
        raise HTTPException(400, str(exc))


@app.get("/api/lab/mixer/reports")
def api_lab_mixer_reports():
    return lab_bridge.list_mixer_reports()


@app.get("/api/lab/mixer/reports/{merge_id}")
def api_lab_mixer_report(merge_id: str):
    rep = lab_bridge.get_mixer_report(merge_id)
    if not rep:
        raise HTTPException(404, "Отчёт слияния не найден")
    return rep


class ArenaBody(BaseModel):
    models: List[str]
    prompts: List[str]


@app.post("/api/lab/arena")
def api_lab_arena(body: ArenaBody):
    if not body.models or not body.prompts:
        raise HTTPException(400, "Выберите модели и введите промпты")
    try:
        return lab_bridge.run_arena_compare(body.models, body.prompts)
    except Exception as exc:
        raise HTTPException(400, str(exc))


@app.get("/api/advisor/snapshot")
def api_advisor_snapshot(use_case: str = "coding"):
    return hardware_advisor.get_snapshot(use_case)


class AdvisorRunBody(BaseModel):
    use_case: str = "coding"
    mode: str = "quick"
    models: Optional[List[str]] = None


@app.post("/api/advisor/run")
def api_advisor_run(body: AdvisorRunBody):
    try:
        return hardware_advisor.start_benchmark(body.use_case, body.mode, body.models)
    except Exception as exc:
        raise HTTPException(409, str(exc))


@app.post("/api/advisor/stop")
def api_advisor_stop():
    return hardware_advisor.stop_benchmark()


class AdvisorApplyBody(BaseModel):
    model: str
    recommended_ctx: int = 4096


@app.post("/api/advisor/apply")
def api_advisor_apply(body: AdvisorApplyBody):
    return hardware_advisor.apply_optimal(body.model, body.recommended_ctx)


class PullModelBody(BaseModel):
    model: str


@app.post("/api/advisor/pull")
def api_advisor_pull(body: PullModelBody):
    try:
        return hardware_advisor.start_pull_model(body.model)
    except Exception as exc:
        raise HTTPException(400, str(exc))


@app.post("/api/advisor/pull/stop")
def api_advisor_pull_stop():
    return hardware_advisor.stop_pull()


@app.get("/api/big/state")
def api_big_state():
    return big_models_engine.get_state()


@app.post("/api/big/preview_cmd")
def api_big_preview_cmd(params: Dict[str, Any]):
    try:
        cmd, cwd, _ = build_llama_server_command(params, big_models_engine._port)
        return {"ok": True, "command": " ".join(cmd), "cwd": cwd}
    except Exception as exc:
        raise HTTPException(400, str(exc))


@app.post("/api/big/start")
def api_big_start(params: Dict[str, Any]):
    try:
        return big_models_engine.start_server(params)
    except Exception as exc:
        raise HTTPException(400, str(exc))


@app.post("/api/big/stop")
def api_big_stop():
    return big_models_engine.stop_server()


class BigChatBody(BaseModel):
    prompt: str
    fast_mode: bool = True


@app.post("/api/big/test_chat")
def api_big_test_chat(body: BigChatBody):
    try:
        return big_models_engine.test_chat(body.prompt, body.fast_mode)
    except Exception as exc:
        raise HTTPException(400, str(exc))


class BigHfDownloadBody(BaseModel):
    repo: str
    auto_launch_params: Optional[Dict[str, Any]] = None


@app.post("/api/big/hf/download")
def api_big_hf_download(body: BigHfDownloadBody):
    try:
        return big_models_engine.start_hf_download(body.repo, body.auto_launch_params)
    except Exception as exc:
        raise HTTPException(400, str(exc))


@app.post("/api/big/hf/stop")
def api_big_hf_stop():
    return big_models_engine.stop_hf_download()


@app.post("/api/big/quantize")
def api_big_quantize(params: Dict[str, Any]):
    try:
        return big_models_engine.start_quantize(params)
    except Exception as exc:
        raise HTTPException(400, str(exc))


@app.post("/api/big/quantize/stop")
def api_big_quantize_stop():
    return big_models_engine.stop_quantize()


class RpcCheckBody(BaseModel):
    nodes: List[str]


@app.post("/api/big/rpc/check")
def api_big_rpc_check(body: RpcCheckBody):
    return {"results": big_models_engine.check_rpc_nodes(body.nodes)}


class DiskOffloadBody(BaseModel):
    model_id: str
    prompt: str
    max_vram_gb: float = 4.0
    max_ram_gb: float = 12.0
    load_4bit: bool = True


@app.post("/api/big/offload/run")
def api_big_offload_run(body: DiskOffloadBody):
    try:
        return big_models_engine.start_hf_disk_offload(body.model_id, body.prompt, body.max_vram_gb, body.max_ram_gb, body.load_4bit)
    except Exception as exc:
        raise HTTPException(400, str(exc))


@app.get("/api/big/profiles")
def api_big_profiles():
    return {"profiles": big_models_engine.list_profiles()}


@app.post("/api/big/profiles/bake")
def api_big_profiles_bake(payload: Dict[str, Any]):
    try:
        return big_models_engine.bake_and_save_model(payload)
    except Exception as exc:
        raise HTTPException(400, str(exc))


@app.post("/api/big/profiles/{profile_key}/launch")
def api_big_profile_launch(profile_key: str):
    try:
        return big_models_engine.launch_profile(profile_key)
    except Exception as exc:
        raise HTTPException(400, str(exc))


@app.delete("/api/big/profiles/{profile_key}")
def api_big_profile_delete(profile_key: str, remove_ollama: bool = False, remove_bundle: bool = False):
    try:
        return big_models_engine.delete_profile(profile_key, remove_ollama=remove_ollama, remove_bundle=remove_bundle)
    except Exception as exc:
        raise HTTPException(404, str(exc))


@app.post("/api/big/profiles/{profile_key}/open_folder")
def api_big_profile_open_folder(profile_key: str):
    prof = big_models_engine.get_profile(profile_key)
    if not prof or not prof.get("bundle_dir") or not os.path.isdir(prof["bundle_dir"]):
        raise HTTPException(404, "Папка автономного пакета не найдена")
    try:
        os.startfile(prof["bundle_dir"])
        return {"ok": True, "path": prof["bundle_dir"]}
    except Exception as exc:
        raise HTTPException(500, str(exc))


class SaveChampionBody(BaseModel):
    name: str
    quant_type: str = "Q4_K_M"


@app.get("/api/optimizer/targets")
def api_optimizer_targets():
    return auto_optimizer.list_targets()


@app.get("/api/optimizer/state")
def api_optimizer_state():
    return auto_optimizer.get_state()


@app.post("/api/optimizer/start")
def api_optimizer_start(params: Dict[str, Any]):
    try:
        return auto_optimizer.start_run(params)
    except Exception as exc:
        raise HTTPException(400, str(exc))


@app.post("/api/optimizer/stop")
def api_optimizer_stop():
    return auto_optimizer.stop()


@app.post("/api/optimizer/save_champion")
def api_optimizer_save_champion(body: SaveChampionBody):
    try:
        return auto_optimizer.save_champion(body.name, body.quant_type)
    except Exception as exc:
        raise HTTPException(400, str(exc))


@app.get("/api/media/state")
def api_media_state(check: bool = True):
    return get_media_state(check_services=check)


@app.post("/api/media/config")
def api_media_config(payload: Dict[str, Any]):
    services = payload.get("services") if isinstance(payload.get("services"), dict) else payload
    return {"ok": True, "services": save_media_config(services)}


@app.get("/api/media/voices")
def api_media_voices(engine: str = "voicestudio"):
    try:
        return fetch_voice_catalog(engine)
    except Exception as exc:
        raise HTTPException(400, str(exc))


@app.post("/api/media/voice")
def api_media_voice(payload: Dict[str, Any]):
    try:
        return generate_voice(payload)
    except Exception as exc:
        raise HTTPException(400, str(exc))


@app.post("/api/media/image")
def api_media_image(payload: Dict[str, Any]):
    try:
        return generate_image(payload)
    except Exception as exc:
        raise HTTPException(400, str(exc))


@app.post("/api/media/music")
def api_media_music(payload: Dict[str, Any]):
    try:
        return generate_music(payload)
    except Exception as exc:
        raise HTTPException(400, str(exc))


@app.post("/api/media/video")
def api_media_video(payload: Dict[str, Any]):
    try:
        return generate_video(payload)
    except Exception as exc:
        raise HTTPException(400, str(exc))


@app.get("/api/media/file/{filename}")
def api_media_file(filename: str):
    clean = os.path.basename(filename)
    if not clean or clean != filename or ".." in clean:
        raise HTTPException(400, "Некорректное имя файла")
    full = os.path.realpath(os.path.join(MEDIA_OUT_DIR, clean))
    root = os.path.realpath(MEDIA_OUT_DIR)
    if os.path.commonpath([full, root]) != root or not os.path.isfile(full):
        raise HTTPException(404, "Файл не найден")
    return FileResponse(full)


@app.delete("/api/media/gallery/{item_id}")
def api_media_gallery_delete(item_id: str):
    return {"ok": delete_gallery_item(item_id)}


@app.post("/api/media/open_folder")
def api_media_open_folder():
    os.makedirs(MEDIA_OUT_DIR, exist_ok=True)
    try:
        if os.name == "nt" and hasattr(os, "startfile"):
            os.startfile(MEDIA_OUT_DIR)
        return {"ok": True, "path": MEDIA_OUT_DIR}
    except Exception as exc:
        raise HTTPException(500, str(exc))


@app.get("/api/docker/state")
def api_docker_state():
    return docker_manager.get_state()


@app.post("/api/docker/container/{cid}/{action}")
def api_docker_container_action(cid: str, action: str):
    try:
        return docker_manager.container_action(cid, action)
    except Exception as exc:
        raise HTTPException(400, str(exc))


@app.get("/api/docker/container/{cid}/logs")
def api_docker_container_logs(cid: str, tail: int = 120):
    try:
        return docker_manager.container_logs(cid, tail=tail)
    except Exception as exc:
        raise HTTPException(400, str(exc))


class DockerPullBody(BaseModel):
    image: str


@app.post("/api/docker/pull")
def api_docker_pull(body: DockerPullBody):
    try:
        return docker_manager.pull_image(body.image)
    except Exception as exc:
        raise HTTPException(400, str(exc))


class DockerDeployTemplateBody(BaseModel):
    template_id: str
    use_gpu: Optional[bool] = None


@app.post("/api/docker/deploy_template")
def api_docker_deploy_template(body: DockerDeployTemplateBody):
    try:
        return docker_manager.deploy_template(body.template_id, use_gpu=body.use_gpu)
    except Exception as exc:
        raise HTTPException(400, str(exc))


@app.post("/api/docker/run")
def api_docker_run(payload: Dict[str, Any]):
    try:
        return docker_manager.run_custom_container(payload)
    except Exception as exc:
        raise HTTPException(400, str(exc))


class DatasetCreateBody(BaseModel):
    name: str
    topic: str = ""
    system_prompt: str = ""


class DatasetItemBody(BaseModel):
    instruction: str
    response: str
    item_id: Optional[str] = None


@app.get("/api/datasets")
def api_datasets_list():
    return {
        "datasets": dataset_studio.list_datasets(),
        "presets": DATASET_PRESETS,
        "generation": dataset_studio.get_gen_state(),
    }


@app.post("/api/datasets")
def api_datasets_create(body: DatasetCreateBody):
    return dataset_studio.create_dataset(body.name, body.topic, body.system_prompt)


@app.get("/api/datasets/{ds_id}")
def api_datasets_get(ds_id: str):
    ds = dataset_studio.get_dataset(ds_id)
    if not ds:
        raise HTTPException(404, "Датасет не найден")
    return ds


@app.delete("/api/datasets/{ds_id}")
def api_datasets_delete(ds_id: str):
    return {"ok": dataset_studio.delete_dataset(ds_id)}


@app.post("/api/datasets/{ds_id}/items")
def api_datasets_save_item(ds_id: str, body: DatasetItemBody):
    try:
        return dataset_studio.add_or_update_item(ds_id, body.instruction, body.response, body.item_id)
    except Exception as exc:
        raise HTTPException(400, str(exc))


@app.delete("/api/datasets/{ds_id}/items/{item_id}")
def api_datasets_delete_item(ds_id: str, item_id: str):
    try:
        return dataset_studio.delete_item(ds_id, item_id)
    except Exception as exc:
        raise HTTPException(400, str(exc))


@app.post("/api/datasets/{ds_id}/clean")
def api_datasets_clean(ds_id: str):
    try:
        return dataset_studio.clean_dataset(ds_id)
    except Exception as exc:
        raise HTTPException(400, str(exc))


@app.post("/api/datasets/{ds_id}/import_chats")
def api_datasets_import_chats(ds_id: str):
    try:
        return dataset_studio.import_from_chats(ds_id)
    except Exception as exc:
        raise HTTPException(400, str(exc))


@app.post("/api/datasets/{ds_id}/import_file")
def api_datasets_import_file(ds_id: str, file: UploadFile = File(...)):
    try:
        raw = file.file.read(30 * 1024 * 1024)
        return dataset_studio.import_raw_file(ds_id, file.filename or "dataset.jsonl", raw)
    except Exception as exc:
        raise HTTPException(400, str(exc))


@app.get("/api/datasets/{ds_id}/download")
def api_datasets_download(ds_id: str):
    try:
        fname, raw = dataset_studio.get_jsonl_bytes(ds_id)
        return Response(
            content=raw,
            media_type="application/jsonl; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{fname}"'},
        )
    except Exception as exc:
        raise HTTPException(404, str(exc))


@app.post("/api/datasets/generate")
def api_datasets_generate(payload: Dict[str, Any]):
    try:
        return dataset_studio.start_synthetic_generation(payload)
    except Exception as exc:
        raise HTTPException(400, str(exc))


@app.post("/api/datasets/generate/stop")
def api_datasets_generate_stop():
    return dataset_studio.stop_generation()


@app.get("/api/datasets/generate/state")
def api_datasets_generate_state():
    return dataset_studio.get_gen_state()


@app.get("/api/eval/state")
def api_eval_state():
    return eval_matrix.get_state()


@app.post("/api/eval/start")
def api_eval_start(payload: Dict[str, Any]):
    try:
        return eval_matrix.start_run(payload)
    except Exception as exc:
        raise HTTPException(400, str(exc))


@app.post("/api/eval/stop")
def api_eval_stop():
    return eval_matrix.stop()


@app.get("/api/big/imatrix/state")
def api_big_imatrix_state():
    return imatrix_manager.get_state()


@app.post("/api/big/imatrix/download_tool")
def api_big_imatrix_download_tool(payload: Optional[Dict[str, Any]] = None):
    try:
        prefer_gpu = bool((payload or {}).get("prefer_gpu", True))
        return imatrix_manager.start_download_tool(prefer_gpu=prefer_gpu)
    except Exception as exc:
        raise HTTPException(400, str(exc))


@app.post("/api/big/imatrix/start")
def api_big_imatrix_start(payload: Dict[str, Any]):
    try:
        return imatrix_manager.start_generation(payload)
    except Exception as exc:
        raise HTTPException(400, str(exc))


@app.post("/api/big/imatrix/stop")
def api_big_imatrix_stop():
    return imatrix_manager.stop()


@app.delete("/api/big/imatrix/{filename}")
def api_big_imatrix_delete(filename: str):
    try:
        return {"ok": imatrix_manager.delete_file(filename)}
    except Exception as exc:
        raise HTTPException(400, str(exc))


class UnlearnExportBody(BaseModel):
    output_dir: str
    ollama_name: str
    quant_type: str = "Q4_K_M"
    run_id: str = ""


@app.get("/api/unlearn/state")
def api_unlearn_state():
    return unlearn_engine.get_state()


@app.post("/api/unlearn/start")
def api_unlearn_start(payload: Dict[str, Any]):
    try:
        return unlearn_engine.start_run(payload)
    except Exception as exc:
        raise HTTPException(400, str(exc))


@app.post("/api/unlearn/stop")
def api_unlearn_stop():
    return unlearn_engine.stop()


@app.post("/api/unlearn/export_ollama")
def api_unlearn_export_ollama(body: UnlearnExportBody):
    try:
        return unlearn_engine.export_to_ollama(body.output_dir, body.ollama_name, body.quant_type, body.run_id)
    except Exception as exc:
        raise HTTPException(400, str(exc))


@app.delete("/api/unlearn/history/{run_id}")
def api_unlearn_delete(run_id: str):
    return {"ok": unlearn_engine.delete_model(run_id)}


if __name__ == "__main__":
    port = int(os.environ.get("HELIOS_PORT", "8742"))
    uvicorn.run(app, host="127.0.0.1", port=port)
