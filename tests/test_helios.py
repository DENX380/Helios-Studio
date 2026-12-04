import http.server
import os
import socketserver
import sys
import tempfile
import threading
import time
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from fastapi.testclient import TestClient

import server
from backend.event_bus import event_bus
from backend.hardware_advisor import build_recommendations
from backend.providers import CancelToken, stream_chat
from backend.storage import create_session, delete_session, rollback_checkpoint
from backend.workspace_tools import execute_tool


class HeliosStudioTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.client = TestClient(server.app, base_url="http://127.0.0.1")

    def test_localhost_guard_blocks_foreign_host(self) -> None:
        foreign = TestClient(server.app, base_url="http://evil.example")
        r = foreign.get("/api/health")
        self.assertEqual(r.status_code, 403)

    def test_health_and_static_assets(self) -> None:
        r = self.client.get("/api/health")
        self.assertEqual(r.status_code, 200)
        self.assertTrue(r.json()["ok"])
        self.assertTrue(r.json()["lab_connected"])
        for asset in ("/", "/static/styles.css", "/static/atom_engine.js", "/static/app.js", "/static/lab_ui.js"):
            resp = self.client.get(asset)
            self.assertEqual(resp.status_code, 200, asset)

    def test_workspace_tools_and_time_travel_rollback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_ws:
            sess = create_session("Test Session", tmp_ws)
            try:
                w = execute_tool("write_file", {"path": "hello.py", "content": "x = 1\n"}, tmp_ws, sess["id"], "BUILD")
                self.assertTrue(w["ok"])
                cp_write = w["checkpoint"]["id"]

                e = execute_tool(
                    "edit_file",
                    {"path": "hello.py", "target": "x = 1", "replacement": "x = 42"},
                    tmp_ws,
                    sess["id"],
                    "BUILD",
                )
                self.assertTrue(e["ok"])
                cp_edit = e["checkpoint"]["id"]
                self.assertIn("+x = 42", e["checkpoint"]["diff"])

                rd = execute_tool("read_file", {"path": "hello.py"}, tmp_ws, sess["id"], "BUILD")
                self.assertTrue(rd["ok"])
                self.assertIn("x = 42", rd["output"])

                gr = execute_tool("grep_search", {"query": "42"}, tmp_ws, sess["id"], "BUILD")
                self.assertTrue(gr["ok"])
                self.assertIn("hello.py", gr["output"])

                rb = rollback_checkpoint(cp_edit)
                self.assertTrue(rb["ok"])
                with open(os.path.join(tmp_ws, "hello.py"), "r", encoding="utf-8") as fh:
                    self.assertEqual(fh.read(), "x = 1\n")

                rb2 = rollback_checkpoint(cp_write)
                self.assertTrue(rb2["ok"])
                self.assertFalse(os.path.exists(os.path.join(tmp_ws, "hello.py")))
            finally:
                delete_session(sess["id"])

    def test_plan_mode_blocks_writes_and_blacklist_blocks_shell(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_ws:
            sess = create_session("Safety Session", tmp_ws)
            try:
                blocked = execute_tool("write_file", {"path": "a.txt", "content": "hi"}, tmp_ws, sess["id"], "PLAN")
                self.assertFalse(blocked["ok"])
                bl_shell = execute_tool("run_command", {"command": "shutdown /s /t 0"}, tmp_ws, sess["id"], "OVERDRIVE")
                self.assertFalse(bl_shell["ok"])
            finally:
                delete_session(sess["id"])

    def test_permission_gate_roundtrip(self) -> None:
        proc = event_bus.spawn_process("SHELL", "SHELL · test", "Test permission")
        decision_box = {}

        def waiter() -> None:
            decision_box["allowed"] = event_bus.request_permission("sess_perm", proc["id"], "run_command", "test", "allow?", "echo hi", timeout=5.0)

        t = threading.Thread(target=waiter)
        t.start()
        time.sleep(0.15)
        pending = event_bus.pending_permissions()
        self.assertTrue(len(pending) >= 1)
        ok = event_bus.resolve_permission(pending[0]["id"], allow=True, allow_session=False)
        self.assertTrue(ok)
        t.join(timeout=3.0)
        self.assertTrue(decision_box.get("allowed"))

    def test_lab_bridge_endpoints(self) -> None:
        sys_resp = self.client.get("/api/lab/system")
        self.assertEqual(sys_resp.status_code, 200)
        sys_data = sys_resp.json()
        self.assertTrue(sys_data["lab_connected"])
        self.assertIsNotNone(sys_data["libs"].get("torch"))

        mod_resp = self.client.get("/api/lab/models")
        self.assertEqual(mod_resp.status_code, 200)
        self.assertIn("ollama", mod_resp.json())

        ad_resp = self.client.get("/api/lab/mixer/adapters")
        self.assertEqual(ad_resp.status_code, 200)
        self.assertIsInstance(ad_resp.json(), list)

        ag_resp = self.client.get("/api/lab/agents")
        self.assertEqual(ag_resp.status_code, 200)
        self.assertIsInstance(ag_resp.json(), list)

    def test_instant_cancel_aborts_blocked_http_stream_and_permissions(self) -> None:
        release = threading.Event()

        class SlowHandler(http.server.BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                self.send_response(200)
                self.send_header("Content-Type", "application/x-ndjson")
                self.end_headers()
                self.wfile.write(b'{"message":{"content":"part1"},"done":false}\n')
                self.wfile.flush()
                release.wait(timeout=15.0)

            def log_message(self, format: str, *args) -> None:
                pass

        httpd = socketserver.TCPServer(("127.0.0.1", 0), SlowHandler)
        port = httpd.server_address[1]
        t_srv = threading.Thread(target=httpd.serve_forever, daemon=True)
        t_srv.start()

        token = CancelToken()
        cfg = {"providers": {"ollama": {"base_url": f"http://127.0.0.1:{port}"}}}
        result_box = {}
        t0 = time.time()

        def run_req() -> None:
            result_box["res"] = stream_chat("ollama", "mock", [{"role": "user", "content": "hi"}], cancel_token=token, cfg=cfg)

        t_req = threading.Thread(target=run_req)
        t_req.start()
        time.sleep(0.25)
        token.cancel()
        t_req.join(timeout=2.5)
        elapsed = time.time() - t0
        release.set()
        httpd.shutdown()
        httpd.server_close()

        self.assertFalse(t_req.is_alive())
        self.assertLess(elapsed, 2.0)
        self.assertTrue(result_box["res"]["cancelled"])

        proc = event_bus.spawn_process("SHELL", "SHELL · cancel", "Cancel permission test")
        perm_box = {}

        def wait_perm() -> None:
            perm_box["allowed"] = event_bus.request_permission("sess_cancel_p", proc["id"], "run_command", "t", "d", "echo 1", timeout=15.0)

        t_perm = threading.Thread(target=wait_perm)
        t_perm.start()
        time.sleep(0.15)
        event_bus.cancel_session_permissions("sess_cancel_p")
        t_perm.join(timeout=2.0)
        self.assertFalse(t_perm.is_alive())
        self.assertFalse(perm_box.get("allowed"))

    def test_hardware_advisor_snapshot_and_dynamic_recommendations(self) -> None:
        resp = self.client.get("/api/advisor/snapshot?use_case=coding")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertIn("hardware", data)
        self.assertTrue(len(data["recommendations"]) >= 6)

        hw_8gb = {"gpu": {"vram_total_gb": 8.0}, "ram": {"total_gb": 32.0}, "disk_free_gb": 100.0}
        rec_8gb = build_recommendations(hw_8gb, "coding")
        self.assertEqual(rec_8gb[0]["fit"], "IDEAL_VRAM")
        self.assertLessEqual(rec_8gb[0]["size_gb"], 6.0)

        hw_24gb = {"gpu": {"vram_total_gb": 24.0}, "ram": {"total_gb": 64.0}, "disk_free_gb": 200.0}
        rec_24gb = build_recommendations(hw_24gb, "coding")
        self.assertGreaterEqual(rec_24gb[0]["params_b"], 14.0)

        hw_cpu = {"gpu": None, "ram": {"total_gb": 16.0}, "disk_free_gb": 80.0}
        rec_cpu = build_recommendations(hw_cpu, "fast")
        self.assertLessEqual(rec_cpu[0]["params_b"], 4.0)

    def test_big_models_engine_state_and_all_methods_command(self) -> None:
        st = self.client.get("/api/big/state")
        self.assertEqual(st.status_code, 200)
        data = st.json()
        self.assertIsNotNone(data["binaries"]["llama_server"])
        self.assertIsNotNone(data["binaries"]["llama_quantize"])
        self.assertGreaterEqual(len(data["presets"]), 6)
        self.assertIn("balanced_auto", data["presets"])
        self.assertGreaterEqual(len(data["hf_catalog"]), 4)
        for g in data["ggufs"]:
            self.assertIn("fit_badge", g)

        cmd_resp = self.client.post(
            "/api/big/preview_cmd",
            json={
                "hf_repo": "unsloth/Qwen3-30B-A3B-GGUF:IQ4_XS",
                "backend": "vulkan",
                "ngl": 99,
                "cpu_moe": True,
                "flash_attn": "on",
                "kv_k": "q4_0",
                "kv_v": "q4_0",
                "ctx_size": 8192,
                "load_mode": "dio",
                "spec_type": "ngram-simple",
                "spec_draft_n_max": 6,
                "rpc_nodes": ["192.168.1.20:50052"],
            },
        )
        self.assertEqual(cmd_resp.status_code, 200)
        cmd = cmd_resp.json()["command"]
        for flag in ("-m ", "--cpu-moe", "--flash-attn on", "-ctk q4_0", "-ctv q4_0", "--load-mode dio", "--spec-type ngram-simple", "--rpc 192.168.1.20:50052"):
            self.assertIn(flag, cmd)

        rpc_resp = self.client.post("/api/big/rpc/check", json={"nodes": ["127.0.0.1:59999"]})
        self.assertEqual(rpc_resp.status_code, 200)
        self.assertEqual(len(rpc_resp.json()["results"]), 1)

    def test_bake_and_save_model_profile_bundle_and_cleanup(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            fake_gguf = os.path.join(tmp_dir, "dummy_test.gguf")
            with open(fake_gguf, "wb") as fh:
                fh.write(b"GGUF" + b"\x00" * 1024)

            resp = self.client.post(
                "/api/big/profiles/bake",
                json={
                    "name": "Тест Сборка 16K",
                    "notes": "Юнит-тест вшитой модели",
                    "system_prompt": "Ты строгий Python архитектор.",
                    "temperature": 0.25,
                    "preset": "kv_compressed",
                    "save_profile": True,
                    "bake_ollama": False,
                    "export_bundle": True,
                    "params": {
                        "model_path": fake_gguf,
                        "model_label": "dummy_test.gguf",
                        "backend": "vulkan",
                        "ngl": 24,
                        "fit": "on",
                        "cpu_moe": True,
                        "flash_attn": "on",
                        "kv_k": "q4_0",
                        "kv_v": "q4_0",
                        "ctx_size": 16384,
                        "load_mode": "mmap",
                        "spec_type": "ngram-simple",
                        "spec_draft_n_max": 6,
                    },
                },
            )
            self.assertEqual(resp.status_code, 200, resp.text)
            body = resp.json()
            prof = body["profile"]
            slug = prof["slug"]
            self.assertTrue(os.path.isfile(prof["bat_path"]))
            self.assertTrue(os.path.isfile(prof["modelfile_path"]))
            self.assertTrue(os.path.isfile(prof["manifest_path"]))
            self.assertIn("PARAMETER num_ctx 16384", body["modelfile"])
            self.assertIn("PARAMETER num_gpu 24", body["modelfile"])
            self.assertIn("SYSTEM", body["modelfile"])

            with open(prof["bat_path"], "r", encoding="utf-8") as fh:
                bat_txt = fh.read()
            self.assertIn("--cpu-moe", bat_txt)
            self.assertIn("-ctk q4_0", bat_txt)
            self.assertIn("--spec-type ngram-simple", bat_txt)

            models_resp = self.client.get("/api/models")
            self.assertEqual(models_resp.status_code, 200)
            self.assertIn(slug, models_resp.json()["llama_engine"])

            del_resp = self.client.delete(f"/api/big/profiles/{prof['id']}?remove_bundle=true")
            self.assertEqual(del_resp.status_code, 200)
            self.assertFalse(os.path.exists(prof["bundle_dir"]))

    def test_model_topology_and_neural_pulse_snapshot(self) -> None:
        r = self.client.get("/api/model/topology?provider=ollama&model=qwen3:8b")
        self.assertEqual(r.status_code, 200)
        topo = r.json()
        self.assertGreaterEqual(topo["n_layers"], 8)
        self.assertGreaterEqual(len(topo["columns"]), 4)
        self.assertEqual(topo["columns"][0]["kind"], "EMBED")
        self.assertEqual(topo["columns"][-1]["kind"], "OUTPUT")

        event_bus.set_neural_state("DECODE", "Активация весов", provider="ollama", model="qwen3:8b", tps=18.5, tokens=42)
        snap = event_bus.snapshot()
        self.assertEqual(snap["neural"]["stage"], "DECODE")
        self.assertEqual(snap["neural"]["tps"], 18.5)
        event_bus.set_neural_state("IDLE", "Ожидание")

    def test_auto_optimizer_targets_exam_sandbox_and_scoring(self) -> None:
        from backend.auto_optimizer import FALLBACK_PYTHON_TASKS, auto_optimizer, extract_json_object, run_python_assert_test

        t_resp = self.client.get("/api/optimizer/targets")
        self.assertEqual(t_resp.status_code, 200)
        tdata = t_resp.json()
        self.assertIn("conductors", tdata)
        self.assertIn("targets", tdata)
        self.assertGreaterEqual(len(tdata["presets"]), 4)
        self.assertTrue(tdata["capabilities"]["hf_worker_ready"])

        s_resp = self.client.get("/api/optimizer/state")
        self.assertEqual(s_resp.status_code, 200)
        self.assertEqual(s_resp.json()["status"], "idle")

        for task in FALLBACK_PYTHON_TASKS:
            res = run_python_assert_test(task["reference_answer"], task["test_code"], timeout=4.0)
            self.assertTrue(res["passed"], f"Task {task['id']} failed: {res}")
            self.assertEqual(res["score"], 100)

        bad = run_python_assert_test("```python\ndef flatten(items): return []\n```", FALLBACK_PYTHON_TASKS[0]["test_code"], timeout=3.0)
        self.assertFalse(bad["passed"])
        self.assertEqual(bad["score"], 0)

        obj = extract_json_object("<think>reasoning</think>\n```json\n{\"action\": \"svd_laser\", \"rank_ratio\": 0.8}\n```")
        self.assertEqual(obj["action"], "svd_laser")

        base = {"exam_score": 80.0, "size_gb": 3.0, "avg_tps": 20.0, "composite": 80.0}
        noise_same = {"exam_score": 80.0, "size_gb": 3.0, "avg_tps": 20.2}
        noise_same["composite"] = auto_optimizer._composite_score(noise_same, base, priority="quality")
        self.assertFalse(auto_optimizer._is_champion_better(noise_same, base, priority="quality"))

        higher_q = {"exam_score": 100.0, "size_gb": 3.0, "avg_tps": 19.5}
        higher_q["composite"] = auto_optimizer._composite_score(higher_q, base, priority="quality")
        self.assertTrue(auto_optimizer._is_champion_better(higher_q, base, priority="quality"))

        dropped_q = auto_optimizer._composite_score({"exam_score": 0.0, "size_gb": 2.0, "avg_tps": 30.0}, base, priority="speed")
        self.assertGreaterEqual(dropped_q, 0.0)

        from backend.big_models_engine import build_ollama_modelfile
        mf = build_ollama_modelfile(
            "qwen3:8b",
            {"ctx_size": 4096, "backend": "vulkan", "ngl": 99},
            system_prompt="Strict Python",
            temperature=0.05,
            sampling={"top_p": 0.85, "min_p": 0.05, "repeat_penalty": 1.05},
        )
        self.assertIn("PARAMETER top_p 0.85", mf)
        self.assertIn("PARAMETER min_p 0.05", mf)
        self.assertIn("PARAMETER repeat_penalty 1.05", mf)

    def test_model_access_policies_from_chat_only_to_full_pc(self) -> None:
        from backend.access_policy import normalize_policy
        from backend.agent_engine import agent_engine
        from backend.config import load_config
        from backend.workspace_tools import execute_tool

        with tempfile.TemporaryDirectory() as ws_dir, tempfile.TemporaryDirectory() as outside_dir:
            inside_file = os.path.join(ws_dir, "hello.txt")
            outside_file = os.path.join(outside_dir, "secret.txt")
            with open(inside_file, "w", encoding="utf-8") as fh:
                fh.write("inside_ok\n")
            with open(outside_file, "w", encoding="utf-8") as fh:
                fh.write("outside_ok\n")

            chat_pol = normalize_policy({"level": "chat_only"})
            r_chat = execute_tool("read_file", {"path": "hello.txt"}, ws_dir, "s_acc", "BUILD", access_policy=chat_pol)
            self.assertFalse(r_chat["ok"])
            r_web = execute_tool("web_search", {"query": "python"}, ws_dir, "s_acc", "BUILD", access_policy=chat_pol)
            self.assertFalse(r_web["ok"])
            sp_chat = agent_engine._build_system_prompt(load_config(), ws_dir, "BUILD", policy=chat_pol)
            self.assertNotIn("<tool>{", sp_chat)

            ro_pol = normalize_policy({"level": "read_project"})
            r_ro_read = execute_tool("read_file", {"path": "hello.txt"}, ws_dir, "s_acc", "BUILD", access_policy=ro_pol)
            self.assertTrue(r_ro_read["ok"])
            r_ro_write = execute_tool("write_file", {"path": "new.txt", "content": "x"}, ws_dir, "s_acc", "BUILD", access_policy=ro_pol)
            self.assertFalse(r_ro_write["ok"])
            r_ro_out = execute_tool("read_file", {"path": outside_file}, ws_dir, "s_acc", "BUILD", access_policy=ro_pol)
            self.assertFalse(r_ro_out["ok"])

            full_pol = normalize_policy({"level": "full_pc"})
            r_full_read = execute_tool("read_file", {"path": outside_file}, ws_dir, "s_acc", "BUILD", access_policy=full_pol)
            self.assertTrue(r_full_read["ok"])
            self.assertIn("outside_ok", r_full_read["output"])
            out_created = os.path.join(outside_dir, "created_by_ai.txt")
            r_full_write = execute_tool("write_file", {"path": out_created, "content": "pc_write_ok"}, ws_dir, "s_acc", "BUILD", access_policy=full_pol)
            self.assertTrue(r_full_write["ok"])
            self.assertTrue(os.path.isfile(out_created))
            r_sys = execute_tool("system_info", {}, ws_dir, "s_acc", "BUILD", access_policy=full_pol)
            self.assertTrue(r_sys["ok"])
            self.assertIn("RAM:", r_sys["output"])

        g1 = self.client.get("/api/access/policy?provider=ollama&model=test-chat-model")
        self.assertEqual(g1.status_code, 200)
        self.assertEqual(len(g1.json()["presets"]), 5)

        p1 = self.client.post(
            "/api/access/policy",
            json={"scope": "model", "provider": "ollama", "model": "test-chat-model", "policy": {"level": "chat_only"}},
        )
        self.assertEqual(p1.status_code, 200)
        self.assertEqual(p1.json()["active"]["level"], "chat_only")
        self.assertEqual(p1.json()["active"]["source"], "model")

        d1 = self.client.delete("/api/access/policy/model?provider=ollama&model=test-chat-model")
        self.assertEqual(d1.status_code, 200)
        self.assertEqual(d1.json()["active"]["source"], "default")

    def test_media_hub_and_docker_endpoints_and_permissions(self) -> None:
        from backend.access_policy import build_dynamic_tool_schema, is_tool_allowed, normalize_policy
        from backend.agent_engine import AgentEngine
        from backend.docker_manager import DOCKER_AI_TEMPLATES, build_template_command
        from backend.workspace_tools import execute_tool

        ms = self.client.get("/api/media/state?check=false")
        self.assertEqual(ms.status_code, 200)
        svcs = ms.json()["services"]
        for key in ("voicestudio", "kokoro_tts", "free_tts", "system_tts", "music_server", "helios_synth", "comfyui", "sd_webui", "fooocus", "video_server", "pollinations"):
            self.assertIn(key, svcs)
        self.assertEqual(svcs["voicestudio"]["url"], "http://127.0.0.1:3900")
        self.assertTrue(svcs["free_tts"]["online"])
        self.assertTrue(svcs["system_tts"]["online"])
        self.assertTrue(svcs["helios_synth"]["online"])
        self.assertTrue(svcs["pollinations"]["online"])

        m_gen = self.client.post("/api/media/music", json={"prompt": "lofi chill 85 bpm", "engine": "helios_synth", "duration": 3})
        self.assertEqual(m_gen.status_code, 200, m_gen.text)
        m_item = m_gen.json()["item"]
        f_resp = self.client.get(m_item["url"])
        self.assertEqual(f_resp.status_code, 200)
        self.assertTrue(f_resp.content.startswith(b"RIFF"))
        self.client.delete(f"/api/media/gallery/{m_item['id']}")

        v_gen = self.client.post("/api/media/voice", json={"text": "Тест озвучки", "engine": "system_tts"})
        self.assertEqual(v_gen.status_code, 200, v_gen.text)
        v_item = v_gen.json()["item"]
        self.assertGreater(v_item["size_kb"], 1.0)
        self.client.delete(f"/api/media/gallery/{v_item['id']}")

        parsed_qwen = AgentEngine._parse_tool_call('<tool_call>{"name": "generate_voice", "arguments": {"text": "hi", "engine": "auto"}}</tool_call>')
        self.assertIsNotNone(parsed_qwen)
        self.assertEqual(parsed_qwen["tool"], "generate_voice")
        self.assertEqual(parsed_qwen["args"]["text"], "hi")

        orig_url = svcs["voicestudio"]["url"]
        upd = self.client.post("/api/media/config", json={"services": {"voicestudio": {"url": "http://127.0.0.1:3901"}}})
        self.assertEqual(upd.status_code, 200)
        self.assertEqual(upd.json()["services"]["voicestudio"]["url"], "http://127.0.0.1:3901")
        self.client.post("/api/media/config", json={"services": {"voicestudio": {"url": orig_url}}})

        vcat = self.client.get("/api/media/voices?engine=voicestudio")
        self.assertEqual(vcat.status_code, 200)
        self.assertGreaterEqual(len(vcat.json()["voices"]), 1)

        bad_file = self.client.get("/api/media/file/nonexistent_test.wav")
        self.assertEqual(bad_file.status_code, 404)

        ds = self.client.get("/api/docker/state")
        self.assertEqual(ds.status_code, 200)
        ddata = ds.json()
        self.assertGreaterEqual(len(ddata["templates"]), 7)
        vs_tpl = next(t for t in DOCKER_AI_TEMPLATES if t["id"] == "voicestudio")
        cmd_gpu = build_template_command(vs_tpl, use_gpu=True)
        cmd_cpu = build_template_command(vs_tpl, use_gpu=False)
        self.assertIn("--gpus", cmd_gpu)
        self.assertNotIn("--gpus", cmd_cpu)
        self.assertIn("127.0.0.1:3900:3900", cmd_gpu)

        chat_pol = normalize_policy({"level": "chat_only"})
        ok_voice, _ = is_tool_allowed("generate_voice", chat_pol)
        ok_minfo, _ = is_tool_allowed("media_info", chat_pol)
        ok_docker, _ = is_tool_allowed("docker_action", chat_pol)
        self.assertFalse(ok_voice)
        self.assertFalse(ok_minfo)
        self.assertFalse(ok_docker)

        ws_pol = normalize_policy({"level": "workspace_safe"})
        self.assertTrue(is_tool_allowed("media_info", ws_pol)[0])
        self.assertTrue(is_tool_allowed("generate_voice", ws_pol)[0])
        self.assertTrue(is_tool_allowed("generate_image", ws_pol)[0])
        self.assertTrue(is_tool_allowed("docker_action", ws_pol)[0])
        schema = build_dynamic_tool_schema(ws_pol)
        self.assertIn("media_info", schema)
        self.assertIn("generate_voice", schema)
        self.assertIn("deploy_template", schema)

        with tempfile.TemporaryDirectory() as ws_dir:
            res = execute_tool("docker_action", {"action": "status"}, ws_dir, "s_dk", "BUILD", access_policy=ws_pol)
            self.assertTrue(res["ok"])
            self.assertIn("Docker", res["output"])

            tpls = execute_tool("docker_action", {"action": "templates"}, ws_dir, "s_dk", "BUILD", access_policy=ws_pol)
            self.assertTrue(tpls["ok"])
            self.assertIn("voicestudio", tpls["output"])
            self.assertIn("comfyui", tpls["output"])

            plan_block = execute_tool("docker_action", {"action": "deploy_template", "target": "voicestudio"}, ws_dir, "s_dk", "PLAN", access_policy=ws_pol)
            self.assertFalse(plan_block["ok"])
            self.assertIn("PLAN", plan_block["output"])

            mv = execute_tool("media_info", {"action": "voices", "engine": "voicestudio"}, ws_dir, "s_dk", "BUILD", access_policy=ws_pol)
            self.assertTrue(mv["ok"])
            self.assertIn("alloy", mv["output"])

    def test_dataset_studio_eval_matrix_and_imatrix(self) -> None:
        from backend.eval_matrix import (
            LOGIC_RU_TASKS,
            TOOL_JSON_TASKS,
            build_markdown_report,
            build_needle_haystack_prompt,
            evaluate_logic_answer,
            evaluate_needle_answer,
            evaluate_tool_json_answer,
        )
        from backend.imatrix_manager import _build_corpus_text

        cr = self.client.post("/api/datasets", json={"name": "Юнит Датасет", "topic": "Python", "system_prompt": "Ты кодер."})
        self.assertEqual(cr.status_code, 200)
        ds_id = cr.json()["id"]
        try:
            self.client.post(f"/api/datasets/{ds_id}/items", json={"instruction": "Что такое декоратор?", "response": "Декоратор в Python — это функция-обёртка, расширяющая поведение другой функции."})
            self.client.post(f"/api/datasets/{ds_id}/items", json={"instruction": "Как работает генератор?", "response": "Генератор использует yield и лениво отдаёт элементы по одному, экономя оперативную память."})
            self.client.post(f"/api/datasets/{ds_id}/items", json={"instruction": "Что такое декоратор?", "response": "Дубликат ответа достаточно длинный для теста."})
            self.client.post(f"/api/datasets/{ds_id}/items", json={"instruction": "Плохой вопрос", "response": "Как ИИ-модель я не могу ответить на этот вопрос."})
            cl = self.client.post(f"/api/datasets/{ds_id}/clean")
            self.assertEqual(cl.status_code, 200)
            self.assertEqual(cl.json()["removed"], 2)
            self.assertEqual(cl.json()["kept"], 2)

            dl = self.client.get(f"/api/datasets/{ds_id}/download")
            self.assertEqual(dl.status_code, 200)
            self.assertIn("декоратор", dl.text)

            calib_ds = _build_corpus_text(f"dataset:{ds_id}")
            self.assertGreaterEqual(len(calib_ds), 20000)
        finally:
            self.client.delete(f"/api/datasets/{ds_id}")

        ev_st = self.client.get("/api/eval/state")
        self.assertEqual(ev_st.status_code, 200)
        self.assertEqual(len(ev_st.json()["suites_meta"]), 4)

        ok_j, sc_j, _ = evaluate_tool_json_answer('{"host": "alpha-04", "port": 8080, "workers": 3}', TOOL_JSON_TASKS[0])
        self.assertTrue(ok_j)
        self.assertEqual(sc_j, 100)
        ok_t, sc_t, _ = evaluate_tool_json_answer('<tool>{"tool": "read_file", "args": {"path": "server.py"}}</tool>', TOOL_JSON_TASKS[1])
        self.assertTrue(ok_t)
        self.assertEqual(sc_t, 100)
        ok_l, sc_l, _ = evaluate_logic_answer("Ответ: через 3 часа.", LOGIC_RU_TASKS[0])
        self.assertTrue(ok_l)
        self.assertEqual(sc_l, 100)

        nprompt, ncodes = build_needle_haystack_prompt(1800)
        self.assertEqual(len(ncodes), 3)
        for c in ncodes:
            self.assertIn(c, nprompt)
        ok_n, sc_n, _ = evaluate_needle_answer(f"Коды: {ncodes[0]}, {ncodes[1]} и {ncodes[2]}", ncodes)
        self.assertTrue(ok_n)
        self.assertEqual(sc_n, 100)

        md = build_markdown_report({"id": "eval_test", "needle_tokens": 2500, "leaderboard": [{"provider": "ollama", "model": "qwen3:8b", "overall_score": 92, "categories": {"python": 100, "tools": 100, "logic": 75, "needle": 100}, "avg_tps": 28.4, "size_gb": 5.2}]})
        self.assertIn("qwen3:8b", md)
        self.assertIn("92%", md)

        imx_st = self.client.get("/api/big/imatrix/state")
        self.assertEqual(imx_st.status_code, 200)
        self.assertGreaterEqual(len(imx_st.json()["corpora"]), 3)
        for cid in ("ru_code_balanced", "python_code", "russian_pro"):
            self.assertGreaterEqual(len(_build_corpus_text(cid)), 25000)

    def test_selective_unlearning_endpoints_and_helpers(self) -> None:
        from backend.unlearn_engine import parse_probes_text

        st = self.client.get("/api/unlearn/state")
        self.assertEqual(st.status_code, 200)
        data = st.json()
        self.assertGreaterEqual(len(data["presets"]), 3)
        self.assertIn("default_retain_text", data)
        self.assertIsInstance(data["models"], list)

        probes = parse_probes_text("Как сделать запрос? | urllib2, raw_input\nПростой вопрос", [])
        self.assertEqual(len(probes), 2)
        self.assertEqual(probes[0]["keywords"], ["urllib2", "raw_input"])

        bad = self.client.post("/api/unlearn/start", json={"model_path": "", "forget_text": ""})
        self.assertEqual(bad.status_code, 400)


if __name__ == "__main__":
    unittest.main()
