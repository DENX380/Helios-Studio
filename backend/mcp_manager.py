import json
import os
import subprocess
import threading
import time
from typing import Any, Dict, List, Optional

from backend.config import NO_WINDOW, load_config, save_config


class StdioMCPConnection:
    def __init__(self, name: str, command: str, args: List[str], env: Optional[Dict[str, str]] = None) -> None:
        self.name = name
        self.command = command
        self.args = args
        self.env = env or {}
        self.proc: Optional[subprocess.Popen] = None
        self._lock = threading.Lock()
        self._req_id = 0
        self.tools: List[Dict[str, Any]] = []
        self.status = "stopped"
        self.last_error = ""

    def start(self) -> List[Dict[str, Any]]:
        full_env = os.environ.copy()
        full_env.update(self.env)
        try:
            self.proc = subprocess.Popen(
                [self.command] + list(self.args),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=full_env,
                creationflags=NO_WINDOW,
            )
            self.status = "starting"
            self._rpc(
                "initialize",
                {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {},
                    "clientInfo": {"name": "helios-studio", "version": "1.0.0"},
                },
            )
            self._notify("notifications/initialized", {})
            res = self._rpc("tools/list", {})
            self.tools = res.get("tools", []) if isinstance(res, dict) else []
            self.status = "connected"
            self.last_error = ""
            return self.tools
        except Exception as exc:
            self.status = "error"
            self.last_error = str(exc)
            self.stop()
            raise

    def stop(self) -> None:
        if self.proc is not None:
            try:
                self.proc.terminate()
                self.proc.wait(timeout=2)
            except Exception:
                try:
                    self.proc.kill()
                except Exception:
                    pass
            self.proc = None
        if self.status != "error":
            self.status = "stopped"

    def _notify(self, method: str, params: Dict[str, Any]) -> None:
        if not self.proc or not self.proc.stdin:
            return
        msg = {"jsonrpc": "2.0", "method": method, "params": params}
        self.proc.stdin.write(json.dumps(msg) + "\n")
        self.proc.stdin.flush()

    def _rpc(self, method: str, params: Dict[str, Any], timeout: float = 15.0) -> Any:
        with self._lock:
            if not self.proc or not self.proc.stdin or not self.proc.stdout:
                raise RuntimeError("MCP-процесс не запущен")
            self._req_id += 1
            rid = self._req_id
            req = {"jsonrpc": "2.0", "id": rid, "method": method, "params": params}
            self.proc.stdin.write(json.dumps(req) + "\n")
            self.proc.stdin.flush()

            deadline = time.time() + timeout
            while time.time() < deadline:
                line = self.proc.stdout.readline()
                if not line:
                    err = ""
                    if self.proc.stderr:
                        try:
                            err = self.proc.stderr.read()[:400]
                        except Exception:
                            pass
                    raise RuntimeError(f"MCP-сервер закрыл поток: {err or 'EOF'}")
                line = line.strip()
                if not line.startswith("{"):
                    continue
                try:
                    obj = json.loads(line)
                except ValueError:
                    continue
                if obj.get("id") == rid:
                    if "error" in obj:
                        raise RuntimeError(str(obj["error"]))
                    return obj.get("result")
            raise TimeoutError(f"Таймаут MCP-запроса {method}")

    def call_tool(self, tool_name: str, arguments: Dict[str, Any]) -> str:
        if self.status != "connected" or not self.proc or self.proc.poll() is not None:
            self.start()
        res = self._rpc("tools/call", {"name": tool_name, "arguments": arguments}, timeout=30.0)
        if isinstance(res, dict):
            content = res.get("content")
            if isinstance(content, list):
                parts = [c.get("text", json.dumps(c, ensure_ascii=False)) for c in content if isinstance(c, dict)]
                return "\n".join(parts)
            return json.dumps(res, ensure_ascii=False, indent=2)
        return str(res)


class MCPManager:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._conns: Dict[str, StdioMCPConnection] = {}

    def list_servers(self) -> List[Dict[str, Any]]:
        cfg = load_config()
        servers = cfg.get("mcp_servers", [])
        out = []
        with self._lock:
            for srv in servers:
                name = srv.get("name", "")
                conn = self._conns.get(name)
                out.append({
                    **srv,
                    "status": conn.status if conn else "stopped",
                    "tools": conn.tools if conn else [],
                    "last_error": conn.last_error if conn else "",
                })
        return out

    def save_server(self, srv: Dict[str, Any]) -> List[Dict[str, Any]]:
        cfg = load_config()
        servers = [s for s in cfg.get("mcp_servers", []) if s.get("name") != srv.get("name")]
        servers.append({
            "name": str(srv.get("name", "")).strip()[:40],
            "command": str(srv.get("command", "")).strip(),
            "args": list(srv.get("args", [])),
            "env": dict(srv.get("env", {})),
            "enabled": bool(srv.get("enabled", True)),
        })
        save_config({"mcp_servers": servers})
        return self.list_servers()

    def remove_server(self, name: str) -> List[Dict[str, Any]]:
        self.disconnect(name)
        cfg = load_config()
        servers = [s for s in cfg.get("mcp_servers", []) if s.get("name") != name]
        save_config({"mcp_servers": servers})
        return self.list_servers()

    def connect(self, name: str) -> Dict[str, Any]:
        cfg = load_config()
        target = next((s for s in cfg.get("mcp_servers", []) if s.get("name") == name), None)
        if not target:
            raise KeyError(f"MCP-сервер {name} не найден")
        with self._lock:
            old = self._conns.pop(name, None)
            if old:
                old.stop()
            conn = StdioMCPConnection(
                name=target["name"],
                command=target["command"],
                args=target.get("args", []),
                env=target.get("env", {}),
            )
            self._conns[name] = conn
        tools = conn.start()
        return {"name": name, "status": conn.status, "tools": tools}

    def disconnect(self, name: str) -> None:
        with self._lock:
            conn = self._conns.pop(name, None)
        if conn:
            conn.stop()

    def all_connected_tools(self) -> List[Dict[str, Any]]:
        out = []
        with self._lock:
            for name, conn in self._conns.items():
                if conn.status == "connected":
                    for t in conn.tools:
                        out.append({
                            "server": name,
                            "name": t.get("name", ""),
                            "description": t.get("description", ""),
                        })
        return out

    def call_tool(self, server_name: str, tool_name: str, arguments: Dict[str, Any]) -> str:
        with self._lock:
            conn = self._conns.get(server_name)
        if not conn:
            self.connect(server_name)
            with self._lock:
                conn = self._conns.get(server_name)
        if not conn:
            raise RuntimeError(f"Не удалось подключиться к MCP-серверу {server_name}")
        return conn.call_tool(tool_name, arguments)

    def shutdown_all(self) -> None:
        with self._lock:
            conns = list(self._conns.values())
            self._conns.clear()
        for conn in conns:
            conn.stop()


mcp_manager = MCPManager()
