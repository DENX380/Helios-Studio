import asyncio
import json
import threading
import time
import uuid
from typing import Any, Dict, List, Optional


ORBIT_MAP = {
    "THINK": 0,
    "SCAN": 0,
    "READ": 0,
    "PATCH": 1,
    "SWARM": 1,
    "SHELL": 2,
    "TRAIN": 2,
    "MCP": 3,
    "MERGE": 3,
    "ARTIFACT": 3,
}


class AtomicEventBus:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._subscribers: List[tuple[asyncio.AbstractEventLoop, asyncio.Queue]] = []
        self._processes: Dict[str, Dict[str, Any]] = {}
        self._pending_permissions: Dict[str, Dict[str, Any]] = {}
        self._permission_events: Dict[str, threading.Event] = {}
        self._permission_decisions: Dict[str, Dict[str, Any]] = {}
        self._session_auto_approve: set[str] = set()
        self._tps: float = 0.0
        self._ctx_pct: int = 8
        self._neural: Dict[str, Any] = {
            "stage": "IDLE",
            "label": "Веса в режиме ожидания",
            "provider": "",
            "model": "",
            "tps": 0.0,
            "tokens": 0,
            "ctx_pct": 8,
            "tool": "",
            "pulse": 0,
        }

    def subscribe(self, loop: asyncio.AbstractEventLoop) -> asyncio.Queue:
        queue: asyncio.Queue = asyncio.Queue(maxsize=256)
        with self._lock:
            self._subscribers.append((loop, queue))
        return queue

    def unsubscribe(self, queue: asyncio.Queue) -> None:
        with self._lock:
            self._subscribers = [(lp, q) for lp, q in self._subscribers if q is not queue]

    def publish(self, event_type: str, payload: Dict[str, Any]) -> None:
        frame = {
            "event": event_type,
            "ts": time.time(),
            "data": payload,
        }
        with self._lock:
            targets = list(self._subscribers)
        for loop, queue in targets:
            try:
                loop.call_soon_threadsafe(self._enqueue, queue, frame)
            except RuntimeError:
                pass

    @staticmethod
    def _enqueue(queue: asyncio.Queue, frame: Dict[str, Any]) -> None:
        if queue.full():
            try:
                queue.get_nowait()
            except asyncio.QueueEmpty:
                pass
        try:
            queue.put_nowait(frame)
        except asyncio.QueueFull:
            pass

    def set_telemetry(self, tps: Optional[float] = None, ctx_pct: Optional[int] = None) -> None:
        with self._lock:
            if tps is not None:
                self._tps = round(float(tps), 1)
            if ctx_pct is not None:
                self._ctx_pct = max(0, min(100, int(ctx_pct)))
            payload = {"tps": self._tps, "ctx_pct": self._ctx_pct}
        self.publish("telemetry", payload)

    def set_neural_state(
        self,
        stage: str,
        label: str = "",
        provider: str = "",
        model: str = "",
        tps: Optional[float] = None,
        tokens: Optional[int] = None,
        ctx_pct: Optional[int] = None,
        tool: str = "",
    ) -> None:
        with self._lock:
            self._neural["stage"] = stage
            if label:
                self._neural["label"] = label
            if provider:
                self._neural["provider"] = provider
            if model:
                self._neural["model"] = model
            if tps is not None:
                self._neural["tps"] = round(float(tps), 1)
            if tokens is not None:
                self._neural["tokens"] = int(tokens)
            if ctx_pct is not None:
                self._neural["ctx_pct"] = max(0, min(100, int(ctx_pct)))
            self._neural["tool"] = tool
            self._neural["pulse"] = int(self._neural.get("pulse", 0)) + 1
            payload = dict(self._neural)
        self.publish("neural_pulse", payload)

    def spawn_process(
        self,
        proc_type: str,
        name: str,
        desc: str = "",
        code_label: str = "OUTPUT",
        code: str = "",
        progress: float = 12.0,
        status: str = "RUNNING",
        session_id: str = "",
        proc_id: Optional[str] = None,
        extra: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        pid = proc_id or ("proc_" + uuid.uuid4().hex[:8])
        ptype = proc_type.upper()
        proc = {
            "id": pid,
            "type": ptype,
            "name": name[:44],
            "orbitIndex": ORBIT_MAP.get(ptype, 0),
            "progress": float(progress),
            "status": status,
            "tokens": "0.0k",
            "desc": desc,
            "codeLabel": code_label,
            "code": code,
            "session_id": session_id,
            "started_at": time.time(),
            "updated_at": time.time(),
        }
        if extra:
            proc.update(extra)
        with self._lock:
            self._processes[pid] = proc
            self._prune_old_locked()
        self.publish("process_upsert", proc)
        return dict(proc)

    def update_process(self, proc_id: str, **fields: Any) -> Optional[Dict[str, Any]]:
        with self._lock:
            proc = self._processes.get(proc_id)
            if not proc:
                return None
            proc.update(fields)
            proc["updated_at"] = time.time()
            snapshot = dict(proc)
        self.publish("process_upsert", snapshot)
        return snapshot

    def remove_process(self, proc_id: str) -> None:
        with self._lock:
            existed = self._processes.pop(proc_id, None)
        if existed:
            self.publish("process_remove", {"id": proc_id})

    def clear_completed(self) -> None:
        with self._lock:
            to_drop = [pid for pid, p in self._processes.items() if p.get("status") in ("DONE", "ERROR")]
            for pid in to_drop:
                self._processes.pop(pid, None)
        self.publish("state_sync", self.snapshot())

    def _prune_old_locked(self) -> None:
        if len(self._processes) <= 10:
            return
        done_ids = sorted(
            [pid for pid, p in self._processes.items() if p.get("status") in ("DONE", "ERROR")],
            key=lambda pid: self._processes[pid].get("updated_at", 0),
        )
        while len(self._processes) > 10 and done_ids:
            drop_id = done_ids.pop(0)
            self._processes.pop(drop_id, None)

    def list_processes(self) -> List[Dict[str, Any]]:
        with self._lock:
            return sorted(
                [dict(p) for p in self._processes.values()],
                key=lambda x: x.get("started_at", 0),
                reverse=True,
            )

    def is_session_auto_approved(self, session_id: str) -> bool:
        with self._lock:
            return session_id in self._session_auto_approve

    def request_permission(
        self,
        session_id: str,
        proc_id: str,
        tool: str,
        title: str,
        desc: str,
        command: str = "",
        timeout: float = 300.0,
    ) -> bool:
        if self.is_session_auto_approved(session_id):
            return True
        perm_id = "perm_" + uuid.uuid4().hex[:8]
        ev = threading.Event()
        record = {
            "id": perm_id,
            "session_id": session_id,
            "proc_id": proc_id,
            "tool": tool,
            "title": title,
            "desc": desc,
            "command": command,
            "created_at": time.time(),
        }
        with self._lock:
            self._pending_permissions[perm_id] = record
            self._permission_events[perm_id] = ev
        self.update_process(proc_id, status="WAITING", desc=desc)
        self.publish("permission_request", record)

        triggered = ev.wait(timeout=timeout)
        with self._lock:
            self._pending_permissions.pop(perm_id, None)
            self._permission_events.pop(perm_id, None)
            decision = self._permission_decisions.pop(perm_id, None)
        self.publish("permission_resolved", {"id": perm_id, "approved": bool(decision and decision.get("allow"))})
        if not triggered or not decision:
            return False
        return bool(decision.get("allow"))

    def resolve_permission(self, perm_id: str, allow: bool, allow_session: bool = False) -> bool:
        with self._lock:
            rec = self._pending_permissions.get(perm_id)
            ev = self._permission_events.get(perm_id)
            if not rec or not ev:
                return False
            if allow and allow_session and rec.get("session_id"):
                self._session_auto_approve.add(rec["session_id"])
            self._permission_decisions[perm_id] = {"allow": allow, "allow_session": allow_session}
            ev.set()
            return True

    def cancel_session_permissions(self, session_id: str) -> None:
        with self._lock:
            ids = [pid for pid, rec in self._pending_permissions.items() if rec.get("session_id") == session_id]
        for pid in ids:
            self.resolve_permission(pid, allow=False, allow_session=False)

    def pending_permissions(self) -> List[Dict[str, Any]]:
        with self._lock:
            return [dict(v) for v in self._pending_permissions.values()]

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "processes": self.list_processes(),
                "permissions": self.pending_permissions(),
                "tps": self._tps,
                "ctx_pct": self._ctx_pct,
                "neural": dict(self._neural),
            }

    @staticmethod
    def format_sse(frame: Dict[str, Any]) -> str:
        return f"event: {frame['event']}\ndata: {json.dumps(frame['data'], ensure_ascii=False)}\n\n"


event_bus = AtomicEventBus()
