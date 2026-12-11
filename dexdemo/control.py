"""Control side: owns the robot, the cameras and the safety gateway. Holds no API key.
Other processes reach it only through a Unix socket that accepts skill names from SPECS."""
from __future__ import annotations

from uuid import uuid4
import json
import logging
import os
import socket
import socketserver
import threading
import time
from pathlib import Path

from dexdemo.config import Config
from dexdemo.hand import HandSkills
from dexdemo.perception.camera import MockCamera
from dexdemo.perception.vision import Vision
from dexdemo.safety import Authorizer, SafetyGateway
from dexdemo.skills import Skills

log = logging.getLogger("dexdemo.control")
MAX_REQUEST = 64 * 1024


def default_socket() -> str:
    return os.environ.get("DEXDEMO_SOCKET", "/run/dexdemo/control.sock")


class Control:
    def __init__(self, config: Config, faults: dict | None = None, log_dir: str | Path | None = None):
        self.config = config
        if config.mode == "mock":
            from dexdemo.adapters.mock import MockRobotAdapter
            self.robot = MockRobotAdapter(config, **(faults or {}))
            camera = MockCamera(self.robot, config)
        else:
            if os.environ.get("DEXDEMO_ALLOW_REAL") != "1":
                raise RuntimeError("real mode needs DEXDEMO_ALLOW_REAL=1 (set by scripts/start_real.sh)")
            from dexdemo.adapters.ros2 import ROS2Camera, ROS2RobotAdapter
            self.robot = ROS2RobotAdapter(config)
            camera = ROS2Camera(self.robot, config)
        self.auth = Authorizer(config)
        self.gateway = SafetyGateway(self.robot, config, self.auth)
        self.hand = HandSkills(self.gateway, config)
        self.vision = Vision(camera, config)
        journal = ":memory:"
        if log_dir:
            Path(log_dir).mkdir(parents=True, exist_ok=True)
            journal_dir = Path(os.getenv("DEXDEMO_JOURNAL_DIR") or log_dir)
            journal_dir.mkdir(parents=True, exist_ok=True)
            journal = journal_dir / f"{config.mode}.sqlite"
        self.skills = Skills(self.gateway, self.hand, self.vision, config, journal)
        self.runtime = self.skills.runtime
        self.verdict_args = {}
        self._log = None
        if log_dir:
            self._log = open(Path(log_dir) / f"control-{config.mode}-{time.strftime('%Y%m%d-%H%M%S')}.jsonl", "a", encoding="utf-8")

    def start(self, authorize_mock: bool = True, hold_tool: bool = False) -> None:
        self.robot.connect()
        if self.config.mode == "mock":
            if authorize_mock:
                self.auth.grant_mock()
            if hold_tool and authorize_mock:
                self.hand.hold_tool()
            self.robot.tool_presented = False
        self.gateway.start_watchdog()

    def close(self) -> None:
        self.gateway.close()
        try:
            self.robot.stop()
        finally:
            self.robot.close()
            self.runtime.store.close()
            if self._log:
                self._log.close()
                self._log = None

    def call(self, op: str, args: dict | None = None, *, request_id=None) -> dict:
        if op == "_mode":
            return {"ok": True, "mode": self.config.mode}
        if op == "_begin_task":
            goal = (args or {}).get("verdict_tool", "verify_placement")
            expected = {}
            if isinstance(goal, dict) and set(goal) == {"name", "arguments"}:
                goal, expected = goal["name"], goal["arguments"]
            if (goal != "verify_placement" or not isinstance(expected, dict)
                    or expected.keys() - {"label", "container"}
                    or any(not isinstance(v, str) or not v for v in expected.values())):
                return {"ok": False, "reason": "unsupported task verifier"}
            with self.runtime.lock:
                begun = self.runtime.begin()
                if begun["ok"]:
                    self.verdict_args = expected.copy()
                return begun
        if op == "_verdict":
            with self.runtime.lock:
                placement = self.skills.placement
                mismatch = bool(placement and any(placement[k] != v for k, v in self.verdict_args.items()))
                ids = [placement["evidence_id"]] if placement else []
                return {"ok": True, "mode": self.config.mode, "task_id": self.skills.task.task_id,
                        "placement": None if mismatch else placement,
                        "task_verified": bool(placement and not mismatch and not self.gateway.latched),
                        "reason_code": "GoalArgumentMismatch" if mismatch else None,
                        "failure_evidence_ids": ids if mismatch else [], "evidence_ids": [] if mismatch else ids,
                        "safety_stop": self.gateway.latched, "grasp_attempts": self.skills.attempts}
        out = self.runtime.run(op, args, request_id=request_id, image=True)
        if self._log:
            record = {"time": time.time(), "mode": self.config.mode, "args": args, **out}
            record.pop("image_jpeg", None)
            self._log.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
            self._log.flush()
        return out

    def serve(self, path: str) -> socketserver.ThreadingUnixStreamServer:
        control = self

        class Handler(socketserver.StreamRequestHandler):
            def handle(self):
                line = self.rfile.readline(MAX_REQUEST)
                try:
                    request = json.loads(line)
                    reply = control.call(str(request["op"]), request.get("args"), request_id=request.get("request_id"))
                except Exception as exc:
                    reply = {"ok": False, "status": "rejected", "reason": f"bad request: {exc}"}
                try:
                    self.wfile.write(json.dumps(reply, default=str).encode() + b"\n")
                except ConnectionError:
                    # The journal already contains the result. Never dispatch again.
                    log.info("client disconnected before reply: %s", reply.get("operation_id"))

        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).unlink(missing_ok=True)
        server = socketserver.ThreadingUnixStreamServer(path, Handler)
        server.daemon_threads = True
        threading.Thread(target=server.serve_forever, daemon=True).start()
        return server


class Client:
    def __init__(self, path: str | None = None, timeout: float = 90):
        self.path, self.timeout = path or default_socket(), timeout

    def call(self, op: str, args: dict | None = None, *, request_id=None) -> dict:
        rid = uuid4().hex if request_id is None else request_id
        try:
            with socket.socket(socket.AF_UNIX) as s:
                s.settimeout(self.timeout)
                s.connect(self.path)
                s.sendall(json.dumps({"op": op, "args": args, "request_id": rid}).encode() + b"\n")
                with s.makefile("rb") as f:
                    line = f.readline()
            return json.loads(line)
        except (OSError, ValueError) as exc:
            return {"skill": op, "ok": False, "status": "unknown", "operation_id": f"agent_{rid}", "reason": f"control_unreachable: {exc}", "retryable": False}
