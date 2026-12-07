"""Control side: owns the robot, the cameras and the safety gateway. Holds no API key.
Other processes reach it only through a Unix socket that accepts skill names from SPECS."""
from __future__ import annotations

import base64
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
        self.skills = Skills(self.gateway, self.hand, self.vision, config)
        self._busy = threading.Lock()
        self._log = None
        if log_dir:
            Path(log_dir).mkdir(parents=True, exist_ok=True)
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
            if self._log:
                self._log.close()
                self._log = None

    def call(self, op: str, args: dict | None = None) -> dict:
        if op == "_begin_task":
            with self._busy:
                self.skills.begin_task()
            return {"ok": True, "mode": self.config.mode}
        if op == "_verdict":
            return {"ok": True, "mode": self.config.mode, "placement": self.skills.placement,
                    "safety_stop": self.gateway.latched, "grasp_attempts": self.skills.attempts}
        if op == "safe_stop":            # never waits for a running skill
            self.gateway.stop(f"safe_stop: {str((args or {}).get('reason', ''))[:200]}")
            out = {"skill": op, "ok": True, "status": "succeeded", "data": {"latched": self.gateway.latched}}
        elif not self._busy.acquire(blocking=False):
            return {"skill": op, "ok": False, "status": "rejected", "reason": "another skill is running", "retryable": True}
        else:
            try:
                self.skills.last_image = None
                out = self.skills.run(op, args, source="agent")
                if self.skills.last_image:
                    out = {**out, "image_jpeg": base64.b64encode(self.skills.last_image).decode()}
            finally:
                self._busy.release()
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
                    reply = control.call(str(request["op"]), request.get("args") or {})
                except Exception as exc:
                    reply = {"ok": False, "status": "rejected", "reason": f"bad request: {exc}"}
                self.wfile.write(json.dumps(reply, default=str).encode() + b"\n")

        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).unlink(missing_ok=True)
        server = socketserver.ThreadingUnixStreamServer(path, Handler)
        server.daemon_threads = True
        threading.Thread(target=server.serve_forever, daemon=True).start()
        return server


class Client:
    def __init__(self, path: str | None = None, timeout: float = 90):
        self.path, self.timeout = path or default_socket(), timeout

    def call(self, op: str, args: dict | None = None) -> dict:
        try:
            with socket.socket(socket.AF_UNIX) as s:
                s.settimeout(self.timeout)
                s.connect(self.path)
                s.sendall(json.dumps({"op": op, "args": args or {}}).encode() + b"\n")
                with s.makefile("rb") as f:
                    line = f.readline()
            return json.loads(line)
        except (OSError, ValueError) as exc:
            return {"skill": op, "ok": False, "status": "aborted", "reason": f"control_unreachable: {exc}", "retryable": False}
