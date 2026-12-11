"""Safety gateway: the only path to motion. Knows nothing about the LLM."""
from __future__ import annotations

import json
import logging
import math
import os
import threading
import time
from pathlib import Path
from typing import Callable

from dexdemo.adapters.base import AdapterError, BaseRobotAdapter, RobotState, Trajectory
from dexdemo.config import Config

log = logging.getLogger("dexdemo.safety")

# Real-robot bring-up order. A level can be authorised only after all lower ones were accepted.
HAND_HOLD_LEVEL = 6
HAND_CONTROL_LEVEL = 7
LEVELS = {1: "read ROS2 system info", 2: "read hand joint states", 3: "real camera image",
          4: "control interface and limits confirmed", 5: "single joint motion",
          HAND_HOLD_LEVEL: "tweezer holding pose", HAND_CONTROL_LEVEL: "repeated open/close", 8: "arm approach and alignment",
          9: "single real grasp", 10: "autonomous agent"}


class Rejected(RuntimeError):
    """The command was refused before anything moved."""


class SafetyStop(RuntimeError):
    """Motion was stopped and the gateway is latched until an operator restarts control."""


class Authorizer:
    """Human motion permission. Real grants are files written by `dexdemo operator authorize`
    into a directory that only the control side can see."""

    def __init__(self, config: Config, directory: str | Path | None = None):
        self.config = config
        self.dir = Path(directory or os.environ.get("DEXDEMO_AUTH_DIR", "/run/dexdemo-auth"))
        self._digest = config.digest()
        self._mock_granted = False

    def grant_mock(self) -> None:
        if self.config.mode != "mock":
            raise Rejected("mock authorisation does not exist in real mode")
        self._mock_granted = True

    def _read(self, name: str) -> dict:
        try:
            return json.loads((self.dir / name).read_text())
        except (OSError, ValueError):
            return {}

    def _write(self, name: str, data: dict) -> None:
        self.dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        tmp = self.dir / (name + ".tmp")
        tmp.write_text(json.dumps(data, indent=1))
        tmp.replace(self.dir / name)

    def accepted(self) -> set[int]:
        return {int(k) for k in self._read("acceptance.json")}

    def accept(self, level: int, operator: str, note: str) -> None:
        missing = [n for n in range(1, level) if n not in self.accepted()]
        if level not in LEVELS or missing:
            raise Rejected(f"cannot accept level {level}: missing {missing}")
        data = self._read("acceptance.json")
        data[str(level)] = {"operator": operator, "note": note, "time": time.time()}
        self._write("acceptance.json", data)

    def authorize(self, level: int, operator: str, ttl_s: float) -> None:
        missing = [n for n in range(1, level) if n not in self.accepted()]
        if level not in LEVELS or missing:
            raise Rejected(f"cannot authorise level {level}: levels not accepted yet: {missing}")
        if not 0 < ttl_s <= 3600:
            raise Rejected("authorisation lasts at most one hour")
        self._write("grant.json", {"level": level, "operator": operator, "expires": time.time() + ttl_s,
                                   "config": self.config.digest()})

    def revoke(self) -> None:
        (self.dir / "grant.json").unlink(missing_ok=True)

    def refusal(self, level: int, source: str) -> str | None:
        """Why this motion is not authorised, or None."""
        if self.config.mode == "mock":
            return None if self._mock_granted else "no motion authorisation (mock)"
        needed = 10 if source == "agent" else level
        grant = self._read("grant.json")
        if not grant:
            return "no human motion authorisation"
        if grant.get("expires", 0) < time.time():
            return "motion authorisation expired"
        if grant.get("config") != self._digest:
            return "configuration changed since authorisation"
        if grant.get("level", 0) < needed:
            return f"authorised for level {grant.get('level')}, this needs level {needed}"
        return None


class SafetyGateway:
    def __init__(self, adapter: BaseRobotAdapter, config: Config, authorizer: Authorizer):
        self.adapter, self.config, self.auth = adapter, config, authorizer
        self.latched: str | None = None
        self.tool_held: Callable[[RobotState], bool | None] = lambda s: None
        self.tool_expected = False       # armed once the tweezers are confirmed in the hand
        self.deadline: float | None = None
        self._slips = 0
        self._moving = threading.Lock()
        self._mutex = threading.RLock()
        self._watch: threading.Thread | None = None
        self._closed = threading.Event()

    # -- stopping ---------------------------------------------------------
    def stop(self, reason: str) -> None:
        with self._mutex:
            first = self.latched is None
            self.latched = self.latched or reason
        if first:
            log.error("SAFETY STOP: %s", reason)
        try:
            self.adapter.stop()
        except Exception as exc:         # the hardware e-stop remains the last resort
            log.critical("adapter.stop failed: %s", exc)

    def start_watchdog(self, period_s: float = 0.05) -> None:
        def loop():
            while not self._closed.wait(period_s):
                # _monitor() itself covers periods of motion; this covers the idle gaps.
                if self.latched is None and self.tool_expected and not self._moving.locked():
                    try:
                        self._check_live()
                    except SafetyStop:
                        pass
        self._watch = threading.Thread(target=loop, daemon=True, name="safety-watchdog")
        self._watch.start()

    def close(self) -> None:
        self._closed.set()

    # -- continuous checks ------------------------------------------------
    def _trip(self, reason: str):
        self.stop(reason)
        raise SafetyStop(reason)

    def check_live(self) -> RobotState:
        """Fresh feedback that passed every continuous check. Anything else stops the robot."""
        return self._check_live()

    def _check_live(self) -> RobotState:
        if self.latched:
            raise SafetyStop(self.latched)
        try:
            state = self.adapter.get_state()
        except Exception as exc:
            self._trip(f"communication_lost: {exc}")
        if not state.connected:
            self._trip(f"communication_lost: {state.detail}")
        age = time.monotonic() - state.stamp
        if age > float(self.config.require("robot.safety.state_max_age_s")):
            self._trip(f"state_stale: {age:.2f}s")
        if state.estop_ok is not True:
            self._trip("estop_active" if state.estop_ok is False else "estop_feedback_missing")
        for name, limit in (self.config.get("robot.limits.joints") or {}).items():
            joint = state.joints.get(name)
            if joint and joint.effort is not None and limit and limit.get("effort") is not None \
                    and abs(joint.effort) > limit["effort"]:
                self._trip(f"effort_limit: {name}={joint.effort:.3f}")
        if self.tool_expected:
            with self._mutex:
                self._slips = 0 if self.tool_held(state) is True else self._slips + 1
                slipped = self._slips >= int(self.config.get("robot.safety.tool_slip_samples", 3))
            if slipped:
                self._trip("tool_slipped: tweezer contact lost")
        return state

    def _in_workspace(self, xyz, margin: float = 0.0) -> bool:
        lo, hi = self.config.require("robot.limits.workspace.min"), self.config.require("robot.limits.workspace.max")
        return all(l - margin <= v <= h + margin for v, l, h in zip(xyz, lo, hi))

    # -- pre-motion checks ------------------------------------------------
    def check(self, group: str, traj: Trajectory, skill: str, level: int, source: str,
              tcp_target=None) -> None:
        if self.latched:
            raise SafetyStop(self.latched)
        refusal = self.auth.refusal(level, source)
        if refusal:
            raise Rejected(f"unauthorized: {refusal}")
        if skill not in (self.config.get("robot.safety.verified_skills") or []):
            raise Rejected(f"skill_not_verified: {skill}")
        allowed = set(self.config.hand_actions() if group == "hand" else self.config.require(f"robot.{group}.joints"))
        if not traj.joints or not set(traj.joints) <= allowed:
            raise Rejected(f"unknown joints for group {group}: {traj.joints}")
        if (not traj.points or len(traj.points) != len(traj.times) or len(set(traj.joints)) != len(traj.joints)
                or any(len(point) != len(traj.joints) for point in traj.points)):
            raise Rejected("malformed trajectory")
        state = self._check_live()
        if group == "arm":
            self.config.require("robot.limits.workspace")
            self.config.require("robot.limits.tcp_speed")
            if tcp_target is None or state.tcp is None:
                raise Rejected("arm motion needs a tip target and tip pose feedback")
            if not self._in_workspace(tcp_target):
                raise Rejected(f"outside_workspace: {tcp_target}")
            duration = traj.times[-1]
            if math.dist(state.tcp, tcp_target) > duration * self.config.require("robot.limits.tcp_speed") * 1.001:
                raise Rejected("tip speed limit exceeded")
        for i, name in enumerate(traj.joints):
            limit = self.config.get("robot.limits.joints", {}).get(name) or {}
            if any(limit.get(k) is None for k in ("lower", "upper", "velocity", "effort")):
                raise Rejected(f"limits_not_configured: {name}")
            if name not in state.joints:
                raise Rejected(f"no feedback for {name}")
            previous, t0 = state.joints[name].position, 0.0
            for t, point in zip(traj.times, traj.points):
                q = point[i]
                if not (math.isfinite(q) and math.isfinite(t)) or t <= t0:
                    raise Rejected("malformed trajectory")
                if not limit["lower"] <= q <= limit["upper"]:
                    raise Rejected(f"joint_limit: {name}={q:.4f}")
                if abs(q - previous) / (t - t0) > limit["velocity"] * 1.001:
                    raise Rejected(f"velocity_limit: {name}")
                previous, t0 = q, t

    def execute(self, group: str, traj: Trajectory, *, skill: str, level: int, source: str,
                tcp_target=None) -> RobotState:
        """Check, run under continuous monitoring, and return fresh feedback."""
        if not self._moving.acquire(blocking=False):
            raise Rejected("another motion is running")
        try:
            self.check(group, traj, skill, level, source, tcp_target)

            def monitor():
                state = self._check_live()
                if group == "arm" and state.tcp is None:
                    self._trip("state_stale: missing or expired TCP transform")
                if group == "arm" and not self._in_workspace(state.tcp, 0.005):
                    self._trip("left_workspace")
                refusal = self.auth.refusal(level, source)
                if refusal:
                    self._trip(f"authorisation lost during motion: {refusal}")
                if self.deadline and time.monotonic() > self.deadline:
                    self._trip("skill_timeout")

            try:
                self.adapter.execute(group, traj, monitor)
            except AdapterError as exc:
                self._trip(f"execution_error: {exc}")
            state = self._check_live()
            while self.tool_expected and self._slips:  # contact in doubt: settle it before reporting success
                time.sleep(0.01)
                state = self._check_live()
            return state
        finally:
            self._moving.release()
