"""Dexterous hand skills. The tweezers are a passive tool: opening and closing them means changing
finger pressure. release_pressure() keeps the tool in the hand; release_tool() lets go of it and is
never offered to the agent."""
from __future__ import annotations

import time

from dexdemo.adapters.base import RobotState, Trajectory
from dexdemo.config import Config, NotConfigured
from dexdemo.safety import HAND_CONTROL_LEVEL, HAND_HOLD_LEVEL, Rejected, SafetyGateway

POSES = ("tool_pregrasp", "tool_acquisition", "tool_stable_hold", "tweezer_pressure_release", "neutral", "tweezer_hold", "tweezer_open", "tweezer_half_closed", "tweezer_closed")


def smooth_trajectory(names, start, goal, velocity, rate_hz: float = 20.0, min_s: float = 0.2) -> Trajectory:
    """Coordinated smoothstep: all joints start and finish together, each below its velocity limit."""
    if not names or len(set(names)) != len(names) or not len(names) == len(start) == len(goal) == len(velocity):
        raise ValueError("inconsistent joint trajectory dimensions")
    duration = max([min_s] + [1.6 * abs(g - s) / v for s, g, v in zip(start, goal, velocity)])
    n = max(2, int(duration * rate_hz))
    times, points = [], []
    for k in range(1, n + 1):
        u = k / n
        w = u * u * (3 - 2 * u)
        times.append(duration * u)
        points.append(tuple(s + (g - s) * w for s, g in zip(start, goal)))
    return Trajectory(tuple(names), tuple(times), tuple(points))


class HandSkills:
    def __init__(self, gateway: SafetyGateway, config: Config):
        self.gw, self.config = gateway, config
        gateway.tool_held = self.tool_held

    # -- state ------------------------------------------------------------
    def get_hand_state(self) -> RobotState:
        return self.gw.adapter.get_state()

    def get_joint_positions(self) -> dict[str, float]:
        joints = self.get_hand_state().joints
        return {n: joints[n].position for n in self.config.require("robot.hand.joints") if n in joints}

    def pose(self, name: str) -> dict[str, float]:
        """Targets for the actuated joints only; coupled joints follow mechanically."""
        if name not in POSES:
            raise Rejected(f"unknown pose {name}")
        values = self.config.require(f"poses.poses.{name}")
        actions = self.config.hand_actions()
        if set(values) != set(actions):
            raise NotConfigured(f"pose {name} does not match configured hand actuators")
        missing = [j for j in actions if values.get(j) is None]
        if missing:
            raise NotConfigured(f"pose {name} is not calibrated: {missing}")
        return {j: float(values[j]) for j in actions}

    def tool_held(self, state: RobotState) -> bool | None:
        """Contact evidence from joint efforts. None when uncalibrated or not measurable."""
        joints = self.config.get("poses.tool_sensing.contact_joints")
        minimum = self.config.get("poses.tool_sensing.min_contact_effort")
        if not joints or minimum is None:
            return None
        efforts = [state.joints[j].effort if j in state.joints else None for j in joints]
        if any(e is None for e in efforts):
            return None
        return min(abs(e) for e in efforts) >= minimum

    def closure(self, state: RobotState) -> float | None:
        """Measured finger closure: 0 = tweezer_open pose, 1 = tweezer_closed pose."""
        try:
            a, b = self.pose("tweezer_open"), self.pose("tweezer_closed")
        except NotConfigured:
            return None
        if any(j not in state.joints for j in a):
            return None
        norm = sum((b[j] - a[j]) ** 2 for j in a)
        return sum((state.joints[j].position - a[j]) * (b[j] - a[j]) for j in a) / norm if norm else None

    def get_tool_state(self) -> dict:
        state = self.get_hand_state()
        held = self.tool_held(state)
        c = self.closure(state) if held is True else None
        return {"held": held, "closure": None if c is None else round(c, 3),
                "evidence": "joint_effort", "monitored": self.gw.tool_expected}

    def verify_tool_grasp(self, samples: int = 3) -> bool:
        for _ in range(samples):
            if self.tool_held(self.get_hand_state()) is not True:
                return False
            time.sleep(0.01)
        return True

    # -- motion -----------------------------------------------------------
    def move_to(self, target: dict[str, float], skill: str, level: int, source: str,
                contact: bool = False) -> RobotState:
        axes = self.config.hand_actions()
        if not set(target) <= set(axes) or (skill != "single_joint" and set(target) != set(axes)):
            raise Rejected("invalid hand action mapping")
        state = self.get_hand_state()
        limits = self.config.get("robot.limits.joints") or {}
        missing = [j for j in target if j not in state.joints or (limits.get(j) or {}).get("velocity") is None]
        if missing:
            raise Rejected(f"no feedback or limits for {missing}")
        names, scale = list(target), float(self.config.get("robot.hand.speed_scale", 0.2))
        start = [state.joints[n].position for n in names]
        traj = smooth_trajectory(names, start, [target[n] for n in names],
                                 [limits[n]["velocity"] * scale for n in names])
        after = self.gw.execute("hand", traj, skill=skill, level=level, source=source)
        tolerance = float(self.config.require("robot.hand.position_tolerance"))
        for n, s in zip(names, start):
            error = abs(after.joints[n].position - target[n])
            # Squeezing an object legitimately stalls the fingers short of the target.
            allowed = max(tolerance, abs(target[n] - s) * 0.7) if contact else tolerance
            if error > allowed:
                raise MotionIncomplete(f"{n} is {error:.3f} from its target")
        return after

    def acquisition_pose(self, name: str, source: str) -> RobotState:
        if name not in ("tool_pregrasp", "tool_acquisition", "tool_stable_hold"):
            raise Rejected("unknown acquisition pose")
        return self.move_to(self.pose(name), name, level=HAND_CONTROL_LEVEL, source=source, contact=name == "tool_acquisition")

    def _tool_motion(self, pose: str, skill: str, source: str, contact: bool = False) -> RobotState:
        if not self.verify_tool_grasp():
            raise Rejected("tool_not_held")
        self.gw.tool_expected = True
        return self.move_to(self.pose(pose), skill, HAND_CONTROL_LEVEL, source, contact)

    def hold_tool(self, source: str = "operator") -> bool:
        """Close the fingers around tweezers presented by a person."""
        self.move_to(self.pose("tweezer_hold"), "hold_tool", HAND_HOLD_LEVEL, source, contact=True)
        held = self.verify_tool_grasp()
        self.gw.tool_expected = held
        return held

    def maintain_tool_grasp(self) -> bool:
        """Position control keeps holding; this arms continuous slip monitoring."""
        held = self.verify_tool_grasp()
        self.gw.tool_expected = self.gw.tool_expected or held
        return held

    def open_tweezer(self, source: str = "operator") -> RobotState:
        return self._tool_motion("tweezer_open", "open_tweezer", source)

    def close_tweezer(self, source: str = "operator") -> RobotState:
        return self._tool_motion("tweezer_closed", "close_tweezer", source, contact=True)

    def release_pressure(self, source: str = "operator") -> RobotState:
        """Let the tweezers spring open while still holding them."""
        return self._tool_motion("tweezer_pressure_release", "release_pressure", source)

    def release_tool(self) -> None:
        """Let go of the tweezers entirely. Operator only."""
        self.gw.tool_expected = False
        self.move_to(self.pose("neutral"), "release_tool", HAND_HOLD_LEVEL, "operator")

    def safe_stop(self, reason: str = "requested") -> None:
        self.gw.stop(f"safe_stop: {reason}")


class MotionIncomplete(RuntimeError):
    pass
