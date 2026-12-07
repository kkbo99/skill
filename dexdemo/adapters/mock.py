"""Software-only robot with state that actually changes. NOT evidence about real hardware.

The arm is a three-axis gantry. The tweezers stay in the hand only while the fingers press on them,
the visible tip is offset from the kinematic tip (so open-loop grasping misses), and an object is
picked up only when it is really between the tips as they close."""
from __future__ import annotations

import math
import threading
import time

from dexdemo.adapters.base import AdapterError, BaseRobotAdapter, Joint, RobotState, Trajectory
from dexdemo.config import Config


class MockRobotAdapter(BaseRobotAdapter):
    mode = "mock"

    def __init__(self, config: Config, **faults):
        self.config = config
        m = config.require("robot.mock")
        self.faults = {**(m.get("faults") or {}), **faults}
        self.time_scale = float(m.get("time_scale", 0))
        self.hand = list(config.require("robot.hand.joints"))
        self.arm = list(config.require("robot.arm.joints"))
        self.poses = config.require("poses.poses")
        self.actuators = config.hand_actions()
        self.mimic = m.get("mimic", {})
        if (set(self.mimic) != set(self.hand) - set(self.actuators)
                or any(rule["parent"] not in self.actuators for rule in self.mimic.values())):
            raise ValueError("missing or invalid passive joint mapping")
        if len(self.arm) != config.require("robot.arm.dof") or len(m["start_tcp"]) != len(self.arm):
            raise ValueError("inconsistent mock arm configuration")
        if any(set(values) != set(self.actuators) for values in self.poses.values()):
            raise ValueError("mock pose must match configured hand actuators")
        self.q = {j: float(self.poses["neutral"][j]) for j in self.actuators}
        self._sync_passive()
        self.q.update(zip(self.arm, map(float, m["start_tcp"])))
        self.tip_bias = tuple(m["tip_bias"])
        self.opening = float(m["tweezer_opening"])
        self.radius = float(m["object_radius"])
        self.objects = {k: list(map(float, v)) for k, v in m["objects"].items()}
        battery = config.require("perception.battery")
        self.battery_radius = float(battery["diameter"]) / 2
        self.battery_height = float(battery["thickness"]) / 2
        bx, by = self.faults.get("battery_xy", m["battery_xy"])
        self.battery_table_z = float(battery["table_z"])
        self.battery_origin = (float(bx), float(by))
        self.objects["battery"] = [float(bx), float(by), self.battery_table_z + self.battery_height]
        self.tool_pose = tuple(map(float, self.faults.get("tool_pose", m["tool_pose"])))
        self.tool_height = float(m["tool_height"])
        self.on_stand = not self.faults.get("missing_tool")
        self.tool_failures = int(self.faults.get("tool_failures", 0))
        self.grasp_yaw = 0.0
        self._gripping = False
        for name in self.faults.get("missing_objects", []):
            self.objects.pop(name, None)
        self.tool_presented, self.tool_in_hand = bool(m.get("tool_presented", True)), False
        self.carried: str | None = None
        self.estop_ok, self.comm_ok, self.connected = True, True, False
        self.grasp_slips = int(self.faults.get("grasp_slips", 0))
        self.arm_steps = 0
        self.closures = 0
        self._lost_at = None
        self._halt = threading.Event()
        self._lock = threading.RLock()

    # -- geometry ---------------------------------------------------------
    def _sync_passive(self):
        for name, rule in self.mimic.items():
            self.q[name] = rule["scale"] * self.q[rule["parent"]] + rule["offset"]

    def _fraction(self, a: str, b: str) -> float:
        """Least advanced joint between two poses: one lagging finger is enough to lose the grip."""
        pa, pb = self.poses[a], self.poses[b]
        return min((self.q[j] - pa[j]) / (pb[j] - pa[j]) for j in self.actuators if pb[j] != pa[j])

    @property
    def closure(self) -> float:
        return max(0.0, min(1.0, self._fraction("tweezer_open", "tweezer_closed")))

    @property
    def kinematic_tip(self):
        return tuple(self.q[j] for j in self.arm)

    @property
    def true_tip(self):
        return tuple(a + b for a, b in zip(self.kinematic_tip, self.tip_bias))

    @property
    def gap(self) -> float:
        return self.opening * (1 - self.closure)

    def object_radius(self, name):
        return self.battery_radius if name == "battery" else self.radius

    def _at_handle(self):
        # Before acquisition the gantry targets the handle. After pickup the model
        # assumes a fixed working orientation and resumes nominal tip + bias.
        x, y, z = self.kinematic_tip
        hx, hy, yaw = self.tool_pose
        dx, dy = x - hx, y - hy
        c, s = math.cos(yaw), math.sin(yaw)
        return (abs(dx*c + dy*s) <= 0.009 and abs(dy*c - dx*s) <= 0.003
                and abs(z - self.tool_height) <= 0.003
                and math.cos(self.grasp_yaw - yaw) >= math.cos(0.15))

    def _object_between_tips(self) -> str | None:
        x, y, z = self.true_tip
        for name, (ox, oy, oz) in self.objects.items():
            tolerance = self.battery_height if name == "battery" else 0.004
            if (abs(ox - x) < 0.0025 and abs(oy - y) < self.opening / 2 - self.object_radius(name)
                    and abs(oz - z) < tolerance):
                return name
        return None

    def _physics(self) -> None:
        grip = self._fraction("neutral", "tweezer_open")
        if self.on_stand and not self._gripping and grip >= 0.95:
            if self.tool_presented:  # explicitly presented legacy fixture
                self.tool_in_hand = True
            elif self._at_handle():
                if self.tool_failures > 0:
                    self.tool_failures -= 1
                else:
                    self.tool_in_hand = True
            if self.tool_in_hand:
                self.on_stand = self.tool_presented = False
        self._gripping = grip >= 0.95
        if self.tool_in_hand and grip < 0.8:
            self.tool_in_hand = False
        if self.carried and (not self.tool_in_hand or self.gap > 2 * self.object_radius(self.carried) + 0.002):
            self._drop()
        if self.carried:
            self.objects[self.carried] = list(self.true_tip)

    def _drop(self) -> None:
        self.objects[self.carried][2] = self.battery_table_z + self.battery_height if self.carried == "battery" else self.radius
        self.carried = None

    # -- adapter ----------------------------------------------------------
    def connect(self) -> None:
        self.connected = True

    def close(self) -> None:
        self.connected = False

    def get_state(self) -> RobotState:
        with self._lock:
            if not self.comm_ok:
                self._lost_at = self._lost_at or time.monotonic()
                return RobotState(self._lost_at, False, detail="mock link down")
            contact = 0.0
            if self.tool_in_hand:
                contact = 0.1 + 0.2 * self.closure + (0.2 if self.carried else 0)
            joints = {j: Joint(self.q[j], 0.0, contact if j in self.hand else 0.0) for j in self.q}
            return RobotState(time.monotonic(), self.connected, joints, self.kinematic_tip, self.estop_ok)

    def plan_tcp_move(self, xyz, speed: float) -> Trajectory:
        start = self.kinematic_tip
        duration = max(0.1, math.dist(start, xyz) / speed)
        n = max(2, int(duration * 20))
        return Trajectory(tuple(self.arm), tuple(duration * k / n for k in range(1, n + 1)),
                          tuple(tuple(s + (g - s) * k / n for s, g in zip(start, xyz)) for k in range(1, n + 1)))

    def execute(self, group: str, trajectory: Trajectory, monitor) -> None:
        if not self.connected:
            raise AdapterError("not connected")
        self._halt.clear()
        blocked: str | None = None
        t0 = 0.0
        for t, point in zip(trajectory.times, trajectory.points):
            if self.time_scale:
                time.sleep((t - t0) * self.time_scale)
            t0 = t
            if self._halt.is_set():
                monitor()
                raise AdapterError("halted")
            with self._lock:
                before = dict(self.q)
                if blocked is None:
                    self.q.update(zip(trajectory.joints, point))
                    self._sync_passive()
                if group == "arm":
                    self.arm_steps += 1
                    if self.arm_steps == self.faults.get("comm_loss_at_arm_step"):
                        self.comm_ok = False
                    if self.arm_steps == self.faults.get("tool_slip_at_arm_step"):
                        self.tool_in_hand = False
                    if (self.carried == "battery" and self.faults.get("transport_slip")
                            and math.dist(self.true_tip[:2], self.battery_origin) > 0.05):
                        self._drop()
                    if self.carried and self.grasp_slips > 0 and self.q[self.arm[2]] > before[self.arm[2]] + 1e-6:
                        self.grasp_slips -= 1
                        self._drop()
                elif self.tool_in_hand and not self.carried and self.q != before:
                    name = self._object_between_tips()
                    if name and self.gap <= 2 * self.object_radius(name) and self._fraction("tweezer_open", "tweezer_closed") > 0:
                        self.carried = blocked = name      # fingers stall on the object
                self._physics()
            monitor()

    def stop(self) -> None:
        self._halt.set()
