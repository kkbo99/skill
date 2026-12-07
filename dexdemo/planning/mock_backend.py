"""Deterministic mock gantry planning. All distances in metres, yaw in radians.

The TCP is a point. Tool and payload envelopes are axis-aligned boxes in
the base frame. Yaw is grasp metadata, never a simulated fourth arm joint.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, replace
from typing import Protocol

from dexdemo.adapters.base import RobotState, Trajectory
from dexdemo.config import Config
from dexdemo.safety import Rejected, SafetyGateway

XYZ = tuple[float, float, float]
ZERO = (0., 0., 0.)


def _xyz(values) -> XYZ:
    x, y, z = values
    if not all(math.isfinite(v) for v in (x, y, z)):
        raise ValueError("nonfinite pose")
    return x, y, z


@dataclass(frozen=True)
class Box:
    center: XYZ
    size: XYZ

    def intersects(self, start, end, offset, size):
        """Slab intersection over the entire segment, expanded by carried half extents."""
        low, high = 0., 1.
        for a, b, c, width, delta, extent in zip(start, end, self.center, self.size, offset, size):
            radius = (width + extent) / 2 + 1e-12
            origin = a + delta - c
            if a == b:
                if abs(origin) > radius:
                    return False
                continue
            t1, t2 = (-radius - origin) / (b - a), (radius - origin) / (b - a)
            low, high = max(low, min(t1, t2)), min(high, max(t1, t2))
            if low > high:
                return False
        return True


class PlanningScene:
    sizes = {"battery": (.020, .020, .0032), "tweezer": (.008, .022, .004),
             "tool_stand": (.035, .035, .045)}

    def __init__(self, config: Config):
        self.sizes = dict(self.sizes)
        cell = config.require("perception.battery")
        self.sizes["battery"] = (cell["diameter"], cell["diameter"], cell["thickness"])
        self.contact_tolerance = config.require("robot.motion.contact_tolerance")
        self.revision = 0
        self.objects: dict[str, Box] = {}
        self.attached: dict[str, XYZ] = {}
        self.add_box("table", (.4, 0, cell["table_z"] - .025), (1., 1., .05))
        for name, (x, y, r) in config.get("robot.mock.containers", {}).items():
            for sign in (-1, 1):
                self.add_box(f"{name}_x{sign}", (x + sign*r, y, .012), (.003, 2*r, .024))
                self.add_box(f"{name}_y{sign}", (x, y + sign*r, .012), (2*r, .003, .024))
        for name, obstacle in config.get("robot.mock.obstacles", {}).items():
            self.add_box("obstacle_" + name, obstacle["center"], obstacle["size"])
        tool = config.get("robot.mock.tool_pose")
        if tool:
            self.update("tool_stand", (*tool[:2], config.require("robot.mock.tool_height")))

    def add_box(self, name, center, size):
        box = Box(_xyz(center), _xyz(size))
        if min(box.size) <= 0 or name in self.attached:
            raise ValueError("invalid obstacle or already attached")
        self.objects[name] = box
        self.revision += 1

    def remove(self, name):
        del self.objects[name]
        self.revision += 1

    def update(self, name, xyz):
        x, y, z = _xyz(xyz)
        size = self.sizes[name] if name in self.sizes else self.objects[name].size
        if name == "tool_stand":
            size = (*size[:2], z)
            z /= 2
        self.add_box(name, (x, y, z), size)

    def attach(self, name, offset=ZERO):
        if name not in ("battery", "tweezer"):
            raise ValueError("unsupported attachment")
        self.attached[name] = _xyz(offset)
        self.objects.pop(name, None)
        self.revision += 1

    def detach(self, name, xyz):
        xyz = _xyz(xyz)
        del self.attached[name]
        self.update(name, xyz)

    def collision(self, a, b, contacts):
        vertical = math.dist(a[:2], b[:2]) < 1e-9
        bodies = [("tcp", ZERO, ZERO)]
        for name, offset in self.attached.items():
            # Tool reference is its lowest tip, battery reference is its centre.
            if name == "tweezer":
                offset = (*offset[:2], offset[2] + self.sizes[name][2] / 2)
            bodies.append((name, offset, self.sizes[name]))
        for obstacle, box in self.objects.items():
            if vertical and obstacle in contacts and obstacle in self.sizes:
                if min(a[2], b[2]) >= box.center[2] + (box.size[2]/2 if obstacle == "tool_stand" else 0) - self.contact_tolerance:
                    continue
            for body, offset, size in bodies:
                if obstacle == "table" and min(a[2], b[2]) + offset[2] >= box.center[2] + (box.size[2] + size[2])/2 - 1e-9:
                    continue  # tangent contact without penetration
                if box.intersects(a, b, offset, size):
                    return f"collision: {body} with {obstacle}"
        return None


@dataclass(frozen=True)
class Plan:
    waypoints: tuple[XYZ, ...]
    speed: float
    yaw: float
    contacts: tuple[str, ...]
    start: XYZ
    revision: int
    stamp: float
    mode: str = "mock"
    trajectory: Trajectory | None = None
    valid: bool = False
    reason: str = ""


class MoveItBackend(Protocol):
    """Reserved ROS2 boundary. No backend is loaded by the mock planner."""
    def plan(self, request: Plan, scene: PlanningScene) -> Trajectory: ...
    def cancel(self) -> None: ...


class MotionPlanner:
    def __init__(self, gateway: SafetyGateway, config: Config):
        self.gateway, self.config = gateway, config
        self.scene = PlanningScene(config)
        self.requests: list[Plan] = []
        self._cancelled = set()
        self._active = None

    def plan_to_pose(self, xyz, speed, yaw=0., contacts=()):
        return self.plan_cartesian_path([xyz], speed, yaw, contacts)

    def plan_to_joint_state(self, joints, speed):
        names = self.config.require("robot.arm.joints")
        if isinstance(joints, dict):
            joints = tuple(joints[n] for n in names) if set(joints) == set(names) else ()
        return self.plan_to_pose(joints, speed)

    def _start(self):
        if self.config.mode != "mock" or self.gateway.adapter.mode != "mock":
            raise Rejected("ROS2 MoveIt backend unavailable")
        state = self.gateway.adapter.get_state()
        if not state.connected or not 0 <= time.monotonic() - state.stamp <= self.config.require("robot.safety.state_max_age_s"):
            raise Rejected("disconnected or stale state")
        tcp = _xyz(state.tcp)
        names = self.config.require("robot.arm.joints")
        if len(names) != self.config.require("robot.arm.dof") or len(names) != len(tcp) or any(n not in state.joints or not math.isclose(state.joints[n].position, q, abs_tol=1e-6)
                                  for n, q in zip(names, tcp)):
            raise Rejected("incomplete or inconsistent joint state")
        return tcp

    def plan_cartesian_path(self, waypoints, speed, yaw=0., contacts=()):
        plan = Plan((), speed, yaw, (), ZERO, self.scene.revision, time.monotonic())
        try:
            plan = replace(plan, waypoints=tuple(map(_xyz, waypoints)), start=self._start(), contacts=tuple(contacts))
            plan = replace(plan, trajectory=self._build(plan), valid=True)
        except (Rejected, ValueError, TypeError, OverflowError) as exc:
            plan = replace(plan, reason=str(exc))
        self.requests.append(plan)
        return plan

    def _build(self, plan):
        if not plan.waypoints:
            raise Rejected("empty path")
        if not 0 < plan.speed <= self.config.require("robot.limits.tcp_speed"):
            raise Rejected("invalid speed")
        if not -math.pi <= plan.yaw <= math.pi:
            raise Rejected("invalid yaw")
        names = tuple(self.config.require("robot.arm.joints"))
        limits = self.config.require("robot.limits.joints")
        points, times = [], []
        start, elapsed = plan.start, 0.
        for point in (start, *plan.waypoints):
            if not self.gateway._in_workspace(point):
                raise Rejected(f"outside_workspace: {point}")
            for n, q in zip(names, point):
                if not limits[n]["lower"] <= q <= limits[n]["upper"]:
                    raise Rejected(f"joint_limit: {n}")
        for end in plan.waypoints:
            collision = self.scene.collision(start, end, plan.contacts)
            if collision:
                raise Rejected(collision)
            duration = max(.1, math.dist(start, end) / plan.speed)
            if not duration <= 120:
                raise Rejected("segment duration exceeded")
            for n, a, b in zip(names, start, end):
                if abs(b-a) > limits[n]["velocity"] * duration:
                    raise Rejected(f"velocity_limit: {n}")
            count = max(2, math.ceil(duration * 20))
            for i in range(1, count + 1):
                points.append(end if i == count else tuple(a + (b-a)*i/count for a, b in zip(start, end)))
                times.append(elapsed + duration*i/count)
            elapsed += duration
            start = end
        return Trajectory(names, tuple(times), tuple(points))

    def validate_trajectory(self, plan):
        if not plan.valid:
            return plan
        try:
            if plan.stamp in self._cancelled:
                raise Rejected("trajectory cancelled")
            if not 0 <= time.monotonic() - plan.stamp <= self.config.get("robot.motion.plan_max_age_s", 2.):
                raise Rejected("stale plan")
            if plan.revision != self.scene.revision:
                raise Rejected("scene changed")
            if math.dist(self._start(), plan.start) > 1e-6:
                raise Rejected("start changed")
            if plan.trajectory != self._build(plan):
                raise Rejected("incomplete or modified trajectory")
        except (Rejected, ValueError, TypeError, OverflowError) as exc:
            return replace(plan, valid=False, reason=str(exc))
        return plan

    def execute_trajectory(self, plan, source) -> RobotState:
        checked = self.validate_trajectory(plan)
        if not checked.valid:
            raise Rejected(checked.reason)
        self._active = plan
        try:
            return self.gateway.execute("arm", plan.trajectory, skill="move_tcp", level=8,
                                        source=source, tcp_target=plan.waypoints[-1])
        finally:
            self._active = None

    def cancel_trajectory(self, plan=None):
        plan = plan or self._active or (self.requests[-1] if self.requests else None)
        if plan:
            self._cancelled.add(plan.stamp)
            if plan is self._active:
                self.gateway.stop("trajectory cancelled")

    def replan(self, plan, *, overflight=False):
        """Try a higher transit only for unconstrained point-to-point requests."""
        if overflight and len(plan.waypoints) == 1 and not plan.contacts and plan.reason.startswith("collision:"):
            start, goal = self._start(), plan.waypoints[0]
            clearance = self.config.require("robot.motion.obstacle_clearance")
            heights = sorted({box.center[2] + box.size[2]/2 + clearance for box in self.scene.objects.values()})
            for z in heights:
                if z <= max(start[2], goal[2]):
                    continue
                detour = self.plan_cartesian_path([(*start[:2], z), (*goal[:2], z), goal],
                                                  plan.speed, plan.yaw)
                if detour.valid:
                    return detour

        return self.plan_cartesian_path(plan.waypoints, plan.speed, plan.yaw, plan.contacts)
