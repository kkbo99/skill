"""High-level manipulation skills. Deterministic inside; the agent decides which one to call next."""
from __future__ import annotations

import math
import time
from dataclasses import asdict

import cv2

from dexdemo.adapters.base import AdapterError
from dexdemo.config import Config, NotConfigured
from dexdemo.hand import HandSkills, MotionIncomplete
from dexdemo.perception.camera import CameraError
from dexdemo.perception.vision import Vision
from dexdemo.planning import MotionPlanner
from dexdemo.safety import Rejected, SafetyGateway, SafetyStop


from dexdemo.core.contracts import SkillSpec as Spec, SkillFailure
from dexdemo.core.registry import Registry
from dexdemo.core.runtime import Runtime
from dexdemo.core.world_state import TaskContext, WorldState


LABEL = {"label": {"type": "string", "description": "battery for a button cell, or a regression ball colour such as red"}}
SPECS: dict[str, Spec] = {
    "plan_tool_acquisition": Spec("Observe stand and plan a fresh functional grasp.", {}, "empty hand",
        "single-use approach plan", "reachable candidate", ("planning_failed", "handle_not_visible"), 10, True),
    "execute_tool_acquisition": Spec("Approach, grip, lift and measure the passive tool.", {}, "fresh plan",
        "tool held", "stable contact and visible tips", ("tool_moved", "tool_grasp_failed"), 60, True, True),
    "verify_tool_grasp": Spec("Sample multi-finger contact.", {}, "none", "monitor grip",
        "stable contact", ("tool_not_held",), 5, True),
    "estimate_tool_tcp": Spec("Update attached tool from measured tips.", {}, "tool held", "TCP updated",
        "valid visual offset", ("tcp_out_of_range",), 5, True),
    "get_robot_status": Spec("Read connection, safety, tweezer and task state.", {}, "none", "nothing changes",
                             "state was read", ("communication_lost",), 5, True),
    "inspect_workspace": Spec("Take a camera image and list detected objects and containers.", {}, "camera available",
                              "nothing changes", "image captured", ("camera_error",), 10, True),
    "locate_target": Spec("Find an object and make it the current target.",
                          {**LABEL, "object_id": {"type": ["string", "null"], "description": "Specific id from inspect_workspace, or null"}},
                          "not carrying an object", "target position stored", "object found with a calibrated position",
                          ("target_not_found", "unknown_label", "camera_not_calibrated"), 10, True),
    "prepare_tweezer": Spec("Confirm the hand holds the tweezers and open them. Never lets go of the tweezers.", {},
                            "tweezers already in the hand; not carrying an object", "tweezers open, slip monitoring on",
                            "contact measured and fingers at the open pose", ("tool_not_held", "carrying_object"), 15, True, True),
    "approach_target": Spec("Move the tips to hover above the current target.", {}, "target located, tweezers prepared",
                            "tips at hover height", "tip feedback at the hover point", ("no_target", "tweezer_not_open"), 40, True, True),
    "fine_align": Spec("Centre the tips over the target using local camera feedback.", {}, "hovering above the target",
                       "tips centred over the target", "two consecutive images within tolerance",
                       ("not_at_target", "not_converged", "only_one_tip_visible", "target_not_found"), 60, True, True),
    "grasp_target": Spec("Descend, re-check alignment and close the tweezers. Must be verified afterwards.", {},
                         "fine_align succeeded since the last arm motion", "tweezers closed at the object",
                         "fingers stopped on something before closing fully",
                         ("not_aligned", "misaligned", "closed_on_nothing", "attempts_exhausted"), 40, True, True),
    "lift_target": Spec("Lift and shift sideways so that verify_grasp can judge the result.", {}, "grasp_target ran",
                        "tips at travel height", "tip feedback at the lifted point", ("nothing_grasped",), 40, False, True),
    "verify_grasp": Spec("Check by camera whether the object is between the tips.", {}, "lift_target succeeded",
                         "carrying state updated", "object seen at the tips and away from the pick-up point",
                         ("object_not_at_tips", "tips_not_visible", "not_lifted"), 10, True),
    "place_target": Spec("Carry the object over a container, lower it, and release pressure.",
                         {"container": {"type": "string", "description": "Container id from inspect_workspace"}},
                         "verify_grasp succeeded", "tweezers open and still held, tips raised", "motions finished by feedback",
                         ("not_carrying", "container_not_found"), 60, False, True),
    "verify_placement": Spec("Check by camera that the object lies in the container.",
                             {**LABEL, "container": {"type": "string", "description": "Container id"}},
                             "not carrying an object", "nothing changes", "object seen inside the container, away from the tips",
                             ("object_not_in_container", "container_not_found", "still_carrying"), 10, True),
    "safe_stop": Spec("Stop everything and hold position. An operator must restart the robot afterwards.",
                      {"reason": {"type": "string"}}, "none", "gateway latched", "stop issued", (), 5, False),
}


for name in ("get_operation_status", "cancel_operation", "get_world_state"):
    params = {} if name == "get_world_state" else {"operation_id": {"type": "string"}}
    SPECS[name] = Spec(name.replace("_", " "), params, "Control available", "report",
                       "Control response", ("unknown_operation",), 5, False)

REGISTRY = Registry(SPECS)


def field_proxy(owner, field):
    return property(lambda self: getattr(getattr(self, owner), field),
                    lambda self, value: setattr(getattr(self, owner), field, value))


class Skills:
    def __init__(self, gateway: SafetyGateway, hand: HandSkills, vision: Vision, config: Config, journal=":memory:"):
        self.gw, self.hand, self.vision, self.config = gateway, hand, vision, config
        self.last_image: bytes | None = None
        self.planner = MotionPlanner(gateway, config) if config.mode == "mock" else None
        self.world = WorldState()
        self.begin_task()
        self.runtime = Runtime(self, REGISTRY, journal)

    holding = field_proxy("world", "holding")
    tip_offset = field_proxy("world", "tip_offset")
    target = field_proxy("task", "target")
    placement = field_proxy("task", "placement")
    attempts = field_proxy("task", "attempts")

    def is_verified(self, name):
        return name in {"verify_tool_grasp", "verify_grasp", "verify_placement"}

    def get_world_state(self):
        state = self.gw.adapter.get_state()
        return self.world.snapshot(state, self.hand.tool_held(state),
                                   self.config.require("robot.safety.state_max_age_s"),
                                   self.gw.latched, self.planner.scene if self.planner else None)

    def begin_task(self) -> None:
        self.task = TaskContext()
        self.pending = None
        self.tool_attempts = 0
        self.align_attempts = 0
        self.released_to = None
        self.target = None               # {"label", "position"}
        self.aligned = self.lifted = False

    def run(self, name, args=None, source="agent", request_id=None):
        return self.runtime.run(name, args, source, request_id)

    def dispatch(self, req, spec, plugin):
        name, args, source = req.name, req.args, req.source
        started = time.monotonic()
        out = {"skill": name, "ok": False, "status": "failed", "reason": None, "retryable": False}
        self.source = source
        self.gw.deadline = started + spec.max_s if spec.moves else None
        try:
            if spec.moves and self.gw.latched:
                raise SafetyStop(self.gw.latched)
            if spec.moves and self.holding != "nothing" and not self.target:
                raise Rejected("payload_without_task")
            if spec.moves and self._battery():
                self._mock_only()
            data = getattr(self, name)(**args) or {}
            if not spec.moves and time.monotonic() - started > spec.max_s:
                raise SkillFailure("skill_timeout")
            out.update(ok=True, status="succeeded", data=data)
        except SkillFailure as e:
            out.update(reason=e.reason, retryable=spec.retry and e.reason != "attempts_exhausted", data=e.data)
        except SafetyStop as e:
            out.update(status="aborted", reason=str(e))
        except (Rejected, NotConfigured) as e:
            out.update(status="rejected", reason=str(e))
        except (MotionIncomplete, CameraError) as e:
            kind = "camera_error" if isinstance(e, CameraError) else "motion_incomplete"
            out.update(reason=f"{kind}: {e}", retryable=spec.retry)
        except Exception as e:           # a bug must not leave the robot moving
            self.gw.stop(f"internal_error: {type(e).__name__}: {e}")
            out.update(status="aborted", reason=f"internal_error: {type(e).__name__}: {e}")
        finally:
            self.gw.deadline = None
        out["duration_s"] = round(time.monotonic() - started, 3)
        return out

    # -- helpers ----------------------------------------------------------
    def _m(self, key: str) -> float:
        return self.config.require(f"robot.motion.{key}")

    def _tcp(self):
        tcp = self.gw.adapter.get_state().tcp
        if tcp is None:
            raise SkillFailure("no_tip_pose_feedback")
        return tcp

    def _battery(self):
        return self.target is not None and self.target["label"] == "battery"

    def _mock_only(self):
        if self.config.mode != "mock" or self.gw.adapter.mode != "mock":
            raise Rejected("V0.2 real motion disabled: unvalidated scene, hand poses and TCP")

    def generate_tool_grasp_candidates(self, pose):
        x, y, z = pose["position"]
        yaw = pose["yaw"]
        for d in self.config.require("poses.acquisition.offsets"):
            gx, gy = x + d * math.cos(yaw), y + d * math.sin(yaw)
            yield {"grasp": (gx, gy, z), "pregrasp": (gx, gy, z + self._m("hover_height")),
                   "yaw": yaw, "frame_id": pose["frame_id"], "stamp": pose["stamp"]}

    def plan_tool_acquisition(self):
        self._mock_only()
        self.pending = None
        if self.holding != "nothing" or self.hand.get_tool_state()["held"] is not False:
            raise Rejected("not_empty_or_unknown")
        if self.tool_attempts >= self.config.require("poses.acquisition.max_attempts"):
            raise SkillFailure("attempts_exhausted")
        self.tool_attempts += 1
        frame = self.vision.capture_image()
        pose = self.vision.estimate_tweezer_pose(frame)
        if not pose["valid"]:
            raise SkillFailure(pose["reason"])
        scene = self.planner.scene
        scene.update("tool_stand", pose["position"])
        scene.update("tweezer", pose["position"])
        cell = self.vision.get_object_pose(frame, "battery")
        if cell["ok"]:
            scene.update("battery", cell["position"])
        choices = list(self.generate_tool_grasp_candidates(pose))
        i = (self.tool_attempts - 1) % len(choices)
        for candidate in choices[i:] + choices[:i]:
            path = self.planner.plan_to_pose(candidate["pregrasp"], self._m("travel_speed"), yaw=pose["yaw"])
            if not path.valid:
                path = self.planner.replan(path, overflight=True)
            if path.valid:
                self.pending = (pose, candidate, path)
                return {**candidate, "planner": "mock", "attempt": self.tool_attempts}
        raise SkillFailure("planning_failed", detail=path.reason)

    def execute_tool_acquisition(self):
        self._mock_only()
        if not self.pending or self.holding != "nothing" or self.hand.get_tool_state()["held"] is not False:
            raise Rejected("fresh_empty_hand_plan_required")
        (pose, candidate, path), self.pending = self.pending, None
        now = self.vision.estimate_tweezer_pose(self.vision.capture_image())
        cfg = self.config.require("poses.acquisition")
        if (not now["valid"] or math.dist(now["position"], pose["position"]) > cfg["position_tolerance"]
                or math.cos(now["yaw"] - pose["yaw"]) < math.cos(cfg["yaw_tolerance"])):
            raise SkillFailure("tool_moved")
        # A GPT round trip may outlive a valid path. Recompute from fresh feedback.
        if not self.planner.validate_trajectory(path).valid:
            path = self.planner.replan(path)
            if not path.valid:
                raise SkillFailure("planning_failed", detail=path.reason)
        self.planner.execute_trajectory(path, self.source)
        self.hand.acquisition_pose("tool_pregrasp", self.source)
        self.gw.adapter.grasp_yaw = candidate["yaw"]
        contacts = ("tool_stand", "tweezer")
        self._move(*candidate["grasp"], fine=True, contacts=contacts, yaw=candidate["yaw"])
        self.hand.acquisition_pose("tool_acquisition", self.source)
        if not self.hand.maintain_tool_grasp():
            self.hand.acquisition_pose("tool_pregrasp", self.source)
            self._move(*candidate["pregrasp"], contacts=contacts)
            raise SkillFailure("tool_grasp_failed")
        self.hand.acquisition_pose("tool_stable_hold", self.source)
        self.planner.scene.attach("tweezer", (0., 0., 0.))
        self._move(*candidate["pregrasp"], contacts=contacts)
        self.verify_tool_grasp()
        return self.estimate_tool_tcp()

    def verify_tool_grasp(self):
        if not self.hand.maintain_tool_grasp():
            raise SkillFailure("tool_not_held")
        return self.hand.get_tool_state()

    def estimate_tool_tcp(self):
        self._mock_only()
        if self.holding != "nothing":
            raise Rejected("carrying_object")
        self.tip_offset = None
        self.verify_tool_grasp()
        frame = self.vision.capture_image()
        tips = self.vision.detect_tweezer_tips(frame)
        if not tips.get("both_visible"):
            raise SkillFailure("two_visible_tips_required")
        nominal = self._tcp()
        actual = self.vision.on_plane(frame, tips["midpoint"], nominal[2])
        if actual is None or not math.dist(actual, nominal) <= self.config.require("poses.acquisition.max_tcp_bias"):
            raise SkillFailure("tcp_out_of_range")
        self.tip_offset = tuple(a-b for a, b in zip(actual, nominal))
        self.planner.scene.attach("tweezer", self.tip_offset)
        return {"nominal_to_tip": self.tip_offset, "frame": self.config.require("robot.frames.base"),
                "stamp": frame.stamp, "model": "mock_fixed_orientation"}

    def _move(self, x: float, y: float, z: float, fine: bool = False, contacts=(), yaw=0.0) -> None:
        self.aligned = self.aligned and fine
        target = (float(x), float(y), float(z))
        if self.gw.latched:
            raise SafetyStop(self.gw.latched)
        if math.dist(self._tcp(), target) < 2e-4:
            return
        if self.planner:
            plan = self.planner.plan_to_pose(target, self._m("fine_speed" if fine else "travel_speed"),
                                             yaw=yaw, contacts=contacts)
            if not plan.valid and not fine and not contacts:
                plan = self.planner.replan(plan, overflight=True)
            if not plan.valid:
                raise SkillFailure("planning_failed", detail=plan.reason)
            after = self.planner.execute_trajectory(plan, self.source)
            if after.tcp is None or math.dist(after.tcp, target) > self._m("align_tolerance"):
                raise MotionIncomplete("planner endpoint mismatch")
            return
        try:
            traj = self.gw.adapter.plan_tcp_move(target, self._m("fine_speed" if fine else "travel_speed"))
        except AdapterError as exc:      # nothing has moved yet
            raise SkillFailure(f"planning_failed: {exc}") from exc
        after = self.gw.execute("arm", traj, skill="move_tcp", level=8, source=self.source, tcp_target=target)
        if after.tcp is None or math.dist(after.tcp, target) > 0.002:
            raise MotionIncomplete(f"tip at {after.tcp}, wanted {target}")

    def _travel(self, x: float, y: float) -> None:
        """Up, across, at travel height."""
        cx, cy, cz = self._tcp()
        h = self._m("travel_height")
        self._move(cx, cy, max(cz, h))
        self._move(x, y, h)

    def _alignment(self) -> dict:
        z = self._tcp()[2]
        e = self.vision.get_alignment_error(self.vision.capture_image(), self.target["label"], self.target["position"], z)
        if not e["ok"]:
            raise SkillFailure(e["reason"])
        if math.dist(e["target"][:2], self.target["position"][:2]) > self.config.get("robot.motion.target_motion_tolerance", .02):
            raise SkillFailure("target_moved")
        return e

    # -- skills -----------------------------------------------------------
    def get_robot_status(self) -> dict:
        s = self.gw.adapter.get_state()
        return {"mode": self.config.mode, "dimensions": self.config.dimensions(), "connected": s.connected, "state_age_s": round(time.monotonic() - s.stamp, 3),
                "estop_ok": s.estop_ok, "safety_stop": self.gw.latched,
                "motion_authorized": self.gw.auth.refusal(8, self.source) is None,
                "tweezer": self.hand.get_tool_state(), "tip_position": s.tcp, "holding": self.holding,
                "grasp_attempts": f"{self.attempts}/{self._m('max_grasp_attempts')}"}

    def inspect_workspace(self) -> dict:
        frame = self.vision.capture_image()
        self.last_image = cv2.imencode(".jpg", frame.image, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()
        objects = []
        for label in [*self.config.require("perception.objects"), "battery"]:
            d = self.vision.detect_object(frame, label)
            objects += [{"label": label, **b} for b in d.get("all", [])]
        return {"designated_container": self.config.get("robot.mock.destination") if self.planner else None,
                "objects": objects, "tweezer": self.vision.estimate_tweezer_pose(frame), "containers": [{"id": k, "px": v["px"]} for k, v in self.vision.detect_containers(frame).items()],
                "image_size": [frame.image.shape[1], frame.image.shape[0]], "source": frame.source, "stamp": frame.stamp,
                "note": "pixel coordinates; the image is attached"}

    def locate_target(self, label: str, object_id: str | None = None) -> dict:
        if self.holding != "nothing":
            raise SkillFailure("carrying_object")
        self.placement = self.released_to = None
        self.target, self.aligned = None, False
        pose = self.vision.get_object_pose(self.vision.capture_image(), label, blob_id=object_id)
        if not pose["ok"]:
            raise SkillFailure(pose["reason"], detection=pose)
        self.target = {"label": label, "position": pose["position"]}
        if label == "battery" and self.planner:
            self.planner.scene.update("battery", pose["position"])
        return {**pose, "tool_held": self.hand.get_tool_state()["held"]}

    def prepare_tweezer(self) -> dict:
        if self.holding != "nothing":
            raise SkillFailure("carrying_object")
        if not self.hand.maintain_tool_grasp():
            raise SkillFailure("tool_not_held", help="plan_tool_acquisition then execute_tool_acquisition")
        self.hand.open_tweezer(self.source)
        if self._battery():
            self.estimate_tool_tcp()
        return self.hand.get_tool_state()

    def approach_target(self) -> dict:
        if not self.target:
            raise SkillFailure("no_target")
        tool = self.hand.get_tool_state()
        if tool["held"] is not True or tool["closure"] is None or tool["closure"] > 0.2 or self.holding != "nothing":
            raise SkillFailure("tweezer_not_open", tweezer=tool)
        x, y, _ = self.target["position"]
        if self._battery():
            if self.tip_offset is None:
                raise SkillFailure("tcp_required")
            x, y = x - self.tip_offset[0], y - self.tip_offset[1]
        self._travel(x, y)
        self._move(x, y, self._m("hover_height"))
        return {"tip_position": self._tcp()}

    def fine_align(self) -> dict:
        self.aligned = False
        if not self.target:
            raise SkillFailure("no_target")
        if self.holding != "nothing" or (self._battery() and self.tip_offset is None):
            raise SkillFailure("not_ready_to_align")
        tip = self._tcp()
        if (math.dist(tip[:2], self.target["position"][:2]) > self.config.get("robot.motion.hover_xy_tolerance", .03)
                or tip[2] > self._m("hover_height") + self.config.get("robot.motion.hover_z_tolerance", .005)):
            raise SkillFailure("not_at_target")
        if self.align_attempts >= self.config.get("robot.motion.max_align_attempts", 4):
            raise SkillFailure("attempts_exhausted")
        self.align_attempts += 1
        good, error = 0, None
        for i in range(int(self._m("align_max_iterations"))):
            error = self._alignment()
            if error["distance"] <= self._m("align_tolerance"):
                good += 1
                if good == 2:
                    self.aligned, self.target["position"] = True, error["target"]
                    return {"error_mm": round(error["distance"] * 1000, 2), "iterations": i + 1}
                continue
            good = 0
            k = min(self._m("align_gain"), self._m("align_max_step") / error["distance"])
            x, y, z = self._tcp()
            self._move(x + k * error["error"][0], y + k * error["error"][1], z, fine=True)
        raise SkillFailure("not_converged", error_mm=round(error["distance"] * 1000, 2))

    def grasp_target(self) -> dict:
        if not self.aligned or self.holding != "nothing":
            raise SkillFailure("not_aligned")
        if self.attempts >= int(self._m("max_grasp_attempts")):
            raise SkillFailure("attempts_exhausted")
        refusal = self.gw.auth.refusal(9, self.source)
        if refusal:                      # approaching is level 8; grasping is its own level
            raise Rejected(f"unauthorized: {refusal}")
        self.attempts += 1
        x, y, hover = self._tcp()
        contacts = ("battery",) if self._battery() else ()
        z = self.target["position"][2] if self._battery() else self._m("grasp_height")
        self._move(x, y, z, fine=True, contacts=contacts)
        error = None
        try:
            error = self._alignment()
        except SkillFailure as e:
            reason = e.reason
        if error is None or error["distance"] > 2 * self._m("align_tolerance"):
            self._move(x, y, hover, fine=True, contacts=contacts)
            self.aligned = False
            raise SkillFailure("misaligned", detail=reason if error is None else round(error["distance"] * 1000, 2))
        self.aligned, self.lifted, self.holding = False, False, "maybe"
        closure = self.hand.closure(self.hand.close_tweezer(self.source))
        if closure > 0.97:
            self.hand.release_pressure(self.source)
            self._move(x, y, hover, fine=True, contacts=contacts)
            self.holding = "nothing"
            raise SkillFailure("closed_on_nothing", closure=round(closure, 2))
        if self._battery():
            # Include possible payload volume during proof lift, before declaring success.
            self.planner.scene.attach("battery", self.tip_offset)
        return {"closure": round(closure, 2), "attempt": self.attempts, "note": "contact only; lift and verify next"}

    def lift_target(self) -> dict:
        if self.holding != "maybe" or self.lifted:
            raise SkillFailure("nothing_grasped")
        x, y, _ = self._tcp()
        h, shift = self._m("travel_height"), self._m("lift_shift")
        lo, hi = self.config.require("robot.limits.workspace.min")[0], self.config.require("robot.limits.workspace.max")[0]
        self._move(x, y, h)
        self._move(x + (shift if x < (lo + hi) / 2 else -shift), y, h)
        self.lifted = True
        return {"tip_position": self._tcp()}

    def verify_grasp(self) -> dict:
        if not self.lifted or not self.target:
            raise SkillFailure("not_lifted")
        v = self.vision.verify_grasp(self.vision.capture_image(), self.target["label"], self.target["position"], self._tcp()[2])
        if v["grasped"] is None:
            raise SkillFailure(v["reason"])
        self.holding = "object" if v["grasped"] else "nothing"
        if not v["grasped"]:
            self.lifted = False
            if self._battery():
                self.planner.scene.detach("battery", self.target["position"])
            raise SkillFailure(v["reason"], hint="re-observe the workspace before another attempt")
        if self._battery():
            self.planner.scene.attach("battery", self.tip_offset)
        return v

    def place_target(self, container: str) -> dict:
        if self.holding != "object":
            raise SkillFailure("not_carrying")
        frame = self.vision.capture_image()
        box = self.vision.detect_containers(frame).get(container)
        if box is None:
            raise SkillFailure("container_not_found")
        plane = self.config.require("perception.battery.table_z" if self._battery() else "perception.object_center_height")
        p = self.vision.on_plane(frame, box["px"], plane)
        if p is None:
            raise SkillFailure("camera_not_calibrated")
        if self._battery():
            p = (p[0]-self.tip_offset[0], p[1]-self.tip_offset[1])
        self._travel(p[0], p[1])
        if self._battery():
            check = self.vision.verify_grasp(self.vision.capture_image(), "battery",
                                             self.target["position"], self._tcp()[2])
            if not check["grasped"]:
                self.gw.stop("battery_transport_unverified")
                raise SafetyStop("battery_transport_unverified")
        self._move(p[0], p[1], self._m("place_height"))
        self.hand.release_pressure(self.source)
        self.holding, self.lifted = "nothing", False
        self.released_to = (self.target["label"], container)
        if self._battery():
            self.planner.scene.detach("battery", (p[0]+self.tip_offset[0], p[1]+self.tip_offset[1],
                                                   self.target["position"][2]))
        self._move(p[0], p[1], self._m("travel_height"))
        lo = self.config.require("robot.limits.workspace.min")[0]
        self._move(max(lo, p[0] - 0.08), p[1], self._m("travel_height"))   # clear the camera's view
        return {"container": container, "tweezer": self.hand.get_tool_state()}

    def verify_placement(self, label: str, container: str) -> dict:
        self.placement = None
        if self.holding != "nothing":
            raise SkillFailure("still_carrying")
        if (self._battery() or label == "battery") and (self.released_to != (label, container) or not self.hand.verify_tool_grasp()):
            raise SkillFailure("battery_release_not_verified")
        v = self.vision.verify_placement(self.vision.capture_image(), label, container)
        if not v["placed"]:
            raise SkillFailure(v["reason"])
        self.placement = {"label": label, "container": container, "source": v["source"], "stamp": v["stamp"]}
        return v

    def safe_stop(self, reason: str) -> dict:
        self.hand.safe_stop(reason)
        return {"latched": self.gw.latched}


def tool_schemas() -> list[dict]:
    return REGISTRY.schemas()


def spec_table() -> dict:
    return {k: asdict(v) for k, v in SPECS.items()}
