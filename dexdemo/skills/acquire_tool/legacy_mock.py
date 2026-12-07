"""V0.2 fine-grained backend. Motion remains behind the existing gateway."""
import math
import time
from uuid import uuid4

from dexdemo.core.contracts import SkillFailure, ValidatedPlan
from dexdemo.safety import Rejected


class LegacyAcquisition:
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

    def execute_tool_acquisition(self, *, strict=False):
        self._mock_only()
        if not self.pending or self.holding != "nothing" or self.hand.get_tool_state()["held"] is not False:
            raise Rejected("fresh_empty_hand_plan_required")
        (pose, candidate, path), self.pending = self.pending, None
        now = self.vision.estimate_tweezer_pose(self.vision.capture_image())
        if strict and (now["stamp"] <= pose["stamp"] or not 0 <= time.time() - now["stamp"] <= self._m("plan_max_age_s")):
            raise Rejected("stale_observation")
        cfg = self.config.require("poses.acquisition")
        if (not now["valid"] or math.dist(now["position"], pose["position"]) > cfg["position_tolerance"]
                or math.cos(now["yaw"] - pose["yaw"]) < math.cos(cfg["yaw_tolerance"])):
            raise SkillFailure("tool_moved")
        # A GPT round trip may outlive a valid path. Recompute from fresh feedback.
        if not self.planner.validate_trajectory(path).valid:
            if strict:
                raise Rejected("stale_plan")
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


    def plan_acquisition(self):
        self._mock_only()
        refusal = self.gw.auth.refusal(10, self.source)
        if refusal:
            raise Rejected(f"unauthorized: {refusal}")
        candidate = self.plan_tool_acquisition()
        self._plan_id = uuid4().hex
        return {"plan_id": self._plan_id, "candidate": candidate}

    def validate_acquisition(self, proposal):
        self._mock_only()
        if self.gw.latched or not self.pending or proposal["plan_id"] != self._plan_id:
            raise Rejected("invalid_plan")
        pose, candidate, path = self.pending
        if not self.planner.validate_trajectory(path).valid:
            raise Rejected("stale_plan")
        age = time.time() - pose["stamp"]
        if not 0 <= age <= self._m("plan_max_age_s"):
            raise Rejected("stale_observation")
        self._lift_goal = candidate["pregrasp"]
        return ValidatedPlan(self.runtime.active, self._plan_id)

    def execute_checked(self, checked):
        if checked != ValidatedPlan(self.runtime.active, self._plan_id) or not self._plan_id:
            raise Rejected("invalid_plan")
        self._plan_id = None
        return self.execute_tool_acquisition(strict=True)

    def observe_acquisition(self):
        self._mock_only()
        contact = self.hand.verify_tool_grasp()
        frame = self.vision.capture_image()
        tips = self.vision.detect_tweezer_tips(frame)
        state = self.get_world_state()
        return {"contact": contact, "tips": bool(tips.get("both_visible")),
                "fresh": state["fresh"] and 0 <= time.time() - frame.stamp <= self._m("plan_max_age_s"),
                "off_stand": not self.gw.adapter.on_stand,
                "lifted": math.dist(self._tcp(), self._lift_goal) <= self._m("align_tolerance"),
                "stamp": frame.stamp}
