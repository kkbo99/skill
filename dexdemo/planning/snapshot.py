"""Read-only protocol probe for the legacy Mock workstation."""
import math
import time
from dataclasses import asdict
from uuid import uuid4

from .contracts import GraspRequest, digest
from .validator import validate


def capture(control, request_id):
    cfg = control.config
    if cfg.mode != "mock" or control.robot.mode != "mock":
        raise ValueError("Mock only")
    scene = control.skills.planner.scene
    frame = control.vision.capture_image()
    pose = control.vision.estimate_tweezer_pose(frame)
    state = control.robot.get_state()
    if (not pose["valid"] or not state.connected or not state.estop_ok or control.gateway.latched
            or not 0 <= time.monotonic() - state.stamp <= cfg.require("robot.safety.state_max_age_s")
            or control.hand.tool_held(state) is not False or control.skills.holding != "nothing"):
        raise ValueError("stale or unsafe observation")
    arm = cfg.require("robot.arm.joints")
    hand = cfg.require("robot.hand.joints")
    boxes = {k: {key: list(map(float, v)) for key, v in asdict(box).items()} for k, box in scene.objects.items()}
    snapshot = dict(id="legacy_scene", revision=scene.revision, base_frame=pose["frame_id"],
                    obstacles=boxes, allowed_contacts=[])
    yaw = pose["yaw"] / 2
    return GraspRequest(
        schema_version="1.0", request_id=request_id, mode=cfg.mode, seed=0,
        robot_model={"id": "legacy_gantry", "hash": digest(cfg.data["robot"])},
        tool_model={"id": "mock_tweezers", "hash": digest([scene.sizes["tweezer"], cfg.data["poses"]])},
        config_hash=cfg.digest(), calibration_hash=digest(cfg.data["perception"]),
        joint_mapping_hash=digest([arm, hand]),
        arm=dict(joint_names=arm, positions=[state.joints[j].position for j in arm], unit="m"),
        hand=dict(joint_names=hand, positions=[state.joints[j].position for j in hand], unit="rad"),
        object_pose=dict(parent_frame=pose["frame_id"], child_frame="tweezers_01", timestamp=frame.stamp,
                         source=frame.source, valid=True, xyz=list(pose["position"]),
                         xyzw=[0., 0., math.sin(yaw), math.cos(yaw)]),
        scene={**snapshot, "hash": digest(snapshot)}, required_functions=["stable_hold"],
        budget=dict(max_candidates=1, max_refinements=0, timeout_s=cfg.require("robot.motion.plan_max_age_s")))


def probe(control, client):
    started = time.monotonic()
    request = capture(control, uuid4().hex)
    candidate = client.solve(request)
    return validate(candidate, request, capture(control, request.request_id), started)
