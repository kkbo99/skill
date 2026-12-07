"""v1 Fake profile. Strict JSON, SI units, UTC seconds. No ROS/GPU imports."""
import hashlib
import json
import math
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Id = Annotated[str, Field(pattern=r"^[A-Za-z0-9_-]{1,128}$")]
Hash = Annotated[str, Field(pattern="^[0-9a-f]{64}$")]
Vec3 = Annotated[list[float], Field(min_length=3, max_length=3)]
Positive = Annotated[float, Field(gt=0)]


def digest(data):
    if isinstance(data, BaseModel):
        data = data.model_dump(mode="json")
    raw = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


class Wire(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False, frozen=True)


class Model(Wire):
    id: Id
    hash: Hash


class Pose6D(Wire):
    parent_frame: Id
    child_frame: Id
    timestamp: Positive
    source: Id
    valid: Literal[True]
    xyz: Vec3
    xyzw: Annotated[list[float], Field(min_length=4, max_length=4)]

    @model_validator(mode="after")
    def rotation(self):
        if self.parent_frame == self.child_frame or abs(math.hypot(*self.xyzw) - 1) > 1e-6:
            raise ValueError("invalid frames or quaternion")
        return self


class Joints(Wire):
    joint_names: Annotated[list[Id], Field(min_length=1, max_length=64)]
    positions: list[float]
    unit: Literal["m", "rad"]

    @model_validator(mode="after")
    def dimensions(self):
        if len(set(self.joint_names)) != len(self.joint_names) or len(self.positions) != len(self.joint_names):
            raise ValueError("invalid joint mapping")
        return self


class Obstacle(Wire):
    center: Vec3
    size: Vec3

    @model_validator(mode="after")
    def dimensions(self):
        if min(self.size) <= 0:
            raise ValueError("invalid box")
        return self


class Scene(Wire):
    id: Id
    revision: Annotated[int, Field(ge=0)]
    base_frame: Id
    obstacles: dict[Id, Obstacle]
    allowed_contacts: list[Id]
    hash: Hash


class Budget(Wire):
    max_candidates: Annotated[int, Field(ge=1, le=64)]
    max_refinements: Annotated[int, Field(ge=0, le=32)]
    timeout_s: Annotated[float, Field(gt=0, le=120)]


class GraspRequest(Wire):
    schema_version: Literal["1.0"]
    request_id: Id
    mode: Literal["mock"]
    robot_model: Model
    tool_model: Model
    joint_mapping_hash: Hash
    config_hash: Hash
    calibration_hash: Hash
    arm: Joints
    hand: Joints
    object_pose: Pose6D
    scene: Scene
    required_functions: Annotated[list[Literal["stable_hold"]], Field(min_length=1, max_length=1)]
    budget: Budget
    seed: Annotated[int, Field(ge=0, le=2**32-1)]
    history: Annotated[list[Id], Field(max_length=32)] = Field(default_factory=list)

    @model_validator(mode="after")
    def profile(self):
        if (self.robot_model.id != "legacy_gantry" or self.tool_model.id != "mock_tweezers"
                or self.object_pose.child_frame != "tweezers_01"
                or self.scene.base_frame != self.object_pose.parent_frame
                or len(self.hand.positions) != 6 or len(self.arm.positions) != 3 or self.arm.unit != "m" or self.hand.unit != "rad"
                or set(self.arm.joint_names) & set(self.hand.joint_names)
                or self.scene.hash != digest(self.scene.model_dump(exclude={"hash"}))
                or self.joint_mapping_hash != digest([self.arm.joint_names, self.hand.joint_names])):
            raise ValueError("incompatible_model")
        return self


class Trajectory(Wire):
    group: Literal["arm", "hand"]
    start: Joints
    times_s: Annotated[list[Positive], Field(min_length=1, max_length=128)]
    positions: list[list[float]]

    @model_validator(mode="after")
    def points(self):
        if (len(self.times_s) != len(self.positions)
                or any(a >= b for a, b in zip(self.times_s, self.times_s[1:]))
                or any(len(p) != len(self.start.positions) for p in self.positions)):
            raise ValueError("invalid trajectory")
        return self


class Action(Wire):
    name: Literal["pregrasp", "grasp", "stable_hold", "open", "close", "release"]
    arm: Trajectory | None
    hand: Trajectory | None
    contacts: list[Id]
    attached: bool
    unavailable_reason: Id | None


class Contact(Wire):
    point: Vec3
    normal: Vec3


class Report(Wire):
    physical_verified: Literal[False]
    scope: Literal["wire_roundtrip_only"]
    reason: Literal["no_physics_or_ik"]


class GraspPlan(Wire):
    schema_version: Literal["1.0"]
    plan_id: Id
    request_digest: Hash
    binding: GraspRequest
    backend: Literal["fake"]
    status: Literal["candidate"]
    verification_level: Literal["mock"]
    algorithm_version: Literal["fake-1"]
    T_object_hand: Pose6D | None
    wrist_goal: Pose6D | None
    actions: Annotated[list[Action], Field(min_length=6, max_length=6)]
    contacts: list[Contact]
    validation_report: Report
    evidence_ids: Annotated[list[Id], Field(min_length=1)]
    artifact_hash: Hash
    elapsed_s: Annotated[float, Field(ge=0)]
    valid_for_s: Positive


class Job(Wire):
    job_id: Id
    status: Literal["queued", "running", "failed", "succeeded", "cancelled"]
    plan_id: Id | None
    error: Id | None
