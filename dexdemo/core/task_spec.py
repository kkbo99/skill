"""Versioned functional task data for planners that cannot authorize motion."""
import hashlib
import json
import math
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Wire(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False, frozen=True)


Name = Annotated[str, Field(min_length=1)]
Vec3 = Annotated[list[float], Field(min_length=3, max_length=3)]
Kind = Literal["rigid", "revolute", "prismatic", "compliant"]


class FramePose(Wire):
    """T_parent_child maps metres in child coordinates to parent coordinates."""

    parent: Name
    child: Name
    xyz_m: Vec3
    xyzw: Annotated[list[float], Field(min_length=4, max_length=4)]

    @model_validator(mode="after")
    def check_rotation(self):
        if self.parent == self.child or abs(math.hypot(*self.xyzw) - 1) > 1e-8:
            raise ValueError("invalid frame pair or rotation quaternion")
        return self

    def to_parent(self, point: Vec3):
        x, y, z, w = self.xyzw
        px, py, pz = point
        tx, ty, tz = 2*(y*pz-z*py), 2*(z*px-x*pz), 2*(x*py-y*px)
        ox, oy, oz = self.xyz_m
        return [ox+px+w*tx+y*tz-z*ty, oy+py+w*ty+z*tx-x*tz, oz+pz+w*tz+x*ty-y*tx]


class ObjectState(Wire):
    instance: Name
    part: Name | None = None
    kind: Kind
    source: Literal["observed", "oracle", "assumed", "unknown"]
    revision: Annotated[int, Field(ge=0)]
    pose: FramePose | None = None
    geometry_version: Name | None = None
    observed_at_s: Annotated[float, Field(ge=0)] | None = None
    position_std_m: Annotated[float, Field(ge=0)] | None = None
    mass_kg: Annotated[float, Field(gt=0)] | None = None
    friction: Annotated[float, Field(ge=0)] | None = None
    physics_source: Literal["measured", "asset", "assumed"] | None = None
    joint_axis: Vec3 | None = None
    joint_range: Annotated[list[float], Field(min_length=2, max_length=2)] | None = None

    @model_validator(mode="after")
    def check_model(self):
        if self.source == "unknown":
            if self.pose is not None:
                raise ValueError("unknown pose must be omitted")
        elif self.pose is None or self.pose.child != (self.part or self.instance):
            raise ValueError("known pose requires matching instance or part frame")
        articulated = self.kind in ("revolute", "prismatic")
        if articulated and self.source != "unknown" and (self.joint_axis is None or self.joint_range is None):
            raise ValueError("articulated models need an axis and range")
        if self.joint_axis is not None and (not articulated or abs(math.hypot(*self.joint_axis)-1) > 1e-8):
            raise ValueError("articulated axis must be unit length")
        if self.joint_range is not None and (not articulated or self.joint_range[0] > self.joint_range[1]):
            raise ValueError("invalid joint range")
        if (self.mass_kg is not None or self.friction is not None) and self.physics_source is None:
            raise ValueError("physical values need provenance")
        return self


class UnknownMotionState(Wire):
    """Observation-only sidecar. The ARCH-01 1.0 planner accepts ObjectState only."""

    schema_version: Literal["observed-state-1"] = "observed-state-1"
    instance: Name
    revision: Annotated[int, Field(ge=0)]
    geometry_version: Name
    observed_at_s: Annotated[float, Field(ge=0)]
    kind: Literal["unknown"] = "unknown"
    source: Literal["unknown"] = "unknown"
    pose: None = None

    def as_planning_state(self):
        raise ValueError("unknown_motion_kind")


def read_observed_state(data: dict) -> ObjectState | UnknownMotionState:
    """A version discriminator cannot be dropped when decoding a newer wire record."""
    if "schema_version" in data:
        return UnknownMotionState.model_validate(data)
    return ObjectState.model_validate(data)


class AffordanceRegion(Wire):
    frame: Name
    region: Name
    action: Name
    contact_policy: Literal["allowed", "forbidden"]
    points_m: list[Vec3] = Field(default_factory=list)
    normals: list[Vec3] = Field(default_factory=list)
    evidence: Name
    confidence: Annotated[float, Field(ge=0, le=1)] | None = None

    @model_validator(mode="after")
    def check_vectors(self):
        if len(self.points_m) != len(self.normals) or any(abs(math.hypot(*n)-1) > 1e-8 for n in self.normals):
            raise ValueError("affordance points and unit normals must pair")
        return self


class Predicate(Wire):
    kind: Literal["held", "inside", "joint_min", "tool_gap_max"]
    subject: Name
    reference: Name | None = None
    unit: Literal["bool", "rad", "m"]
    value: float | None = None

    @model_validator(mode="after")
    def check_value(self):
        if self.kind in ("held", "inside"):
            if self.unit != "bool" or self.value is not None or (self.kind == "inside") != (self.reference is not None):
                raise ValueError("invalid Boolean predicate")
        elif self.value is None or self.reference is not None or self.unit == "bool":
            raise ValueError("numeric predicate requires an SI threshold")
        elif self.kind == "tool_gap_max" and (self.unit != "m" or self.value < 0):
            raise ValueError("tool gap must be nonnegative metres")
        return self


class TaskSpec(Wire):
    schema_version: Literal["1.0"] = "1.0"
    id: Name
    action: Literal["grasp", "rigid", "revolute", "prismatic", "compliant"]
    goals: Annotated[list[Predicate], Field(min_length=1)]
    preconditions: list[Predicate] = Field(default_factory=list)
    timeout_s: Annotated[float, Field(gt=0)]


class PlanRequest(Wire):
    schema_version: Literal["1.0"] = "1.0"
    task: TaskSpec
    target: ObjectState
    affordances: list[AffordanceRegion] = Field(default_factory=list)
    scene_version: Name
    robot_version: Name
    arm_names: list[Name]
    arm_rad: list[float]
    hand_names: list[Name]
    hand_rad: list[float]
    captured_at_s: Annotated[float, Field(ge=0)]

    @model_validator(mode="after")
    def check_binding(self):
        if self.task.action not in ("grasp", self.target.kind):
            raise ValueError("task action does not match the target model")
        names = self.arm_names + self.hand_names
        if (not self.arm_names or not self.hand_names or len(names) != len(set(names))
                or len(self.arm_names) != len(self.arm_rad) or len(self.hand_names) != len(self.hand_rad)):
            raise ValueError("invalid joint ordering")
        if any(region.frame not in (self.target.instance, self.target.part) for region in self.affordances):
            raise ValueError("affordance must use the target instance or part frame")
        for predicate in self.task.goals + self.task.preconditions:
            if predicate.subject != self.target.instance:
                raise ValueError("predicate subject must match the request target")
            if predicate.kind == "joint_min" and (self.target.kind, predicate.unit) not in (
                ("prismatic", "m"), ("revolute", "rad")
            ):
                raise ValueError("joint goal units must match the target model")
            if predicate.kind == "tool_gap_max" and self.target.kind != "compliant":
                raise ValueError("tool gap requires a compliant target")
        return self

    def binding(self):
        data = self.model_dump(mode="json", exclude={"captured_at_s"})
        return hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


class JointPath(Wire):
    positions: Annotated[list[list[float]], Field(min_length=2)]
    times: Annotated[list[float], Field(min_length=2)]

    @model_validator(mode="after")
    def check_timing(self):
        width = len(self.positions[0])
        if (not width or any(len(row) != width for row in self.positions)
                or len(self.times) != len(self.positions) or self.times[0] != 0.
                or any(a >= b for a, b in zip(self.times, self.times[1:]))):
            raise ValueError("invalid timed joint path")
        return self


class GraspProgram(Wire):
    transit: JointPath
    approach: JointPath
    lift: JointPath
    initial_hand: list[float]
    opening: list[float]
    grip: list[float]
    palm_target: list[list[float]]
    palm_pose: FramePose


class PlanResult(Wire):
    schema_version: Literal["1.0"] = "1.0"
    request_binding: Name
    captured_at_s: Annotated[float, Field(ge=0)]
    candidate: GraspProgram | None = None
    failure: Name | None = None

    @model_validator(mode="after")
    def check_outcome(self):
        if (self.candidate is None) == (self.failure is None):
            raise ValueError("expected a candidate or a failure")
        return self

    @classmethod
    def for_request(cls, request, *, candidate=None, failure=None):
        return cls(request_binding=request.binding(), captured_at_s=request.captured_at_s,
                   candidate=candidate, failure=failure)

    def require_current(self, snapshot, now_s):
        if not 0 <= now_s - self.captured_at_s <= snapshot.task.timeout_s:
            raise ValueError("expired plan")
        if not 0 <= now_s - snapshot.captured_at_s <= snapshot.task.timeout_s:
            raise ValueError("expired current snapshot")
        if self.request_binding != snapshot.binding():
            raise ValueError("planning snapshot changed")
