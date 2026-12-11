"""Read-only joint evidence in the observed parent's frame, scoped to a selected part."""
from dataclasses import dataclass
from hashlib import sha256
from typing import Annotated, Literal

import numpy as np
from pydantic import Field, model_validator
from scipy.spatial.transform import Rotation

from dexdemo.core.task_spec import FramePose, Name, Vec3, Wire


class JointReference(Wire):
    schema_version: Literal["joint-reference-1"]
    parent: Name
    part: Name
    frame: Name
    kind: Literal["revolute", "prismatic"]
    axis: Vec3
    origin_m: Vec3 | None = None
    limits: Annotated[list[float], Field(min_length=2, max_length=2)]
    unit: Literal["rad", "m"]

    @model_validator(mode="after")
    def check_parameters(self):
        if (self.frame != self.parent or abs(np.linalg.norm(self.axis)-1.) > 1e-8 or
                self.limits[0] >= self.limits[1] or
                self.unit != ("rad" if self.kind == "revolute" else "m") or
                (self.kind == "revolute" and self.origin_m is None)):
            raise ValueError("invalid_joint_reference")
        return self


class JointSample(Wire):
    stamp_ns: Annotated[int, Field(ge=0)]
    observation_digest: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
    transform: FramePose


class JointStates(Wire):
    schema_version: Literal["joint-states-1"]
    parent: Name
    part: Name
    frame: Name
    clock: Name
    calibration: Name
    sigma_m: Annotated[float, Field(gt=0)]
    sigma_rad: Annotated[float, Field(gt=0)]
    states: Annotated[list[JointSample], Field(min_length=3)]

    @model_validator(mode="after")
    def check_samples(self):
        if (self.frame != self.parent or
                any((s.transform.parent, s.transform.child) != (self.parent, self.part) for s in self.states)
                or any(a.stamp_ns >= b.stamp_ns for a, b in zip(self.states, self.states[1:]))
                or len({s.observation_digest for s in self.states}) != len(self.states)):
            raise ValueError("invalid_joint_state_correspondence")
        return self


@dataclass(frozen=True)
class PartBinding:
    instance: str
    revision: int
    geometry_version: str
    object_publication: str
    camera: str
    local_part: str
    part_mask_digest: str
    semantic_digest: str


def _fit(states):
    t = np.array([s.transform.xyz_m for s in states.states])
    r = Rotation.from_quat([s.transform.xyzw for s in states.states])
    rotations = r * r[0].inv()
    vectors = rotations.as_rotvec()
    tolerance_m = 3 * np.sqrt(2.) * states.sigma_m
    tolerance_rad = 3 * np.sqrt(2.) * states.sigma_rad
    if np.linalg.norm(vectors, axis=1).max() <= tolerance_rad:
        motions = t - t[0]
        _, _, axes = np.linalg.svd(motions, full_matrices=False)
        axis = axes[0]
        coordinates = motions @ axis
        residual = np.linalg.norm(motions - coordinates[:, None] * axis, axis=1)
        angular = np.linalg.norm(vectors, axis=1)
        origin = None
        threshold = tolerance_m
        kind = "prismatic"
    else:
        _, _, axes = np.linalg.svd(vectors, full_matrices=False)
        axis = axes[0]
        coordinates = vectors @ axis
        if np.ptp(coordinates) >= np.pi - tolerance_rad:
            raise ValueError("joint_rotation_wrap_ambiguous")
        fitted = Rotation.from_rotvec(coordinates[:, None] * axis)
        angular = (fitted.inv() * rotations).magnitude()
        # For x' = R x + d, a point c on a fixed hinge satisfies (I - R)c = d.
        lhs = np.eye(3) - fitted.as_matrix()
        rhs = t - fitted.apply(np.repeat(t[:1], len(t), axis=0))
        # The nearest point on the axis to the parent origin fixes the axial gauge.
        origin = np.linalg.lstsq(np.vstack((lhs.reshape(-1, 3), axis)),
                                 np.append(rhs.ravel(), 0.), rcond=None)[0]
        residual = np.linalg.norm(lhs @ origin - rhs, axis=1)
        origin = origin.tolist()
        kind = "revolute"
        threshold = tolerance_rad
    if min(np.diff(sorted(coordinates))) <= threshold:
        raise ValueError("insufficient_distinct_joint_states")
    if max(residual) > tolerance_m or max(angular) > tolerance_rad:
        raise ValueError("inconsistent_joint_motion")
    return dict(kind=kind, axis=axis.tolist(), origin_m=origin,
                limits=None, observed_excursion=float(np.ptp(coordinates)),
                unit="m" if kind == "prismatic" else "rad", axis_sign="unoriented",
                position_residual_max_m=float(max(residual)), rotation_residual_max_rad=float(max(angular)),
                sigma_m=states.sigma_m, sigma_rad=states.sigma_rad,
                states=[dict(stamp_ns=s.stamp_ns, observation_digest=s.observation_digest) for s in states.states])


def joint_parameters(evidence, graph, session, part, *, source, now_ns, diagnostic=False):
    """Consume current part evidence and resolve the producer's pinned artifact on every call.

    The provider is responsible for authorizing the source, associating its physical
    part with this exact PartBinding, and independently resolving the expected SHA256.
    """
    if source not in ("reference", "multi_state"):
        raise ValueError("unsupported_joint_source")
    model = evidence.consume(graph, session, now_ns=now_ns, required_observables=("visible_surface",),
                             diagnostic=diagnostic)
    matches = [p for p in model["parts"] if (p["camera"], p["local_part_id"]) == part
               and p["relation"] == "contained_visible_pixels"]
    if len(matches) != 1:
        raise ValueError("observed_part_required")
    child, = matches
    binding = PartBinding(model["instance"], model["revision"], model["geometry_version"], evidence.version,
                          *part, child["mask_digest"], child["semantic_digest"])
    resolve = getattr(graph._owner._active_evidence, "joint_artifact", None)
    artifact = resolve(binding, source) if callable(resolve) else None
    if artifact is None:
        raise ValueError("joint_axis_and_range_unavailable")
    raw, fingerprint = artifact
    if not isinstance(raw, bytes) or sha256(raw).hexdigest() != fingerprint:
        raise ValueError("joint_artifact_digest_changed")
    data = (JointReference if source == "reference" else JointStates).model_validate_json(raw)
    if (data.parent, data.part) != (model["instance"], child["local_part_id"]):
        raise ValueError("joint_part_binding_changed")
    if source == "reference":
        result = data.model_dump(exclude={"schema_version", "parent", "part", "frame"})
    else:
        if (data.calibration != session.calibration or data.clock != graph.clock or
                not all(0 <= now_ns - s.stamp_ns <= session.config.max_age_ns for s in data.states)):
            raise ValueError("joint_observations_stale_or_uncalibrated")
        result = _fit(data)
    evidence.consume(graph, session, now_ns=now_ns)
    if resolve(binding, source) != artifact:
        raise ValueError("joint_artifact_superseded")
    return dict(**result, qualification=model["qualification"], source=source, artifact_sha256=fingerprint, frame=data.frame,
                object_publication=evidence.version, parent=data.parent, part=data.part,
                status="reference_parameter" if source == "reference" else "observed_motion_hypothesis")
