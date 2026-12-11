"""Verify trusted AFF and calibration publications against admitted L3 evidence."""
from dataclasses import asdict, dataclass, fields
import re
from typing import Protocol

import numpy as np

from dexdemo.core.task_spec import AffordanceRegion, PlanRequest

from .reconstruction import EMPTY, digest
from .rgbd import array_digest, observation_digest
from .scene_geometry import geometry_version
from .uncertainty import NoiseModel, propagate


@dataclass(frozen=True)
class ObservationBinding:
    """Identify one calibrated acquisition, including actual geometry and input pixels."""

    calibration: str
    camera: str
    base: str
    clock: str
    scene_version: str
    times_ns: tuple[int, int, int]
    observation_id: str
    observation_digest: str
    mask_digest: str
    intrinsics: str
    pose: str
    image_size: tuple[int, int]


@dataclass(frozen=True)
class AffordanceBinding:
    task_digest: str
    scene_stamp_ns: int
    instance: str
    revision: int
    geometry_version: str
    region_id: str
    observation: ObservationBinding


@dataclass(frozen=True)
class PlanAffordanceFrame:
    """Measured object/part frame supplied by the trusted AFF/acquisition provider."""
    request: PlanRequest
    pose_stamp_ns: int
    transform_source: str
    part_revision: int | None


@dataclass(frozen=True)
class AffordancePublication:
    binding: AffordanceBinding
    affordance: AffordanceRegion
    margin_m: float
    frame: PlanAffordanceFrame | None = None

    @classmethod
    def from_plan_request(cls, binding, request, *, margin_m, pose_stamp_ns, transform_source,
                          part_revision=None):
        """Select the actual ARCH-01 region and verify its measured transform before publishing."""
        request = PlanRequest.model_validate(request.model_dump(mode="json"))
        regions = [r for r in request.affordances if r.region == binding.region_id]
        if len(regions) != 1:
            raise ValueError("unique_plan_affordance_required")
        frame = PlanAffordanceFrame(request, pose_stamp_ns, transform_source, part_revision)
        publication = cls(binding, regions[0], margin_m, frame)
        publication.in_base()
        return publication

    def in_base(self):
        """Return the physical base-frame points/normals, task ROI and transform provenance."""
        from .active_perception import TaskRegion

        aff = AffordanceRegion.model_validate(self.affordance.model_dump(mode="json"))
        binding = self.binding
        observation = binding.observation
        trace = None
        if self.frame is not None:
            from scipy.spatial.transform import Rotation

            frame = self.frame
            request = PlanRequest.model_validate(frame.request.model_dump(mode="json"))
            state = request.target
            pose = state.pose
            matches = [r for r in request.affordances if r.region == binding.region_id]
            if (matches != [aff] or aff.action != request.task.action
                    or digest(request.task.model_dump(mode="json")) != binding.task_digest
                    or request.scene_version != observation.scene_version
                    or (state.instance, state.revision, state.geometry_version) != (
                        binding.instance, binding.revision, binding.geometry_version)):
                raise ValueError("plan_affordance_binding_mismatch")
            if state.source != "observed" or pose is None:
                raise ValueError("measured_object_or_part_pose_required")
            if (pose.parent, pose.child) != (observation.base, aff.frame):
                raise ValueError("affordance_transform_frame_mismatch")
            if (type(frame.pose_stamp_ns) is not int or frame.pose_stamp_ns != observation.times_ns[1]
                    or state.observed_at_s != frame.pose_stamp_ns / 1e9):
                raise ValueError("affordance_transform_time_mismatch")
            if not isinstance(frame.transform_source, str) or not frame.transform_source.strip():
                raise ValueError("affordance_transform_provenance_required")
            if ((state.part is None and frame.part_revision is not None)
                    or (state.part is not None and (
                        type(frame.part_revision) is not int or frame.part_revision < 0))):
                raise ValueError("affordance_part_revision_mismatch")
            if not aff.points_m:
                raise ValueError("measured_affordance_points_required")
            rotation = Rotation.from_quat(pose.xyzw)
            points = rotation.apply(aff.points_m) + pose.xyz_m
            normals = rotation.apply(aff.normals)
            trace = dict(from_frame=aff.frame, to_frame=observation.base, unit="m", clock=observation.clock,
                         pose_stamp_ns=frame.pose_stamp_ns, transform_source=frame.transform_source,
                         pose=pose.model_dump(mode="json"), part=state.part, part_revision=frame.part_revision,
                         plan_binding=request.binding(), input_affordance=aff.model_dump(mode="json"),
                         observation=asdict(observation))
            aff = aff.model_copy(update=dict(frame=observation.base, points_m=points.tolist(),
                                             normals=normals.tolist()))
        region = TaskRegion.from_affordance(aff, base=observation.base, margin_m=self.margin_m)
        return aff, region, trace


@dataclass(frozen=True)
class CalibratedObservation:
    binding: ObservationBinding
    artifact: str
    artifact_sha256: str
    model: NoiseModel


class ActiveEvidenceProvider(Protocol):
    """Composition-root dependency backed by independently verified publications.

    Resolve exact bindings against the AFF producer and calibration/acquisition
    records. The calibration source verifies artifact bytes against its digest
    and the measured camera intrinsics, image size and pose for this acquisition
    before publishing a complete noise model. Missing records return None.
    """

    def affordance(self, binding: AffordanceBinding) -> AffordancePublication | None: ...

    def calibration(self, binding: ObservationBinding) -> CalibratedObservation | None: ...


@dataclass(frozen=True)
class VerifiedSemanticEvidence:
    sigma_m: float
    affordance: AffordanceRegion
    version: str
    affordance_frame: dict | None = None


def _observations(graph, session):
    admitted = session._admitted_views
    if not admitted:
        raise ValueError("scene_evidence_required")
    if len(admitted) != len(session.records) or len(admitted) != len(session.surfaces):
        raise ValueError("scene_observation_mismatch")
    for admission, record, surface in zip(admitted, session.records, session.surfaces):
        original, node, view, frame = admission.graph, admission.node, admission.view, admission.frame
        if (original._owner is not graph._owner
                or not any(item is node for item in original.nodes)
                or node.state.instance != session.instance
                or not any(item is view for item in node.view_evidence)
                or admission.calibration != session.calibration
                or digest(record) != admission.record_digest
                or record["scene_view"] != dict(instance_revision=node.state.revision, **asdict(view))
                or view.mask_digest != array_digest(admission.instance_mask)
                or view.observation_digest != observation_digest(frame)
                or geometry_version(surface, EMPTY) != record["visible_geometry"]):
            raise ValueError("scene_observation_mismatch")
        binding = ObservationBinding(
            admission.calibration, frame.camera, frame.base, frame.clock, frame.scene_version,
            frame.times_ns, record["observation"], view.observation_digest, view.mask_digest,
            digest(frame.K, frame.valid.shape), digest(frame.T_base_optical), frame.valid.shape[::-1],
        )
        yield admission, surface, binding


def _affordance(provider, graph, node, observations, region, task_digest):
    for admission, _, observation in observations:
        if admission.graph is not graph or admission.node is not node:
            continue
        binding = AffordanceBinding(task_digest, graph.stamp_ns, node.state.instance, node.state.revision,
                                    node.state.geometry_version, region.id, observation)
        publication = provider.affordance(binding)
        if not isinstance(publication, AffordancePublication) or publication.binding != binding:
            continue
        if not isinstance(publication.affordance, AffordanceRegion):
            continue
        try:
            affordance, expected, trace = publication.in_base()
            if trace and (publication.frame.request.target.kind != node.state.kind
                          or trace["part"] != getattr(node.state, "part", None)):
                continue
        except (TypeError, ValueError):
            continue
        if expected == region:
            return binding, affordance, float(publication.margin_m), trace
    raise ValueError("task_region_provenance_unavailable")


def _uncertainty(provider, observations, region):
    max_sigma = 0.
    evidence = []
    for admission, surface, binding in observations:
        publication = provider.calibration(binding)
        if (not isinstance(publication, CalibratedObservation) or publication.binding != binding
                or not isinstance(publication.artifact, str) or not publication.artifact.strip()
                or not isinstance(publication.artifact_sha256, str)
                or not re.fullmatch(r"[0-9a-f]{64}", publication.artifact_sha256)
                or not isinstance(publication.model, NoiseModel) or not publication.model.known):
            raise ValueError("calibration_evidence_unavailable")
        calibration = publication.model
        components = tuple(getattr(calibration, field.name) for field in fields(calibration))
        try:
            model = NoiseModel(*components)
        except ValueError as error:
            raise ValueError("calibration_uncertainty_invalid") from error
        if not any(np.any(value) for value in components):
            raise ValueError("calibration_uncertainty_invalid")
        in_region = np.all((surface.xyz_m >= region.lower_m) & (surface.xyz_m < region.upper_m), axis=1)
        if np.any(in_region):
            covariances = propagate(admission.frame, surface.uv[in_region], model)
            if not np.isfinite(covariances).all():
                raise ValueError("calibration_uncertainty_invalid")
            largest = np.linalg.eigvalsh(covariances)[:, -1]
            if not np.all(np.isfinite(largest) & (largest > 0.)):
                raise ValueError("calibration_uncertainty_invalid")
            # Bound the worst measured marginal without averaging correlated views.
            max_sigma = max(max_sigma, float(np.sqrt(largest.max())))
        evidence.append((asdict(binding), publication.artifact, publication.artifact_sha256, digest(*components)))
    if max_sigma <= 0.:
        raise ValueError("calibration_uncertainty_invalid")
    return max_sigma, evidence


def verify_semantic_evidence(graph, session, region) -> VerifiedSemanticEvidence:
    """Derive the ROI and uncertainty from current, graph-bound RGB-D evidence."""
    if not graph.is_current:
        raise ValueError("scene_frame_stale")
    owner = graph._owner
    if (graph.source != "semantic_prediction" or session.source != graph.source
            or session._scene_owner is not owner):
        raise ValueError("scene_evidence_required")
    provider = owner._active_evidence
    if provider is None:
        raise ValueError("semantic_evidence_provider_unavailable")
    task = session.task.model_dump(mode="json")
    if not task == session._task_content == owner._task_content == owner.task.model_dump(mode="json"):
        raise ValueError("task_content_changed")
    if (region.source, region.base, region.action) != ("affordance", graph.base, session.task.action):
        raise ValueError("task_region_provenance_unavailable")
    if session.current_reason:
        raise ValueError(session.current_reason)
    node = next((item for item in graph.nodes if item.state.instance == session.instance), None)
    if (node is None or node.status != "visible" or node.state.revision != session._instance_revision
            or geometry_version(node.observed, node.task_xyz_m) != node.state.geometry_version):
        raise ValueError("instance_evidence_unavailable")
    observations = tuple(_observations(graph, session))
    if not any(admission.graph is graph and admission.node is node for admission, _, _ in observations):
        raise ValueError("current_scene_observation_required")
    session_version = session.evidence_version()
    task_digest = digest(task)
    published = _affordance(provider, graph, node, observations, region, task_digest)
    sigma, calibrations = _uncertainty(provider, observations, region)
    if published != _affordance(provider, graph, node, observations, region, task_digest):
        raise ValueError("affordance_publication_superseded")
    binding, affordance, margin, trace = published
    if not graph.is_current or session_version != session.evidence_version():
        raise ValueError("semantic_evidence_binding_changed")
    version = digest("active-semantic-evidence-1", session_version, asdict(binding),
                     affordance.model_dump(mode="json"), margin, calibrations, sigma)
    if trace is not None:
        version = digest("active-semantic-affordance-frame-1", version, trace)
    return VerifiedSemanticEvidence(sigma, affordance, version, trace)
