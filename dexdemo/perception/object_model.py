"""Observation-only, instance-bound object evidence, independent of task AFF and Pose."""
from dataclasses import asdict, dataclass
import json
from types import SimpleNamespace

import numpy as np
from scipy.ndimage import distance_transform_edt

from .active_evidence import _observations, _uncertainty
from .pose_geometry import estimate
from .reconstruction import digest
from .rgbd import measured_depth_at
from .scene_geometry import geometry_version
from .semantic_observation import SemanticObservation


def _inputs(graph, session, now_ns):
    if (not graph.is_current or graph.source != "semantic_prediction"
            or graph._owner is not session._scene_owner or graph.source != session.source):
        raise ValueError("current_semantic_scene_required")
    if session.latest_rejection:
        raise ValueError(session.latest_rejection)
    task = session.task.model_dump(mode="json")
    if not task == session._task_content == graph._owner._task_content == graph._owner.task.model_dump(mode="json"):
        raise ValueError("task_content_changed")
    node = next((n for n in graph.nodes if n.state.instance == session.instance), None)
    if (node is None or node.status != "visible" or node.state.revision != session._instance_revision
            or geometry_version(node.observed, node.task_xyz_m) != node.state.geometry_version):
        raise ValueError("instance_evidence_unavailable")
    if node.fusion_rejection:
        raise ValueError(node.fusion_rejection)
    observations = tuple(_observations(graph, session))
    if not all(admission.graph is graph and admission.node is node for admission, _, _ in observations):
        raise ValueError("current_scene_observations_required")
    if (type(now_ns) is not int or not all(0 <= now_ns - admission.view.stamp_ns <=
            min(session.config.max_age_ns, graph._owner.max_age_ns) for admission, _, _ in observations)):
        raise ValueError("object_evidence_expired")
    provider = graph._owner._active_evidence
    resolve = getattr(provider, "semantic_observation", None)
    if not callable(resolve):
        raise ValueError("verified_semantic_observation_required")
    records = []
    semantics = []
    for admission, _, binding in observations:
        sem = resolve(binding)
        if not isinstance(sem, SemanticObservation):
            raise ValueError("verified_semantic_observation_required")
        masks = sem.to_instance_masks(admission.frame, session.calibration)
        if not any(m.local_id == admission.view.local_id and m.label == node.label and
                   np.array_equal(m.mask, admission.instance_mask) for m in masks):
            raise ValueError("semantic_instance_mismatch")
        semantics.append(sem)
        records.append(dict(binding=asdict(binding), local_id=admission.view.local_id, semantic_digest=sem.digest))
    # Uncertainty covers all pixels feeding the base publication, before task selection.
    sigma, calibration = _uncertainty(provider, observations,
                                     SimpleNamespace(lower_m=-np.inf, upper_m=np.inf))
    binding = dict(schema="object-model-1", instance=node.state.instance, revision=node.state.revision,
                   geometry_version=node.state.geometry_version, reconstruction_version=session.evidence_version(),
                   base=graph.base, clock=graph.clock, stamp_ns=graph.stamp_ns, scene_version=graph.scene_version,
                   motion_hypothesis=asdict(node.motion_hypothesis) if node.motion_hypothesis else None,
                   observations=records, calibration_evidence=digest(calibration), sigma_m=sigma,
                   motion=dict(kind=node.state.kind, source="unknown" if node.state.kind == "unknown"
                               else "declared_hypothesis"))
    return binding, observations, semantics


def _foreground(admission, sem, tolerance, depth_range):
    """Pixels in front of the nearest outside-mask pixel, excluding competing objects."""
    frame, mask = admission.frame, admission.instance_mask
    valid = frame.valid & (frame.depth_m >= depth_range.min_m) & (frame.depth_m <= depth_range.max_m)
    if mask.all() or not mask.any():
        return np.zeros(mask.shape, bool)
    nearest = distance_transform_edt(mask, return_distances=False, return_indices=True)
    exterior = tuple(nearest)
    keep = mask & valid & valid[exterior] & (frame.depth_m + tolerance < frame.depth_m[exterior])
    # The nearest observed exterior is unknown where a candidate meets the image edge.
    yy, xx = np.indices(mask.shape)
    border_distance = np.minimum.reduce([yy+1, xx+1, mask.shape[0]-yy, mask.shape[1]-xx])
    keep &= np.hypot(yy-nearest[0], xx-nearest[1]) < border_distance
    for det in sem.detections:
        if sem.queries[det.query_index].role == "object" and det.local_id != admission.view.local_id:
            keep &= ~det.mask
    return keep


def _support(observations, semantics, tolerance, depth_ranges):
    from .geometry import DEFAULT_DEPTH_RANGE

    foreground = [_foreground(a, sem, tolerance, depth_ranges.get(a.frame.camera, DEFAULT_DEPTH_RANGE))
                  for (a, _, _), sem in zip(observations, semantics)]
    for index, (admission, surface, _) in enumerate(observations):
        u, v = surface.uv.T
        consensus = np.zeros(len(u), bool)
        for other, (peer, _, _) in enumerate(observations):
            if (peer.frame.camera == admission.frame.camera or
                    np.linalg.norm(peer.frame.T_base_optical[:3, 3] -
                                   admission.frame.T_base_optical[:3, 3]) <= tolerance):
                continue
            depth = np.where(foreground[other], peer.frame.depth_m, np.nan)
            projected, measured = measured_depth_at(peer.frame, depth, surface.xyz_m)
            consensus |= np.abs(projected-measured) <= tolerance
        yield consensus & foreground[index][v, u]


def _parts(admission, sem, uv):
    parent = admission.node
    u, v = uv.T
    objects = [d for d in sem.detections if sem.queries[d.query_index].role == "object"]
    for child in sem.detections:
        query = sem.queries[child.query_index]
        if query.role != "part" or query.parent != parent.label or not child.mask.any():
            continue
        candidates = [d.local_id for d in objects if sem.queries[d.query_index].label == query.parent
                      and np.all(d.mask[child.mask])]
        support = uv[child.mask[v, u]]
        unique = candidates == [admission.view.local_id]
        if admission.view.local_id in candidates or np.any(child.mask & admission.instance_mask):
            yield dict(parent_instance=parent.state.instance, parent_revision=parent.state.revision,
                       camera=admission.frame.camera, semantic_digest=sem.digest, local_part_id=child.local_id,
                       label=query.label, mask_digest=child.mask_digest, candidate_parent_ids=candidates,
                       relation="contained_visible_pixels" if unique and len(support) else "unknown",
                       supported_uv=support.tolist() if unique else [], mechanism="unknown")


@dataclass(frozen=True)
class ObjectModelEvidence:
    payload: str
    version: str

    def consume(self, graph, session, *, now_ns, required_observables=(), diagnostic=False):
        if digest(self.payload) != self.version or session._object_publication != self.version:
            raise ValueError("object_evidence_unpublished_or_changed")
        record = json.loads(self.payload)
        binding, _, _ = _inputs(graph, session, now_ns)
        if (record["binding_version"] != digest(binding) or not graph.is_current
                or session._object_publication != self.version):
            raise ValueError("object_evidence_superseded")
        if type(diagnostic) is not bool:
            raise ValueError("invalid_diagnostic_mode")
        requested = set(required_observables)
        missing = sorted(requested - set(record["diagnostic_observable"]))
        if missing:
            raise ValueError("missing_observables:" + ",".join(missing))
        if requested and not diagnostic:
            raise ValueError("unqualified_object_surface")
        return record


def publish_object_model(graph, session, *, now_ns, primitive=None):
    """Publish locally observed points and an optional #46 fit, without a full object transform."""
    if primitive not in (None, "plane", "circle", "line", "cylinder"):
        raise ValueError("unsupported_object_model_primitive")
    binding, observations, semantics = _inputs(graph, session, now_ns)
    tolerance = 3 * binding["sigma_m"]
    rows, parts, points = [], [], []
    support = _support(observations, semantics, tolerance, session.depth_ranges)
    for (admission, surface, _), sem, keep in zip(observations, semantics, support, strict=True):
        uv = surface.uv[keep]
        points.append(surface.xyz_m[keep])
        rows.append(dict(camera=admission.frame.camera, local_id=admission.view.local_id,
                         mask_digest=admission.view.mask_digest, semantic_digest=sem.digest,
                         mask_pixels=int(admission.instance_mask.sum()), valid_depth_pixels=len(surface.uv),
                         supported_pixels=len(uv), supported_uv=uv.tolist(),
                         support_rule="foreground_depth_step_and_reprojected_peer",
                         reason=None if len(uv) else "surface_ownership_unconfirmed"))
        parts.extend(_parts(admission, sem, uv))
    xyz = np.concatenate(points)
    observable = ["visible_surface"] if len(xyz) else []
    result = None
    if primitive is not None:
        result = estimate(xyz, primitive, "B4", tolerance)
        observable.extend(result["observable"])
    record = dict(**binding, binding_version=digest(binding), surfaces=rows, parts=parts,
                  primitive=primitive, fit=result, diagnostic_observable=observable, observable=[],
                  qualification="research_only", ownership_method="foreground-peer-r0", scope="mutually_visible_support",
                  joint_parameters=None)
    payload = json.dumps(record, sort_keys=True, allow_nan=False)
    evidence = ObjectModelEvidence(payload, digest(payload))
    if digest(_inputs(graph, session, now_ns)[0]) != record["binding_version"] or not graph.is_current:
        raise ValueError("object_evidence_superseded")
    session._object_publication = evidence.version
    return evidence
