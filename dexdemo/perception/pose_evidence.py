"""Task-local estimates over the current semantic reconstruction, for planning consumers."""
from dataclasses import asdict, dataclass
import json

import numpy as np

from .active_evidence import verify_semantic_evidence
from .active_perception import ActiveConfig, assess
from .reconstruction import digest
from .scene_geometry import observed_states


def _binding(graph, session, atlas, version, region, now_ns):
    states = observed_states(graph, occupancy=atlas, occupancy_version=version, now_ns=now_ns)
    snapshot = atlas.verify(version, now_ns=now_ns)
    if snapshot.calibration != session.calibration:
        raise ValueError("scene_or_calibration_changed")
    state = next((s for s in states if s.instance == session.instance), None)
    if state is None:
        raise ValueError("instance_evidence_unavailable")
    if state.kind == "unknown":
        raise ValueError("unknown_motion_surface_unqualified")
    node = next(n for n in graph.nodes if n.state.instance == session.instance)
    if node.fusion_rejection:
        raise ValueError(node.fusion_rejection)
    if session.latest_rejection:
        raise ValueError(session.latest_rejection)
    if not session.records or not 0 <= now_ns - session.records[0]["stamp_ns"] <= min(
            session.config.max_age_ns, ActiveConfig().max_evidence_age_ns):
        raise ValueError("geometry_evidence_expired")
    semantic = verify_semantic_evidence(graph, session, region)
    if atlas.current is not snapshot or not graph.is_current:
        raise ValueError("pose_evidence_superseded")
    frame = {} if semantic.affordance_frame is None else {"affordance_frame": semantic.affordance_frame}
    return dict(**frame, instance=state.instance, revision=state.revision, geometry_version=state.geometry_version,
                reconstruction_version=session.evidence_version(), semantic_version=semantic.version,
                occupancy_version=version, calibration=session.calibration, base=graph.base,
                clock=graph.clock, scene_version=graph.scene_version, stamp_ns=graph.stamp_ns,
                source=graph.source, task=session.task.id, region=asdict(region), sigma_m=semantic.sigma_m,
                observations=[dict(r["scene_view"], pose_digest=r["pose"]) for r in session.records])


@dataclass(frozen=True)
class PoseEvidence:
    """Immutable content-addressed JSON. Call consume just before using the local model."""
    payload: str
    version: str

    def consume(self, graph, session, atlas, region, *, now_ns):
        if digest(self.payload) != self.version:
            raise ValueError("pose_evidence_digest_changed")
        record = json.loads(self.payload)
        if session._pose_publications.get(record["primitive"]) != self.version:
            raise ValueError("pose_evidence_unpublished")
        binding = _binding(graph, session, atlas, record["occupancy_version"], region, now_ns)
        if (session._pose_publications.get(record["primitive"]) != self.version
                or any(record.get(key) != json.loads(json.dumps(value)) for key, value in binding.items())):
            raise ValueError("pose_evidence_superseded")
        return record


def _registration(surfaces):
    from .open3d_geometry import register_local

    if len(surfaces) < 2:
        return dict(reason="single_view", used_to_transform_points=False)
    measured = register_local(surfaces[-1], surfaces[-2])
    return dict(reason=measured.reason, overlap=measured.overlap, rmse_m=measured.rmse_m,
                used_to_transform_points=False)


def _unpublished(result, reason):
    return dict(method=result["method"], status="unknown", model_scope="visible_surface",
                reason=reason, origin_m=None, direction=None, radius_m=None, observable=[],
                inliers=result["inliers"], residual_m=result["residual_m"], stability=result["stability"])


def _fit_region(points, primitive, lower_m, upper_m, tolerance):
    from .pose_geometry import estimate

    patch = points[np.all((points >= lower_m) & (points < upper_m), axis=1)]
    result = estimate(patch, primitive, "B4", tolerance)
    if primitive == "corner" and result["origin_m"] is not None:
        vertex = np.asarray(result["origin_m"])
        if not np.all((vertex >= lower_m) & (vertex < upper_m)):
            return _unpublished(result, "corner_outside_task_region")
    return result


def estimate_region(graph, session, atlas, occupancy_version, region, primitive, *, now_ns):
    """Estimate only the registered task region with propagated measurement uncertainty."""
    binding = _binding(graph, session, atlas, occupancy_version, region, now_ns)
    tolerance = 3 * binding["sigma_m"]
    result = _fit_region(session.points, primitive, region.lower_m, region.upper_m, tolerance)
    if primitive == "corner" and result["reason"] == "insufficient_physical_corner_evidence":
        from .pose_corner_boundary import estimate_silhouette_corner

        supported = estimate_silhouette_corner(session._admitted_views, session.surfaces,
                                               region.lower_m, region.upper_m, tolerance,
                                               session.depth_ranges)
        if supported is not None:
            result = supported
    extra = {}
    if primitive == "edge":
        from .geometry import DEFAULT_DEPTH_RANGE
        from .pose_boundary import summarize_boundary

        extra["boundary_observations"] = [
            dict(camera_id=view.frame.camera, observation_digest=view.view.observation_digest,
                 mask_digest=view.view.mask_digest,
                 **summarize_boundary(view.frame, view.instance_mask, surface, region.lower_m,
                                      region.upper_m, tolerance, session.depth_ranges.get(
                                          view.frame.camera, DEFAULT_DEPTH_RANGE)))
            for view, surface in zip(session._admitted_views, session.surfaces, strict=True)
        ]
        # The point-set fit has no independent Object Modeling publication
        # that identifies a physical edge. Retain measurements for reobservation.
        result = _unpublished(result, result["reason"] or "physical_edge_publication_required")
    payload = json.dumps(dict(**extra, schema="task-pose-evidence-1", **binding, primitive=primitive,
                              tolerance_m=tolerance, local_registration=_registration(session.surfaces),
                              result=result), sort_keys=True, allow_nan=False)
    evidence = PoseEvidence(payload, digest(payload))
    if _binding(graph, session, atlas, occupancy_version, region, now_ns) != binding:
        raise ValueError("pose_evidence_superseded")
    session._pose_publications[primitive] = evidence.version
    return evidence


def assess_pose(evidence, graph, session, atlas, region, candidates, *, now_ns,
                required_observables=(), **options):
    """Run the SPEC-04 observation policy, with a failed geometry fit as an additional gate."""
    record = evidence.consume(graph, session, atlas, region, now_ns=now_ns)
    result = record["result"]
    missing = set(required_observables).difference(result["observable"])
    return assess(session, atlas, record["occupancy_version"], region, candidates, graph=graph,
                  now_ns=now_ns, pose_unobservable=bool(missing) or result["status"] == "unknown", **options)
