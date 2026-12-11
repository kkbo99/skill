"""Task-scoped reconstruction sessions and observation-only geometry selection."""
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
import json
import platform
from importlib.metadata import version

import numpy as np
from scipy.spatial import cKDTree

from dexdemo.core.task_spec import TaskSpec
from .geometry import DEFAULT_DEPTH_RANGE, DepthRange, MetricDepthError, TaskReconstruction, reconstruct
from .rgbd import RGBDFrame, array_digest, observation_digest
from .scene_geometry import SceneFrame, SceneNode, ViewEvidence, geometry_version


EMPTY = np.empty((0, 3))
ALGORITHM = "task-reconstruction-1"


def digest(*values):
    result = sha256()
    for value in values:
        if isinstance(value, np.ndarray):
            array = np.ascontiguousarray(value)
            header = [array.dtype.str, array.shape]
            data = array.tobytes()
        else:
            header = None
            data = json.dumps(value, sort_keys=True, allow_nan=False).encode()
        result.update(json.dumps([header, len(data)]).encode())
        result.update(data)
    return result.hexdigest()


@dataclass(frozen=True)
class ReconstructionConfig:
    backend: str = "representative"
    voxel_m: float = .005
    truncation_m: float = .015
    weight_threshold: float = .5
    max_voxels: int = 50_000
    max_samples: int = 150_000
    max_blocks: int = 256
    max_views: int = 6
    max_age_ns: int = 500_000_000
    roi_m: tuple | None = None

    def __post_init__(self):
        if (self.backend not in {"first_hit", "centroid", "representative", "tsdf"}
                or not np.isfinite((self.voxel_m, self.truncation_m, self.weight_threshold)).all()
                or not .001 <= self.voxel_m <= .03 or self.truncation_m <= 0 or self.weight_threshold <= 0
                or any(type(x) is not int or x <= 0 for x in
                       (self.max_voxels, self.max_samples, self.max_blocks, self.max_views, self.max_age_ns))):
            raise ValueError("invalid reconstruction method or budget")
        if self.roi_m is not None:
            roi = np.asarray(self.roi_m, dtype=float)
            if roi.shape != (2, 3) or not np.isfinite(roi).all() or not np.all(roi[0] < roi[1]):
                raise ValueError("ROI requires finite ordered base-frame bounds")
            object.__setattr__(self, "roi_m", tuple(map(tuple, roi.tolist())))

    @classmethod
    def resolve(cls, settings, instance, region):
        """Explicit task defaults, object overrides, then object-local ROI overrides."""
        values = dict(settings.get("task", {}))
        entry = settings.get("objects", {}).get(instance, {})
        values.update(entry.get("defaults", {}))
        if region is not None:
            values.update(entry["regions"][region])
        return cls(**values)


@dataclass(frozen=True)
class Update:
    reason: str | None
    geometry_version: str | None = None


@dataclass(frozen=True)
class _AdmittedSceneView:
    graph: SceneFrame
    node: SceneNode
    view: ViewEvidence
    frame: RGBDFrame
    calibration: str
    record_digest: str
    instance_mask: np.ndarray


class ReconstructionSession:
    """An in-memory session bound to one task target and calibration version."""

    def __init__(self, task, instance, calibration, config, *, depth_ranges=None,
                 source="semantic_prediction"):
        if (instance not in {goal.subject for goal in task.goals}
                or not isinstance(calibration, str) or not calibration.strip()
                or source not in {"semantic_prediction", "oracle_fixture", "test_fixture"}):
            raise ValueError("reconstruction requires a task target, calibration and explicit source")
        self.task = task
        self._task_content = task.model_dump(mode="json")
        self.instance = instance
        self.calibration = calibration
        self.config = config
        self.source = source
        self.depth_ranges = {} if depth_ranges is None else dict(depth_ranges)
        self.records = []
        self.surfaces = []
        self.origins = []
        self._content = set()
        self._intrinsics = {}
        self._binding = None
        self._invalid_reason = None
        self._latest_rejection = None
        self._scene_owner = None
        self._instance_revision = None
        self._object_publication: str | None = None
        self._pose_publications: dict[str, str] = {}
        self._admitted_views: list[_AdmittedSceneView] = []
        self._points = EMPTY
        self.volume = None
        if config.backend == "tsdf":
            from .open3d_geometry import TSDFVolume
            self.volume = TSDFVolume(config.voxel_m, config.truncation_m, config.weight_threshold, config.max_blocks)
        else:
            self._engine = TaskReconstruction(task, config.voxel_m, config.max_voxels, config.backend,
                                              config.max_samples)

    def _reject(self, reason, *, invalidate=False):
        self._latest_rejection = reason
        if invalidate:
            self._invalid_reason = reason
        return Update(reason)

    @property
    def current_reason(self):
        if self._invalid_reason is not None:
            return self._invalid_reason
        if self._scene_owner is not None:
            graph = self._scene_owner.current_frame
            if graph is None:
                self._reject("scene_changed", invalidate=True)
            else:
                node = next((item for item in graph.nodes if item.state.instance == self.instance), None)
                if node is None or node.status != "visible" or node.state.revision < self._instance_revision:
                    self._reject("instance_version_changed", invalidate=True)
                elif node.state.revision > self._instance_revision:
                    return "instance_revision_pending"
        return self._invalid_reason

    def apply_spatial_evidence(self, occupancy, version):
        """Consume a current L3 proposal without issuing movement or changing Control state."""
        snapshot = occupancy.verify(version)
        if snapshot.source != self.source:
            return self._reject("source_mismatch")
        if self._binding is None:
            return Update("no_reconstruction_evidence")
        binding = (snapshot.base, snapshot.clock, snapshot.scene_version)
        if binding != self._binding or snapshot.calibration != self.calibration:
            return self._reject("spatial_epoch_changed", invalidate=True)
        if snapshot.stamp_ns < self.records[-1]["stamp_ns"]:
            return self._reject("stale_spatial_evidence")
        related = next((node for node in snapshot.objects if node.instance == self.instance), None)
        pending = any(event[3] == self.instance for event in snapshot.events)
        if pending or (related is not None and related.invalidates_reconstruction):
            return self._reject("spatial_instance_changed", invalidate=True)
        return Update(None)

    @property
    def latest_rejection(self):
        return self.current_reason or self._latest_rejection

    @property
    def points(self):
        return EMPTY.copy() if self.current_reason else self._points.copy()

    @property
    def historical_points(self):
        """Last accepted point cloud, for diagnostics even if the session is revoked."""
        return self._points.copy()

    def evidence_version(self, points=None, selection=None):
        if self.current_reason:
            raise ValueError("cannot version a session without current geometry")
        return digest(ALGORITHM, self.task.model_dump(mode="json"), self.instance, self.calibration, self.source,
                      asdict(self.config), {k: asdict(v) for k, v in self.depth_ranges.items()},
                      self.records, self._points if points is None else points, selection)

    def checkpoint(self):
        """Persist a recipe for replaying inputs without a native or pickle serialization."""
        if self.current_reason:
            raise ValueError("cannot checkpoint an invalid or superseded session")
        return dict(schema=ALGORITHM, task=self.task.model_dump(mode="json"), instance=self.instance,
                    source=self.source, calibration=self.calibration, config=asdict(self.config),
                    depth_ranges={k: asdict(v) for k, v in self.depth_ranges.items()},
                    records=deepcopy(self.records), version=self.evidence_version(),
                    environment=self.environment())

    def environment(self):
        packages = {name: version(name) for name in ("numpy", "scipy")}
        if self.volume is not None:
            packages["open3d"] = version("open3d")
        blas = np.__config__.CONFIG.get("Build Dependencies", {}).get("blas", {})
        return dict(os=platform.system(), machine=platform.machine(),
                    python=platform.python_version(), packages=packages,
                    blas={key: blas.get(key) for key in ("name", "version")})

    @classmethod
    def restore(cls, checkpoint, load_observation):
        """Replay exact observation/mask pairs in the recorded order and check the binding."""
        if checkpoint["schema"] != ALGORITHM:
            raise ValueError("unsupported reconstruction checkpoint")
        session = cls(TaskSpec.model_validate(checkpoint["task"]), checkpoint["instance"],
                      checkpoint["calibration"], ReconstructionConfig(**checkpoint["config"]),
                      source=checkpoint["source"],
                      depth_ranges={k: DepthRange(**v) for k, v in checkpoint["depth_ranges"].items()})
        environment = f"; recorded={checkpoint.get('environment', 'unrecorded')}; current={session.environment()}"
        for expected in checkpoint["records"]:
            payload = load_observation(expected["observation"])
            if "scene_view" in expected:
                if len(payload) != 4:
                    raise ValueError("checkpoint requires graph-bound observation evidence")
                graph, node, frame, mask = payload
                restored = session.ingest_scene_view(graph, node, frame, mask, expected["observation"], stationary=True)
            else:
                frame, mask = payload
                restored = session.ingest(frame, mask, expected["observation"], stationary=True)
            if restored.reason is not None or session.records[-1] != expected:
                observed = session.records[-1] if restored.reason is None else {}
                changed = sorted(key for key in expected.keys() | observed.keys() if expected.get(key) != observed.get(key))
                raise ValueError(f"checkpoint observation mismatch: {restored.reason or changed}{environment}")
        if checkpoint["version"] != session.evidence_version():
            raise ValueError(f"checkpoint version mismatch{environment}")
        return session

    def ingest_scene_view(self, graph, node, frame, mask, observation_id, *,
                          stationary, calibration=None, now_ns=None):
        """Bind the exact pixels and frame consumed by the current L3 node revision."""
        self.current_reason
        if self._invalid_reason is not None:
            return Update("session_invalid")
        if graph.source != self.source or node.state.instance != self.instance:
            return self._reject("scene_identity_mismatch")
        if not graph.is_current:
            return self._reject("stale_scene_node")
        if now_ns is not None and not 0 <= now_ns - graph.stamp_ns <= min(
                self.config.max_age_ns, graph._owner.max_age_ns):
            return self._reject("stale_scene_node", invalidate=graph._owner is self._scene_owner)
        if self._binding is not None and (graph.base, graph.clock, graph.scene_version) != self._binding:
            return self._reject("scene_changed", invalidate=True)
        if self._scene_owner is not None and graph._owner is not self._scene_owner:
            return self._reject("instance_version_changed", invalidate=True)
        if self.records and self._scene_owner is None:
            return self._reject("scene_evidence_required")
        if not any(item is node for item in graph.nodes) or node.status != "visible":
            return self._reject("stale_scene_node")
        view = next((item for item in node.view_evidence if
                     (item.camera_id, item.local_id) == (frame.camera, mask.local_id)), None)
        if view is None or mask.label != node.label:
            return self._reject("scene_identity_mismatch")
        if graph._owner._active_evidence is not None:
            frame = replace(frame)
        if view.observation_digest != observation_digest(frame):
            return self._reject("scene_observation_mismatch")
        region = np.array(mask.mask, copy=True)
        if view.mask_digest != array_digest(region):
            return self._reject("scene_mask_mismatch")
        evidence = dict(instance_revision=node.state.revision, **asdict(view))
        return self._ingest(frame, region, observation_id, stationary=stationary, calibration=calibration,
                            now_ns=now_ns, scene_binding=(graph, node, view, evidence, region))

    def ingest(self, frame, mask, observation_id, *, stationary, calibration=None, now_ns=None):
        self.current_reason
        if self._invalid_reason is not None:
            return Update("session_invalid")
        if self._scene_owner is not None:
            return self._reject("scene_evidence_required")
        return self._ingest(frame, mask, observation_id, stationary=stationary,
                            calibration=calibration, now_ns=now_ns)

    def _ingest(self, frame, mask, observation_id, *, stationary, calibration, now_ns,
                scene_binding=None):
        binding = (frame.base, frame.clock, frame.scene_version)
        if self._binding is not None and self._binding != binding:
            return self._reject("scene_changed", invalidate=True)
        if calibration is not None and calibration != self.calibration:
            return self._reject("calibration_changed", invalidate=True)
        if stationary is False and self.records:
            return self._reject("scene_motion_detected", invalidate=True)
        if stationary is not True:
            return self._reject("stationary_scene_unverified")
        if not isinstance(observation_id, str) or not observation_id.strip():
            raise ValueError("observation ID is required")
        mask = np.asarray(mask)
        if mask.dtype != bool or mask.shape != frame.valid.shape:
            raise ValueError("expected aligned Boolean region mask")
        input_mask = digest(mask)
        stamp = frame.depth_time_ns
        latest = self.records[-1]["stamp_ns"] if self.records else stamp
        first = self.records[0]["stamp_ns"] if self.records else stamp
        if (stamp < latest or stamp - first > self.task.timeout_s * 1e9
                or (now_ns is not None and not 0 <= now_ns - stamp <= self.config.max_age_ns)):
            return self._reject("stale_observation")
        intrinsics = digest(frame.K, frame.valid.shape)
        if self._intrinsics.get(frame.camera, intrinsics) != intrinsics:
            return self._reject("calibration_changed", invalidate=True)
        content = digest(frame.camera, frame.K, frame.T_base_optical, frame.valid & mask,
                         np.where(frame.valid & mask, frame.depth_m, 0.))
        if content in self._content or any(record["observation"] == observation_id for record in self.records):
            return self._reject("duplicate_observation")
        if any(record["camera"] == frame.camera and record["stamp_ns"] == stamp for record in self.records):
            return self._reject("observation_conflict")
        if len(self.records) >= self.config.max_views:
            return self._reject("view_capacity_exceeded")
        bounds = self.depth_ranges.get(frame.camera, DEFAULT_DEPTH_RANGE)
        try:
            surface = reconstruct(frame, mask, depth_range=bounds)
            if self.config.roi_m is not None:
                low, high = self.config.roi_m
                keep = np.all((surface.xyz_m >= low) & (surface.xyz_m < high), axis=1)
                region = np.zeros_like(mask)
                x, y = surface.uv[keep].T
                region[y, x] = True
                mask = region
                surface = reconstruct(frame, mask, depth_range=bounds)
        except MetricDepthError:
            return self._reject("outside_metric_depth")
        if not len(surface.xyz_m):
            return self._reject("no_valid_depth")
        if sum(len(item.xyz_m) for item in self.surfaces) + len(surface.xyz_m) > self.config.max_samples:
            return self._reject("sample_capacity_exceeded")
        if self.volume is None:
            result = self._engine.integrate(surface, self.instance)
            if result.reason:
                return self._reject(result.reason)
            points = result.xyz_m
        else:
            try:
                reason = self.volume.integrate(frame, mask, bounds)
                if reason:
                    return self._reject(reason)
                points = self.volume.points()
                # Native extraction follows hash-table traversal order.
                points = points[np.lexsort(points.T[::-1])]
            except RuntimeError:
                return self._reject("native_session_invalid", invalidate=True)
        self._points = points
        self._binding = binding
        self._intrinsics[frame.camera] = intrinsics
        self._content.add(content)
        self.surfaces.append(surface)
        self.origins.append(frame.T_base_optical[:3, 3].copy())
        self.records.append(dict(observation=observation_id, camera=frame.camera,
                                 stamp_ns=stamp, content=content, input_mask=input_mask, roi_mask=digest(mask),
                                 visible_geometry=geometry_version(surface, EMPTY),
                                 intrinsics=intrinsics, pose=digest(frame.T_base_optical), depth_range_m=asdict(bounds)))
        if scene_binding is not None:
            graph, node, view, evidence, instance_mask = scene_binding
            self._scene_owner = graph._owner
            self._instance_revision = evidence["instance_revision"]
            self.records[-1]["scene_view"] = evidence
            if self._scene_owner._active_evidence is not None:
                instance_mask.flags.writeable = False
                self._admitted_views.append(
                    _AdmittedSceneView(graph, node, view, frame, self.calibration, digest(self.records[-1]),
                                       instance_mask))
        self._latest_rejection = None
        return Update(None, self.evidence_version())


def support(points, surfaces, origins, tolerance_m):
    """Two-way observed support and coverage. Reference data have no entry point here."""
    measured = np.concatenate([s.xyz_m for s in surfaces]) if surfaces else EMPTY
    if not len(points) or not len(measured):
        return dict(coverage=0., worst_view=0., measured_support=0., normal_fraction=0.,
                    view_consistency=0., spread=0., view_baseline_m=0.)
    observed = cKDTree(measured)
    output = cKDTree(points)
    coverage = [float(np.mean(output.query(s.xyz_m)[0] <= tolerance_m)) for s in surfaces]
    distance, neighbors = observed.query(points)
    normal = np.isfinite(np.concatenate([s.normals for s in surfaces])).all(axis=1)
    spread = np.linalg.svd(points - points.mean(axis=0), compute_uv=False)
    baselines = np.linalg.norm(np.asarray(origins)[:, None] - np.asarray(origins)[None, :], axis=2)
    # Fraction of each view supported by at least one other accepted view.
    view_trees = [cKDTree(s.xyz_m) for s in surfaces]
    overlap = []
    for i, s in enumerate(surfaces):
        others = [tree.query(s.xyz_m)[0] for j, tree in enumerate(view_trees) if j != i]
        overlap.append(float(np.mean(np.min(others, axis=0) <= 2 * tolerance_m)) if others else 0.)
    return dict(coverage=float(np.mean(output.query(measured)[0] <= tolerance_m)),
                worst_view=min(coverage), measured_support=float(np.mean(distance <= tolerance_m)),
                normal_fraction=float(np.mean(normal[neighbors] & (distance <= tolerance_m))),
                view_consistency=min(overlap), spread=float(spread[1] / max(spread[0], 1e-12)) if len(spread) >= 2 else 0.,
                view_baseline_m=float(baselines.max()))


def select_geometry(candidates, *, tolerance_m=.003, min_coverage=.92, loss_budget=.02,
                    min_view_consistency=.75, latest_rejection=None):
    """Prefer measured geometry. Reject tradeoffs that reduce per-view coverage."""
    if (not np.isfinite(tolerance_m) or tolerance_m <= 0
            or not all(0 <= v <= 1 for v in (min_coverage, loss_budget, min_view_consistency))):
        raise ValueError("invalid support thresholds")
    baseline, *alternatives = candidates
    current_reason = baseline.current_reason
    latest_rejection = baseline.latest_rejection or latest_rejection
    if current_reason:
        return None, dict(action="request_observation", reasons=[current_reason],
                          latest_rejection=current_reason, resolution_action="none", scores=[],
                          **support(EMPTY, (), (), tolerance_m))
    reference = support(baseline.points, baseline.surfaces, baseline.origins, tolerance_m)
    chosen, incumbent = baseline, reference
    scores = [dict(backend=baseline.config.backend, voxel_m=baseline.config.voxel_m, **reference)]
    for session in alternatives:
        if session.current_reason or session.latest_rejection:
            continue
        value = support(session.points, baseline.surfaces, baseline.origins, tolerance_m)
        scores.append(dict(backend=session.config.backend, voxel_m=session.config.voxel_m, **value))
        if (session.records != baseline.records or value["worst_view"] < reference["worst_view"] - loss_budget
                or value["coverage"] < reference["coverage"] - loss_budget
                or value["measured_support"] < max(.95, reference["measured_support"] - loss_budget)
                or value["normal_fraction"] < incumbent["normal_fraction"] - loss_budget):
            continue
        if value["worst_view"] > incumbent["worst_view"] + .005:
            chosen, incumbent = session, value
    result = incumbent
    checks = {
        "too_few_views_or_points": len(baseline.records) >= 2 and len(chosen.points) >= 20,
        "coverage_gap": min(result["coverage"], result["worst_view"]) >= min_coverage,
        "unsupported_surface": result["measured_support"] >= .95,
        "normal_support_gap": result["normal_fraction"] >= .35,
        "degenerate_sampling": result["spread"] >= .12,
        "cross_view_disagreement": result["view_consistency"] >= min_view_consistency,
        "limited_view_separation": result["view_baseline_m"] >= .025,
        "no_new_support": latest_rejection is None,
    }
    reasons = [name for name, passed in checks.items() if not passed]
    return chosen, dict(action="request_observation" if reasons else "retain",
                        reasons=reasons, latest_rejection=latest_rejection,
                        resolution_action=("retain_current" if chosen is baseline else
                                           "try_tsdf" if chosen.volume is not None else "increase_resolution"),
                        scores=scores, **result)


def reconstruction_trials(assessment):
    """Plan optional refinement after assessing the current measured surface."""
    if (assessment["action"] == "retain" or assessment["latest_rejection"] is not None
            or assessment["view_baseline_m"] < .025):
        return ()
    # Paired with the baseline this caps a decision to four policy candidates.
    modes = (("representative", .003), ("representative", .002))
    if assessment["normal_fraction"] < .7:
        modes += (("tsdf", .005),)
    return modes
