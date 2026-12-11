"""Object-level scene geometry from named, pixel-aligned RGB-D instance masks."""
from collections import Counter
from dataclasses import dataclass, field, replace
from hashlib import sha256
from itertools import combinations
import json
import re
from types import MappingProxyType
from typing import TYPE_CHECKING

import numpy as np
from scipy.spatial import cKDTree

from dexdemo.core.task_spec import ObjectState, TaskSpec, UnknownMotionState
from .geometry import (
    DEFAULT_DEPTH_RANGE, DepthRange, FusionResult, MetricDepthError, Surface, TaskReconstruction, reconstruct,
)
from .rgbd import RGBDPair, array_digest, measured_depth_at, observation_digest


if TYPE_CHECKING:
    from .active_evidence import ActiveEvidenceProvider


SOURCES = frozenset({"semantic_prediction", "oracle_fixture", "test_fixture"})
EMPTY = np.empty((0, 3))
GEOMETRY_EVIDENCE_SCHEMA = "visible-geometry-2"


@dataclass(frozen=True)
class InstanceMask:
    label: str
    local_id: str
    mask: np.ndarray


@dataclass(frozen=True)
class AssociationPolicy:
    neighbor_m: float = .018
    max_centroid_m: float = .11
    min_overlap: float = .16
    ambiguity_margin: float = .08

    def __post_init__(self):
        if (not np.isfinite((self.neighbor_m, self.max_centroid_m,
                            self.min_overlap, self.ambiguity_margin)).all()
                or min(self.neighbor_m, self.max_centroid_m) <= 0
                or not 0 < self.min_overlap <= 1 or not 0 <= self.ambiguity_margin <= 1):
            raise ValueError("invalid association policy")


@dataclass(frozen=True)
class Match:
    left: int
    right: int
    overlap: float
    nearest_p50_m: float


def filter_surface(surface: Surface, radius_m=.022, min_neighbors=3) -> Surface:
    """Retain points with local metric support, including the query point itself."""
    if not np.isfinite(radius_m) or radius_m <= 0 or type(min_neighbors) is not int or min_neighbors < 2:
        raise ValueError("invalid spatial filter")
    if not len(surface.xyz_m):
        return surface
    tree = cKDTree(surface.xyz_m)
    distance, _ = tree.query(surface.xyz_m, k=[min_neighbors], distance_upper_bound=radius_m)
    keep = np.isfinite(distance[:, 0])
    return replace(surface, xyz_m=surface.xyz_m[keep], normals=surface.normals[keep], uv=surface.uv[keep])


def associate(left, right, policy: AssociationPolicy):
    """Mutual best same-label links. Abstain when plausible alternatives are close."""
    a = [cKDTree(s.xyz_m) if len(s.xyz_m) else None for _, s in left]
    b = [cKDTree(s.xyz_m) if len(s.xyz_m) else None for _, s in right]
    rows = [[] for _ in left]
    cols = [[] for _ in right]
    centers_a = [np.median(s.xyz_m, axis=0) if a[i] else None for i, (_, s) in enumerate(left)]
    centers_b = [np.median(s.xyz_m, axis=0) if b[j] else None for j, (_, s) in enumerate(right)]
    for i, (first, one) in enumerate(left):
        for j, (second, two) in enumerate(right):
            if (first != second or a[i] is None or b[j] is None
                    or np.linalg.norm(centers_a[i] - centers_b[j]) > policy.max_centroid_m):
                continue
            da, _ = b[j].query(one.xyz_m)
            db, _ = a[i].query(two.xyz_m)
            overlap = min(np.mean(da <= policy.neighbor_m), np.mean(db <= policy.neighbor_m))
            if overlap >= policy.min_overlap:
                local = np.concatenate((da[da <= policy.neighbor_m], db[db <= policy.neighbor_m]))
                match = Match(i, j, float(overlap), float(np.median(local)))
                rows[i].append(match)
                cols[j].append(match)

    def unique_best(group):
        group = sorted(group, key=lambda m: (-m.overlap, m.nearest_p50_m))
        if group and (len(group) == 1 or group[0].overlap - group[1].overlap > policy.ambiguity_margin):
            return group[0]
        return None

    column_best = [unique_best(group) for group in cols]
    matches = [match for group in rows if (match := unique_best(group)) is not None
               and column_best[match.right] == match]
    uncertain_left = {i for i, group in enumerate(rows) if group} - {m.left for m in matches}
    uncertain_right = {j for j, group in enumerate(cols) if group} - {m.right for m in matches}
    return matches, uncertain_left, uncertain_right


@dataclass(frozen=True)
class ViewEvidence:
    camera_id: str
    local_id: str
    stamp_ns: int
    observation_digest: str
    mask_digest: str


@dataclass(frozen=True)
class MotionHypothesis:
    kind: str
    evidence: str


@dataclass(frozen=True)
class SceneNode:
    label: str
    state: ObjectState | UnknownMotionState
    status: str
    views: tuple[str, ...]
    view_ids: tuple[str, ...]
    observed: Surface
    task_xyz_m: np.ndarray
    fusion_rejection: str | None
    view_evidence: tuple[ViewEvidence, ...] = ()
    motion_hypothesis: MotionHypothesis | None = None


@dataclass(frozen=True)
class SpatialNodeEvidence:
    """Read-only disposition of an existing instance for an occupancy publication."""
    instance: str
    revision: int
    geometry_version: str
    status: str
    invalidates_reconstruction: bool
    observed_ns: int
    keys: tuple


def spatially_occluded(points, views, config):
    hidden = np.zeros(len(points), bool)
    visible = np.zeros(len(points), bool)
    for frame, depth in views:
        optical_z, measured = measured_depth_at(frame, depth, points)
        valid = np.isfinite(measured)
        in_front = measured + config.depth_margin_m < optical_z
        hidden |= valid & in_front
        visible |= valid & ~in_front
    return bool(len(points) and np.mean(hidden & ~visible) >= .6)


@dataclass(frozen=True)
class SceneFrame:
    base: str
    clock: str
    scene_version: str
    stamp_ns: int
    source: str
    nodes: tuple[SceneNode, ...]
    edges: tuple[dict, ...]
    stereo: tuple[dict, ...]
    rejections: tuple[dict, ...]
    _owner: "SceneGeometry | None" = field(default=None, repr=False, compare=False)

    @property
    def is_current(self):
        return self._owner is not None and self._owner.current_frame is self


@dataclass(frozen=True)
class Cluster:
    label: str
    views: tuple[str, ...]
    view_ids: tuple[str, ...]
    surface: Surface
    view_evidence: tuple[ViewEvidence, ...]


def merge(left, right):
    return replace(left, xyz_m=np.concatenate((left.xyz_m, right.xyz_m)),
                   normals=np.concatenate((left.normals, right.normals)),
                   uv=np.concatenate((left.uv, right.uv)),
                   valid_fraction=min(left.valid_fraction, right.valid_fraction),
                   stamp_ns=max(left.stamp_ns, right.stamp_ns))


def geometry_version(surface, task_points):
    """Bind the complete numeric geometry published in a perception evidence record."""
    metadata = [GEOMETRY_EVIDENCE_SCHEMA, surface.base, surface.clock,
                surface.scene_version, surface.stamp_ns, surface.valid_fraction]
    digest = sha256(json.dumps(metadata, ensure_ascii=True, separators=(",", ":"),
                               allow_nan=False).encode("ascii"))
    for values, dtype in ((surface.xyz_m, "<f8"), (surface.normals, "<f8"),
                          (surface.uv, "<i8"), (task_points, "<f8")):
        array = np.array(values, dtype=dtype, order="C", copy=True)
        if dtype == "<f8":
            array[np.isnan(array)] = np.nan
        digest.update(np.asarray(array.shape, dtype="<i8").tobytes())
        digest.update(array.tobytes())
    return digest.hexdigest()


def relate(nodes):
    """Edges describe distances between observed AABBs, with no physics or support claim."""
    for a, b in combinations((n for n in nodes if n.status == "visible"), 2):
        sa, sb = a.observed.xyz_m, b.observed.xyz_m
        separation = np.maximum(0., np.maximum(sa.min(axis=0) - sb.max(axis=0),
                                               sb.min(axis=0) - sa.max(axis=0)))
        gap_m = float(np.linalg.norm(separation))
        if gap_m <= .06:
            yield dict(relation="near_visible_bounds", source=a.state.instance,
                       target=b.state.instance, gap_m=gap_m)


class SceneGeometry:
    """Session-local identities and task geometry. Missing evidence stays explicit."""

    def __init__(self, *, task: TaskSpec, kinds, source="semantic_prediction",
                 policy=AssociationPolicy(), max_age_ns=250_000_000, stationary_scene=False,
                 surface_backend=None, depth_ranges=None,
                 active_evidence: "ActiveEvidenceProvider | None" = None):
        if (source not in SOURCES or type(max_age_ns) is not int or max_age_ns <= 0
                or type(stationary_scene) is not bool):
            raise ValueError("invalid geometry source, age or stationary-scene flag")
        self.task = task
        self._task_content = task.model_dump(mode="json")
        self._active_evidence = active_evidence
        self.kinds = MappingProxyType(dict(kinds))
        for label, kind in self.kinds.items():
            if kind != "unknown":
                ObjectState(instance=label, kind=kind, source="unknown", revision=0)
        self.source = source
        self.stationary_scene = stationary_scene
        self.surface_backend = surface_backend
        self.depth_ranges = dict(depth_ranges) if depth_ranges is not None else {}
        if any(not isinstance(camera, str) or not camera.strip() or not isinstance(bounds, DepthRange)
               for camera, bounds in self.depth_ranges.items()):
            raise ValueError("expected depth ranges keyed by camera identifier")
        self.policy = policy
        self.max_age_ns = max_age_ns
        self.fusion = TaskReconstruction(task)
        self.tracks = {}
        self.counter = {}
        self.selected_targets = set()
        self.binding = None
        self.stamp_ns = None
        self.current_frame = None

    def spatial_evidence(self, graph, cells, pending_instances, touched_instances, fresh_free, views, config, previous):
        """Annotate existing tracks; no occupancy result invents an object identity."""
        result = []
        labels = Counter(node.label for node in graph.nodes if node.status == "visible")
        for node in graph.nodes:
            instance = node.state.instance
            history = next((item for item in previous.objects if item.instance == instance), None) if previous else None
            keys = tuple(map(tuple, np.unique(np.floor(node.observed.xyz_m / config.resolution_m)
                                             .astype(int), axis=0).tolist()))
            prior_keys = history.keys if history is not None else keys
            newly_free = [key for key in prior_keys if key in fresh_free and cells[key].state == "free"]
            changed = bool(prior_keys) and len(newly_free) >= max(1, .25 * len(prior_keys))
            # Without appearance evidence, geometry-only temporal IDs cannot
            # certify identity after an unobserved same-class exchange.
            ambiguous_identity = history is not None and labels[node.label] > 1
            conflict = ambiguous_identity or any(key in cells and cells[key].state == "conflict" for key in keys)
            pending = instance in pending_instances or any(
                key in cells and cells[key].state == "pending" for key in keys)
            invalidates = pending or instance in touched_instances or changed or conflict or node.status != "visible"
            if conflict:
                state = "conflict"
            elif pending:
                state = "pending"
            elif node.status == "visible":
                state = "visible"
            elif changed:
                state = "pending"
            elif node.status == "stale":
                state = "expired"
            elif spatially_occluded(node.observed.xyz_m, views, config):
                state = "occluded"
            else:
                state = "unobserved"
            result.append(SpatialNodeEvidence(instance, node.state.revision, node.state.geometry_version,
                                              state, invalidates, node.observed.stamp_ns, keys))
        return tuple(result)

    def select_task_target(self, instance, *, revision):
        """Bind an explicitly selected live track to its existing TaskSpec subject."""
        node = self.tracks.get(instance)
        if (node is None or node.status != "visible" or node.state.revision != revision
                or instance not in {p.subject for p in self.task.goals}):
            raise ValueError("selection must match a visible task subject and revision")
        self.selected_targets.add(instance)

    def revise_motion_hypothesis(self, instance, *, revision, kind, evidence):
        """Replace or withdraw a per-instance hypothesis and supersede all older bindings."""
        frame = self.current_frame
        node = self.tracks.get(instance)
        if (frame is None or node is None or node.status != "visible" or type(revision) is not int
                or node.state.revision != revision):
            raise ValueError("stale_motion_hypothesis")
        if kind not in ("unknown", "rigid", "revolute", "prismatic", "compliant") or not (
                isinstance(evidence, str) and re.fullmatch(r"[0-9a-f]{64}", evidence)):
            raise ValueError("invalid_motion_hypothesis")
        state = UnknownMotionState(instance=instance, revision=revision + 1,
                                   geometry_version=node.state.geometry_version, observed_at_s=node.state.observed_at_s)
        revised = replace(node, state=state, motion_hypothesis=MotionHypothesis(kind, evidence))
        self.tracks[instance] = revised
        self.current_frame = replace(frame, nodes=tuple(revised if n is node else n for n in frame.nodes))
        return self.current_frame

    def _extract(self, frame, observations, rejections):
        if len({candidate.local_id for candidate in observations}) != len(observations):
            raise ValueError("duplicate local instance ID")
        samples = []
        observation = observation_digest(frame)
        bounds = self.depth_ranges.get(frame.camera, DEFAULT_DEPTH_RANGE)
        backend_options = {"depth_range": bounds} if bounds != DEFAULT_DEPTH_RANGE else {}
        for instance in observations:
            reason = None
            if not instance.label.strip() or not instance.local_id.strip():
                raise ValueError("mask requires label and local identity")
            try:
                mask = np.array(instance.mask, copy=True)
                mask.flags.writeable = False
                raw = reconstruct(frame, mask, depth_range=bounds)
                if raw.valid_fraction < .3 or len(raw.xyz_m) < 8:
                    reason = "insufficient_depth"
                else:
                    supported = (filter_surface(raw) if self.surface_backend is None else
                                 self.surface_backend(frame, mask, **backend_options))
                    if supported.valid_fraction < .3:
                        reason = "insufficient_depth"
                    elif len(supported.xyz_m) < 8:
                        reason = "isolated_depth"
            except MetricDepthError:
                reason = "outside_metric_depth"
            if reason:
                rejections.append(dict(reason=reason, camera=frame.camera, local_id=instance.local_id))
            else:
                evidence = ViewEvidence(frame.camera, instance.local_id, frame.depth_time_ns,
                                        observation, array_digest(mask))
                samples.append(Cluster(instance.label, (frame.camera,), (instance.local_id,), supported, (evidence,)))
        return samples

    def update(self, pair: RGBDPair, fixed, wrist, *, source) -> SceneFrame:
        if source != self.source:
            raise ValueError("mask source does not match geometry session")
        binding = (pair.fixed.base, pair.fixed.clock, pair.fixed.scene_version)
        if self.binding is not None and (self.binding != binding or self.current_frame is None):
            self.current_frame = None
            raise ValueError("scene geometry binding changed")
        stamp = max(pair.fixed.depth_time_ns, pair.wrist.depth_time_ns)
        if self.stamp_ns is not None and stamp <= self.stamp_ns:
            raise ValueError("scene pairs require increasing time")
        rejections = []
        left = self._extract(pair.fixed, fixed, rejections)
        right = self._extract(pair.wrist, wrist, rejections)
        links, unsure_left, unsure_right = associate(
            [(o.label, o.surface) for o in left], [(o.label, o.surface) for o in right], self.policy)
        clusters, stereo = [], []
        for m in links:
            a, b = left[m.left], right[m.right]
            clusters.append(Cluster(a.label, a.views + b.views, a.view_ids + b.view_ids,
                                    merge(a.surface, b.surface), a.view_evidence + b.view_evidence))
            stereo.append(dict(label=a.label, fixed=a.view_ids[0], wrist=b.view_ids[0],
                               overlap=m.overlap, nearest_p50_m=m.nearest_p50_m))
        for view, collection, used, unsure in (
                ("fixed", left, {m.left for m in links}, unsure_left),
                ("wrist", right, {m.right for m in links}, unsure_right)):
            for i, candidate in enumerate(collection):
                if i in unsure:
                    rejections.append(dict(reason="ambiguous_stereo", camera=view, local_id=candidate.view_ids[0]))
                elif i not in used:
                    clusters.append(candidate)
        prior = [(key, node) for key, node in self.tracks.items()
                 if stamp - node.observed.stamp_ns <= self.max_age_ns]
        clusters.sort(key=lambda c: (c.label, *np.median(c.surface.xyz_m, axis=0)))
        ambiguous_labels = {label for observations in (fixed, wrist, [n for _, n in prior])
                            for label, count in Counter(o.label for o in observations).items() if count > 1}
        goals = {p.subject for p in self.task.goals}
        temporal, _, uncertain = associate([(n.label, n.observed) for _, n in prior],
                                           [(c.label, c.surface) for c in clusters], self.policy)
        bound = {m.right: prior[m.left][0] for m in temporal}
        current = {}
        for i, cluster in enumerate(clusters):
            if i in uncertain:
                rejections.append(dict(reason="ambiguous_temporal", local_ids=cluster.view_ids))
                continue
            # A new candidate needs two associated views. A single view can maintain
            # a recent identity, but cannot distinguish a new object from an occlusion.
            if i not in bound and len(cluster.views) == 1:
                rejections.append(dict(reason="unconfirmed_single_view", local_ids=cluster.view_ids))
                continue
            identity = bound.get(i)
            if identity is None:
                self.counter[cluster.label] = self.counter.get(cluster.label, 0) + 1
                identity = f"{cluster.label}:{self.counter[cluster.label]}"
            prior_node = self.tracks.get(identity)
            if identity in goals and not self.stationary_scene:
                result = FusionResult(EMPTY, "stationary_scene_unverified")
            elif identity in goals and cluster.label in ambiguous_labels and identity not in self.selected_targets:
                result = FusionResult(EMPTY, "ambiguous_task_target")
            else:
                result = self.fusion.integrate(replace(cluster.surface, stamp_ns=stamp), identity)
            hypothesis = prior_node.motion_hypothesis if prior_node is not None else None
            kind = self.kinds.get(cluster.label, "unknown") if hypothesis is None else "unknown"
            state_type = UnknownMotionState if kind == "unknown" else ObjectState
            state = state_type(instance=identity, kind=kind, source="unknown",
                               revision=0 if prior_node is None else prior_node.state.revision + 1,
                               geometry_version=geometry_version(cluster.surface, result.xyz_m),
                               observed_at_s=cluster.surface.stamp_ns / 1e9)
            current[identity] = SceneNode(cluster.label, state, "visible", cluster.views,
                                          cluster.view_ids, cluster.surface, result.xyz_m, result.reason,
                                          cluster.view_evidence, hypothesis)
        for identity, old in self.tracks.items():
            if identity not in current and old.status != "stale":
                status = "stale" if stamp - old.observed.stamp_ns > self.max_age_ns else "unseen"
                version = geometry_version(old.observed, EMPTY)
                state = old.state.model_copy(update={"geometry_version": version})
                current[identity] = replace(old, state=state, status=status, views=(), view_ids=(),
                                            task_xyz_m=EMPTY, fusion_rejection=status, view_evidence=())
        self.selected_targets.intersection_update(
            key for key, node in current.items() if node.status != "stale")
        self.tracks = current
        self.binding, self.stamp_ns = binding, stamp
        nodes = tuple(current[k] for k in sorted(current))
        self.current_frame = SceneFrame(*binding, stamp, source, nodes, tuple(relate(nodes)),
                                        tuple(stereo), tuple(rejections), self)
        return self.current_frame


def observed_states(frame: SceneFrame, *, occupancy=None, occupancy_version=None,
                    now_ns: int | None = None) -> tuple[ObjectState | UnknownMotionState, ...]:
    """Export only live perception candidates; the caller still needs Control authorization."""
    if frame.source != "semantic_prediction":
        raise ValueError("fixture geometry is for diagnostics only")
    if not frame.is_current:
        raise ValueError("scene_frame_stale")
    if occupancy is None or occupancy_version is None or type(now_ns) is not int:
        raise ValueError("current_occupancy_evidence_required")
    snapshot = occupancy.verify_scene(frame, occupancy_version, now_ns=now_ns)
    if (snapshot.base, snapshot.clock, snapshot.scene_version, snapshot.source) != (
            frame.base, frame.clock, frame.scene_version, frame.source):
        raise ValueError("occupancy_scene_mismatch")
    max_age = min(frame._owner.max_age_ns, snapshot.config.max_age_ns)
    if not 0 <= now_ns - frame.stamp_ns <= max_age:
        raise ValueError("scene_observation_expired")
    spatial = {node.instance: node for node in snapshot.objects}
    candidates = []
    for node in frame.nodes:
        evidence = spatial.get(node.state.instance)
        if (node.status != "visible" or evidence is None or evidence.status != "visible"
                or evidence.invalidates_reconstruction
                or (evidence.revision, evidence.geometry_version, evidence.observed_ns) != (
                    node.state.revision, node.state.geometry_version, node.observed.stamp_ns)
                or not node.view_evidence
                or any(not 0 <= now_ns - view.stamp_ns <= max_age for view in node.view_evidence)
                or not 0 <= now_ns - evidence.observed_ns <= max_age):
            continue
        states = {snapshot.query(key) for key in evidence.keys}
        if "occupied" in states and not states.intersection({"pending", "conflict", "expired"}):
            candidates.append(node.state)
    if not frame.is_current or occupancy.current is not snapshot:
        raise ValueError("planning_evidence_superseded")
    return tuple(candidates)


def planning_states(frame: SceneFrame, *, occupancy=None, occupancy_version=None,
                    now_ns: int | None = None) -> tuple[ObjectState, ...]:
    """ARCH-01 1.0 discovery includes only instances with a supported model kind."""
    states = observed_states(frame, occupancy=occupancy, occupancy_version=occupancy_version, now_ns=now_ns)
    return tuple(state for state in states if isinstance(state, ObjectState))
