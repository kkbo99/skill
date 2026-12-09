"""Read-only L3 occupancy evidence. Observation updates never authorize motion."""
from bisect import bisect_left
from dataclasses import asdict, dataclass, replace
from threading import RLock

import numpy as np

from .geometry import DEFAULT_DEPTH_RANGE
from .reconstruction import digest
from .rgbd import RGBDFrame, array_digest, measured_depth_at, observation_digest
from .scene_geometry import SOURCES


@dataclass(frozen=True)
class OccupancyConfig:
    resolution_m: float = .03
    lower_m: tuple = (-.6, -.6, 0.)
    upper_m: tuple = (.6, .6, .9)
    depth_edge_m: float = .05
    depth_margin_m: float = .012
    max_range_m: float = 2.
    max_cells: int = 80_000
    max_age_ns: int = 500_000_000
    max_skew_ns: int = 20_000_000
    max_events: int = 2048

    def __post_init__(self):
        lower, upper = np.asarray(self.lower_m), np.asarray(self.upper_m)
        limits = (self.resolution_m, self.depth_edge_m, self.depth_margin_m, self.max_range_m)
        if (lower.shape != (3,) or upper.shape != (3,) or not np.isfinite([lower, upper]).all()
                or not np.all(lower < upper) or not np.isfinite(limits).all() or min(limits) <= 0
                or self.max_range_m / self.resolution_m > 10_000
                or any(type(v) is not int or v <= 0 for v in
                       (self.max_cells, self.max_age_ns, self.max_skew_ns, self.max_events))):
            raise ValueError("invalid occupancy bounds, resolution or budget")
        object.__setattr__(self, "lower_m", tuple(map(float, lower)))
        object.__setattr__(self, "upper_m", tuple(map(float, upper)))


@dataclass(frozen=True)
class ScanView:
    """Exclude calibrated robot/held pixels or sensor-rejected unreliable returns."""

    frame: RGBDFrame
    excluded: np.ndarray | None = None


@dataclass(frozen=True)
class EventHint:
    """Provisional perception-only adapter. A result string is never geometry evidence."""
    id: str
    sequence: int
    stamp_ns: int
    scene_version: str
    instance: str
    lower_m: tuple
    upper_m: tuple
    phase: str
    result: str

    def __post_init__(self):
        lo, hi = np.asarray(self.lower_m), np.asarray(self.upper_m)
        if (any(not isinstance(v, str) or not v.strip()
                for v in (self.id, self.scene_version, self.instance, self.phase, self.result))
                or type(self.sequence) is not int or self.sequence < 0
                or type(self.stamp_ns) is not int or self.stamp_ns < 0
                or lo.shape != (3,) or hi.shape != (3,) or not np.isfinite([lo, hi]).all()
                or not np.all(lo < hi)):
            raise ValueError("invalid execution hint")
        object.__setattr__(self, "lower_m", tuple(map(float, lo)))
        object.__setattr__(self, "upper_m", tuple(map(float, hi)))


@dataclass(frozen=True)
class PendingRegion:
    hint: EventHint
    unresolved: tuple[tuple[int, int, int], ...]


@dataclass(frozen=True)
class Cell:
    key: tuple[int, int, int]
    state: str
    observed_ns: int


@dataclass(frozen=True)
class OccupancySnapshot:
    version: str
    base: str
    clock: str
    scene_version: str
    calibration: str
    stamp_ns: int
    source: str
    inputs: tuple
    events: tuple
    changed: tuple
    entries: tuple[Cell, ...]
    objects: tuple
    outcomes: tuple[str, ...]
    native_stats: tuple
    config: OccupancyConfig
    mode: str
    backend_name: str
    previous_version: str | None
    pending_regions: tuple[PendingRegion, ...] = ()

    def evidence_version(self):
        pending = ([asdict(region) for region in self.pending_regions],) if self.pending_regions else ()
        return digest("occupancy-evidence-1", self.base, self.clock, self.scene_version, self.calibration,
                      self.stamp_ns, self.source, self.inputs, self.events, self.changed,
                      [asdict(cell) for cell in self.entries], [asdict(node) for node in self.objects],
                      self.outcomes, self.native_stats, asdict(self.config), self.mode, self.backend_name,
                      self.previous_version, *pending)

    def query(self, key):
        key = tuple(key)
        index = bisect_left(self.entries, key, key=lambda cell: cell.key)
        return self.entries[index].state if index < len(self.entries) and self.entries[index].key == key else "unknown"


def ray_keys(origin, end, resolution):
    """Independent voxel DDA. Segment endpoint is excluded."""
    start, target = np.floor(np.asarray([origin, end]) / resolution).astype(np.int64)
    direction = np.asarray(end) - origin
    steps = np.sign(direction).astype(np.int64)
    boundary = (start + (steps > 0)) * resolution
    going = direction != 0
    distances = np.divide(boundary - origin, direction, out=np.full(3, np.inf), where=going)
    increments = np.divide(resolution, abs(direction), out=np.full(3, np.inf), where=going)
    for _ in range(int(abs(start - target).sum())):
        yield tuple(map(int, start))
        axis = int(np.argmin(np.where(start != target, distances, np.inf)))
        start[axis] += steps[axis]
        distances[axis] += increments[axis]
        if np.array_equal(start, target):
            return


class NumpyBackend:
    """Independent synthetic ray and last-evidence comparator."""
    name = "numpy"

    def __init__(self, resolution_m, values=None):
        self.resolution_m = resolution_m
        self._values = {} if values is None else values

    def scan(self, origin, points, free_points=None):
        hits = {tuple(map(int, k)) for k in np.floor(points / self.resolution_m)}
        free = set()
        for end in points if free_points is None else free_points:
            free.update(ray_keys(origin, end, self.resolution_m))
        return free - hits, hits

    def updated(self, free, occupied):
        values = self._values.copy()
        values.update(dict.fromkeys(free, False))
        values.update(dict.fromkeys(occupied, True))
        return NumpyBackend(self.resolution_m, values)

    def occupied(self, key):
        return self._values.get(key)

    def stats(self):
        return {"backend": self.name, "entries": len(self._values)}


def clearance_m(config):
    return config.depth_margin_m + np.sqrt(3) * config.resolution_m / 2


def center_supported_free(keys, frame, depth, config):
    if not keys:
        return keys
    ordered = list(keys)
    centers = (np.asarray(ordered) + .5) * config.resolution_m
    optical, measured = measured_depth_at(frame, depth, centers)
    return {key for key, keep in zip(ordered, measured - optical > clearance_m(config)) if keep}


def prepare_scan(view, config, dynamic):
    frame = view.frame
    if view.excluded is None:
        excluded = np.zeros_like(frame.valid)
    else:
        excluded = np.array(view.excluded, copy=True)
        if excluded.dtype != bool or excluded.shape != frame.valid.shape:
            raise ValueError("invalid_self_or_held_mask")
    depth = frame.depth_m
    valid = (frame.valid & ~excluded & (depth >= DEFAULT_DEPTH_RANGE.min_m)
             & (depth <= DEFAULT_DEPTH_RANGE.max_m))
    yy, xx = np.nonzero(valid)
    directions = np.column_stack((xx, yy, np.ones(len(xx)))) @ np.linalg.inv(frame.K).T
    optical = directions * depth[yy, xx, None]
    distance = np.linalg.norm(optical, axis=1)
    keep = distance <= config.max_range_m
    yy, xx, optical, distance = yy[keep], xx[keep], optical[keep], distance[keep]
    origin = frame.T_base_optical[:3, 3]
    rotation = frame.T_base_optical[:3, :3]
    points = optical @ rotation.T + origin
    free_points = None
    evidence_depth = np.full(depth.shape, np.nan)
    evidence_depth[yy, xx] = depth[yy, xx]
    free_depth = evidence_depth
    if dynamic:
        edge = np.zeros_like(valid)
        for first, second in ((np.s_[:-1, :], np.s_[1:, :]), (np.s_[:, :-1], np.s_[:, 1:])):
            jump = abs(evidence_depth[first] - evidence_depth[second]) > config.depth_edge_m
            edge[first] |= jump
            edge[second] |= jump
        # Shorten in ray distance; an additional half voxel diagonal protects line-of-sight boundaries.
        clearance = clearance_m(config)
        clear = (distance > clearance) & ~edge[yy, xx]
        shortened = optical[clear] * (1 - clearance / distance[clear, None])
        free_points = shortened @ rotation.T + origin
        free_depth = np.where(edge, np.nan, evidence_depth)
    return origin, points, free_points, free_depth, evidence_depth, array_digest(excluded)


class OccupancyMap:
    """An epoch-local evidence publisher. Native updates and graph suggestions commit together."""

    def __init__(self, config=OccupancyConfig(), backend=None, mode="dynamic"):
        if mode not in {"static", "standard", "dynamic"}:
            raise ValueError("invalid occupancy mode")
        self.config = config
        self.mode = mode
        self._backend = NumpyBackend(config.resolution_m) if backend is None else backend
        if self._backend.resolution_m != config.resolution_m:
            raise ValueError("backend_resolution_mismatch")
        self._lock = RLock()
        self._snapshot = None
        self._scene_frame = None
        self._revoked = False
        self._intrinsics = {}
        self._camera_stamps = {}
        self._event_sequence = None
        self._event_stamp = None
        self._event_ids = set()
        self._pending = {}

    @property
    def backend(self):
        return self._backend

    @property
    def current(self):
        return None if self._revoked else self._snapshot

    @property
    def historical(self):
        return self._snapshot

    def verify(self, version, *, now_ns=None):
        with self._lock:
            snapshot = self.current
            if snapshot is None or snapshot.version != version:
                raise ValueError("map_version_stale_or_unavailable")
            if now_ns is not None and (type(now_ns) is not int
                    or not 0 <= now_ns - snapshot.stamp_ns <= self.config.max_age_ns):
                raise ValueError("map_observation_expired")
            return snapshot

    def verify_scene(self, frame, version, *, now_ns):
        """Verify the exact L3 scene that supplied the current dynamic snapshot."""
        with self._lock:
            snapshot = self.verify(version, now_ns=now_ns)
            if snapshot.mode != "dynamic" or self._scene_frame is not frame or not frame.is_current:
                raise ValueError("occupancy_scene_mismatch")
            return snapshot

    def update(self, views, *, calibration, expected_version=None, events=(), scene_graph=None,
               source="semantic_prediction"):
        with self._lock:
            return self._update(tuple(views), calibration, expected_version, tuple(events), scene_graph, source)

    def _update(self, views, calibration, expected_version, events, graph, source):
        if self._revoked:
            raise ValueError("map_epoch_revoked")
        previous = self.current
        if expected_version is not None:
            self.verify(expected_version)
        if not isinstance(calibration, str) or not calibration.strip() or source not in SOURCES:
            raise ValueError("unbound_source_or_calibration")
        frames = tuple(view.frame for view in views)
        if not frames and previous is None:
            raise ValueError("initial_scan_required")
        if frames:
            frame = frames[0]
            scene = (frame.base, frame.clock, frame.scene_version)
            if any((f.base, f.clock, f.scene_version) != scene for f in frames):
                raise ValueError("mixed_camera_scene")
            times = [time for f in frames for time in f.times_ns]
            if max(times) - min(times) > self.config.max_skew_ns:
                raise ValueError("asynchronous_scan")
            if len({f.camera for f in frames}) != len(frames):
                raise ValueError("duplicate_camera")
            stamp = max(f.depth_time_ns for f in frames)
        else:
            scene = (previous.base, previous.clock, previous.scene_version)
            stamp = previous.stamp_ns
        if previous is not None:
            if scene != (previous.base, previous.clock, previous.scene_version):
                self._revoked = True
                raise ValueError("scene_changed")
            if calibration != previous.calibration:
                self._revoked = True
                raise ValueError("calibration_changed")
            if source != previous.source:
                raise ValueError("source_mismatch")
            if frames and stamp <= previous.stamp_ns:
                raise ValueError("stale_or_duplicate_scan")
        if graph is not None and (not graph.is_current or not frames or graph.source != source
                or (graph.base, graph.clock, graph.scene_version) != scene or graph.stamp_ns != stamp):
            raise ValueError("unbound_scene_graph")

        config = self.config
        inputs, outcomes, evidence_views = [], [], []
        camera_evidence = []
        intrinsics = self._intrinsics.copy()
        camera_stamps = self._camera_stamps.copy()
        for view in views:
            frame = view.frame
            fingerprint = observation_digest(frame)
            if frame.depth_time_ns <= camera_stamps.get(frame.camera, -1):
                raise ValueError("stale_or_duplicate_observation")
            camera_stamps[frame.camera] = frame.depth_time_ns
            intrinsics_hash = digest(frame.K, frame.valid.shape)
            if intrinsics.get(frame.camera, intrinsics_hash) != intrinsics_hash:
                self._revoked = True
                raise ValueError("camera_calibration_changed")
            intrinsics[frame.camera] = intrinsics_hash
            origin, points, short, support_depth, depth, excluded = prepare_scan(view, config, self.mode == "dynamic")
            camera_free, camera_occupied = self._backend.scan(origin, points, short)
            if self.mode == "dynamic":
                camera_free = center_supported_free(camera_free, frame, support_depth, config)
            camera_evidence.append((frame.depth_time_ns, camera_free - camera_occupied, camera_occupied))
            if not len(points):
                outcomes.append(f"no_valid_depth:{frame.camera}")
            inputs.append((frame.camera, frame.depth_time_ns, fingerprint, excluded))
            evidence_views.append((frame, depth))
        observed = {camera: (stamp_ns, fingerprint) for camera, stamp_ns, fingerprint, _ in inputs}
        if graph is not None and any(observed.get(view.camera_id) != (view.stamp_ns, view.observation_digest)
                                     for node in graph.nodes for view in node.view_evidence):
            raise ValueError("scene_observation_mismatch")
        cells = {cell.key: cell for cell in previous.entries} if previous is not None else {}
        pending = self._pending.copy()
        sequence, last_event_stamp = self._event_sequence, self._event_stamp
        event_ids = self._event_ids.copy()
        accepted_events = []
        if self.mode == "dynamic":
            accepted_events, sequence, last_event_stamp = self._apply_events(
                events, event_ids, sequence, last_event_stamp, scene, stamp, bool(frames), outcomes)
            for hint in accepted_events:
                pending[hint.id] = PendingRegion(hint, tuple(sorted(self._region_keys(cells, hint))))
            if sum(len(region.unresolved) for region in pending.values()) > 4 * config.max_cells:
                raise ValueError("pending_region_capacity_exceeded")
        if accepted_events:
            stamp = max(stamp, accepted_events[-1].stamp_ns)
        if not frames and not accepted_events:
            raise ValueError("no_new_observation_or_event")
        free, occupied, observed_ns = set(), set(), {}
        for capture_time, frees, hits in sorted(camera_evidence, key=lambda item: item[0]):
            later_hints = [region.hint for region in pending.values() if capture_time <= region.hint.stamp_ns]
            for hint in later_hints:
                frees = frees - self._region_keys(frees, hint)
                hits = hits - self._region_keys(hits, hint)
            free.update(frees)
            occupied.update(hits)
            observed_ns.update(dict.fromkeys(frees | hits, capture_time))
        free, occupied = self._within_map(free), self._within_map(occupied)
        conflict = free & occupied if self.mode == "dynamic" else set()
        free -= occupied
        occupied -= conflict
        if len(cells.keys() | free | occupied | conflict) > config.max_cells:
            raise ValueError("map_capacity_exceeded")
        touched_instances = {region.hint.instance for region in pending.values()}
        confirmed = free | occupied
        for event_id, region in tuple(pending.items()):
            unresolved = set(region.unresolved)
            unresolved.update(self._region_keys(conflict, region.hint))
            remaining = tuple(sorted(unresolved - confirmed))
            if not remaining and (unresolved or self._region_keys(confirmed, region.hint)):
                del pending[event_id]
            else:
                pending[event_id] = replace(region, unresolved=remaining)
        if sum(len(region.unresolved) for region in pending.values()) > 4 * config.max_cells:
            raise ValueError("pending_region_capacity_exceeded")
        pending_keys = {key for region in pending.values() for key in region.unresolved}
        for key, old in tuple(cells.items()):
            if key in pending_keys:
                cells[key] = Cell(key, "pending", old.observed_ns)
            elif stamp - old.observed_ns > config.max_age_ns:
                cells[key] = Cell(key, "expired", old.observed_ns)
        if self.mode == "dynamic":
            self._expire_shadowed_free(cells, free | occupied | conflict, evidence_views)
        if self.mode == "static":
            free = {key for key in free if key not in cells or cells[key].state != "occupied"}
        backend = self._backend.updated(free, occupied)
        for state, keys in (("free", free), ("occupied", occupied), ("conflict", conflict)):
            for key in keys:
                sensed = state
                if self.mode == "standard":
                    sensed = "occupied" if backend.occupied(key) else "free"
                cells[key] = Cell(key, sensed, observed_ns[key])
        if conflict:
            outcomes.append("cross_camera_conflict")
        pending_instances = {region.hint.instance for region in pending.values()}
        if graph is not None:
            objects = graph._owner.spatial_evidence(
                graph, cells, pending_instances, touched_instances, free, evidence_views, config, previous)
            if not graph.is_current:
                raise ValueError("scene_graph_superseded")
        else:
            objects = self._unobserved_objects(previous, pending_instances, touched_instances, stamp, bool(frames))
        entries = tuple(cells[k] for k in sorted(cells))
        old = {} if previous is None else {cell.key: cell for cell in previous.entries}
        changed = tuple(cell.key for cell in entries if cell.key not in old or cell.state != old[cell.key].state)
        event_records = tuple((e.id, e.sequence, e.stamp_ns, e.instance, e.lower_m, e.upper_m, e.phase, e.result)
                              for e in accepted_events)
        snapshot = OccupancySnapshot("", *scene, calibration, stamp, source, tuple(inputs), event_records,
                                     changed, entries, objects, tuple(outcomes), tuple(sorted(backend.stats().items())),
                                     config, self.mode, backend.name, None if previous is None else previous.version,
                                     tuple(pending.values()))
        snapshot = replace(snapshot, version=snapshot.evidence_version())
        if frames:
            self._scene_frame = graph
        self._backend, self._snapshot, self._intrinsics, self._camera_stamps = (
            backend, snapshot, intrinsics, camera_stamps)
        self._event_ids, self._event_sequence, self._event_stamp, self._pending = (
            event_ids, sequence, last_event_stamp, pending)
        return snapshot

    def _expire_shadowed_free(self, cells, observed, views):
        # A new nearer surface invalidates old free evidence without claiming
        # to know what is behind it. Historical occupied evidence is retained.
        keys = [key for key, cell in cells.items() if cell.state == "free" and key not in observed]
        if not keys or not views:
            return
        points = (np.asarray(keys) + .5) * self.config.resolution_m
        shadow = np.zeros(len(keys), bool)
        for frame, depth in views:
            optical, measured = measured_depth_at(frame, depth, points)
            shadow |= measured + self.config.depth_margin_m < optical
        for key, blocked in zip(keys, shadow):
            if blocked:
                cells[key] = replace(cells[key], state="expired")

    def _unobserved_objects(self, previous, pending_instances, touched_instances, stamp, has_frames):
        if previous is None:
            return ()
        result = []
        for item in previous.objects:
            if item.instance in pending_instances:
                status = "pending"
            elif stamp - item.observed_ns > self.config.max_age_ns:
                status = "expired"
            elif has_frames or item.instance in touched_instances:
                status = "unobserved"
            else:
                result.append(item)
                continue
            result.append(replace(item, status=status, invalidates_reconstruction=True))
        return tuple(result)

    def _within_map(self, keys):
        if not keys:
            return set()
        ordered = list(keys)
        centers = (np.asarray(ordered) + .5) * self.config.resolution_m
        keep = np.all((centers >= self.config.lower_m) & (centers < self.config.upper_m), axis=1)
        return {key for key, inside in zip(ordered, keep) if inside}

    def _region_keys(self, keys, hint):
        if not keys:
            return set()
        keys = list(keys)
        points = (np.asarray(keys) + .5) * self.config.resolution_m
        in_region = np.all((points >= hint.lower_m) & (points < hint.upper_m), axis=1)
        return {key for key, inside in zip(keys, in_region) if inside}

    def _apply_events(self, events, event_ids, sequence, event_stamp, scene, stamp, has_frames, outcomes):
        accepted = []
        for hint in events:
            if not isinstance(hint, EventHint):
                raise ValueError("invalid_execution_event")
            if hint.scene_version != scene[2]:
                outcomes.append("event_scene_mismatch")
            elif hint.id in event_ids:
                outcomes.append("duplicate_event")
            elif ((sequence is not None and hint.sequence <= sequence)
                  or (event_stamp is not None and hint.stamp_ns < event_stamp)
                  or (self.current is not None and hint.stamp_ns < self.current.stamp_ns)):
                outcomes.append("event_out_of_order")
            elif has_frames and hint.stamp_ns > stamp:
                outcomes.append("event_after_scan")
            else:
                if len(event_ids) >= self.config.max_events:
                    raise ValueError("event_capacity_exceeded")
                if sequence is not None and hint.sequence > sequence + 1:
                    outcomes.append("event_sequence_gap")
                sequence, event_stamp = hint.sequence, hint.stamp_ns
                event_ids.add(hint.id)
                accepted.append(hint)
        return accepted, sequence, event_stamp
