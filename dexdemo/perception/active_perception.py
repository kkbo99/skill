"""Task-local sensing proposals and stop decisions over existing L3 evidence."""
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from itertools import product

import numpy as np

from dexdemo.core.task_spec import AffordanceRegion
from .active_sufficiency import fixture_surface, semantic_surface
from .occupancy import ray_keys
from .reconstruction import digest, support
from .scene_geometry import observed_states


STRATEGIES = {"generic", "occlusion", "task", "uncertainty"}
EVIDENCED = {"free", "occupied"}
PROPOSAL_SCHEMA = "observation-request-1"


@dataclass(frozen=True)
class TaskRegion:
    id: str
    lower_m: tuple
    upper_m: tuple
    source: str = "test_roi"
    base: str | None = None
    evidence: str | None = None
    action: str | None = None

    def __post_init__(self):
        low, high = np.asarray(self.lower_m), np.asarray(self.upper_m)
        if (not self.id or self.source not in {"test_roi", "affordance"}
                or (self.source == "affordance" and not all((self.base, self.evidence, self.action)))
                or low.shape != (3,) or high.shape != (3,)
                or not np.isfinite([low, high]).all() or not np.all(low < high)):
            raise ValueError("invalid base-frame task region")
        object.__setattr__(self, "lower_m", tuple(map(float, low)))
        object.__setattr__(self, "upper_m", tuple(map(float, high)))


    @classmethod
    def from_affordance(cls, affordance: AffordanceRegion, *, base, margin_m):
        """Use an existing allowed affordance whose points are already in base."""
        if (affordance.frame != base or affordance.contact_policy != "allowed" or not affordance.points_m
                or not np.isfinite(margin_m) or margin_m <= 0):
            raise ValueError("base-frame allowed affordance and a positive region margin required")
        points = np.asarray(affordance.points_m)
        return cls(affordance.region, tuple(points.min(axis=0) - margin_m),
                   tuple(points.max(axis=0) + margin_m), "affordance", base,
                   affordance.evidence, affordance.action)


@dataclass(frozen=True, eq=False)
class ViewCandidate:
    id: str
    T_base_optical: np.ndarray
    K: np.ndarray
    width: int
    height: int
    travel_cost: float
    feasibility: str
    valid_until_ns: int
    scene_version: str
    calibration: str
    source: str = "simulation_proxy"

    def __post_init__(self):
        pose, camera = (np.array(value, dtype=float, copy=True) for value in (self.T_base_optical, self.K))
        if (not all((self.id, self.scene_version, self.calibration))
                or self.source not in {"simulation_proxy", "worker_a_verified"}
                or self.feasibility not in {"reachable", "collision", "unreachable", "unknown"}
                or type(self.valid_until_ns) is not int or self.valid_until_ns < 0
                or any(type(n) is not int or n <= 0 for n in (self.width, self.height))
                or not np.isfinite(self.travel_cost) or self.travel_cost < 0
                or pose.shape != (4, 4) or camera.shape != (3, 3)
                or not np.isfinite(pose).all() or not np.isfinite(camera).all()
                or not np.allclose(pose[3], [0, 0, 0, 1])
                or not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-7, rtol=0)
                or not np.isclose(np.linalg.det(pose[:3, :3]), 1.)
                or not np.allclose(camera[2], [0, 0, 1]) or min(camera[0, 0], camera[1, 1]) <= 0):
            raise ValueError("invalid calibrated candidate or feasibility binding")
        pose.flags.writeable = camera.flags.writeable = False
        object.__setattr__(self, "T_base_optical", pose)
        object.__setattr__(self, "K", camera)


@dataclass(frozen=True)
class ActiveConfig:
    max_views: int = 5
    max_candidates: int = 24
    max_grid_cells: int = 1800
    max_range_m: float = 1.4
    max_evidence_age_ns: int = 500_000_000
    request_ttl_ns: int = 120_000_000
    min_views: int = 2
    min_points: int = 40
    min_baseline_m: float = .035
    min_roi_coverage: float = .4
    min_measured_coverage: float = .85
    min_normal_fraction: float = .30
    max_sigma_m: float = .008
    unknown_transmittance: float = .8
    min_gain: float = .00005
    surface_spacing_m: float = .005
    min_surface_views: int = 3
    max_surface_novelty: float = .25
    min_fixture_clear_corridors: int = 2
    min_surface_corroboration: float = .65
    min_surface_parallax_deg: float = 30.

    def __post_init__(self):
        limits = (self.max_views, self.max_candidates, self.max_grid_cells, self.max_evidence_age_ns,
                  self.request_ttl_ns, self.min_views, self.min_points, self.min_surface_views,
                  self.min_fixture_clear_corridors)
        fractions = (self.min_roi_coverage, self.min_measured_coverage, self.min_normal_fraction,
                     self.max_surface_novelty, self.min_surface_corroboration)
        positives = (self.max_range_m, self.min_baseline_m, self.max_sigma_m, self.min_gain, self.surface_spacing_m)
        if (any(type(n) is not int or n <= 0 for n in limits)
                or any(not 0 < n <= 1 for n in fractions)
                or any(not np.isfinite(n) or n <= 0 for n in positives)
                or not 0 < self.min_surface_parallax_deg < 180
                or not 0 < self.unknown_transmittance < 1):
            raise ValueError("invalid active perception limits")


@dataclass(frozen=True)
class CandidateScore:
    candidate_id: str
    gain: float
    score: float
    reason: str
    critical_gain: float = 0.
    context_gain: float = 0.
    visible_cells: int = 0


@dataclass(frozen=True)
class ObservationRequest:
    schema: str
    version: str
    task_id: str
    instance_id: str
    region: TaskRegion
    candidate_id: str
    T_base_optical: tuple
    K: tuple
    image_size: tuple
    scene_version: str
    calibration: str
    occupancy_version: str
    geometry_version: str
    expected_gain: float
    issued_ns: int
    valid_until_ns: int
    reasons: tuple[str, ...]
    feasibility_source: str
    semantic_evidence_version: str | None = None

    def payload(self):
        result = asdict(self)
        result.pop("version")
        if self.semantic_evidence_version is None:
            result.pop("semantic_evidence_version")
        return result

    def verify(self, atlas, session, *, now_ns):
        """Check freshly before consumption. This proposal grants no movement rights."""
        if type(now_ns) is not int or not self.issued_ns <= now_ns <= self.valid_until_ns:
            raise ValueError("observation_request_expired")
        snapshot = atlas.verify(self.occupancy_version, now_ns=now_ns)
        if ((snapshot.scene_version, snapshot.calibration) != (self.scene_version, self.calibration)
                or session.task.id != self.task_id or session.instance != self.instance_id
                or session.current_reason or self.geometry_version != session.evidence_version()
                or self.version != digest(self.payload())):
            raise ValueError("observation_request_binding_changed")
        if snapshot.source == "semantic_prediction":
            from .active_evidence import verify_semantic_evidence

            graph = session._scene_owner.current_frame if session._scene_owner is not None else None
            if graph is None:
                raise ValueError("observation_request_binding_changed")
            states = observed_states(graph, occupancy=atlas, occupancy_version=self.occupancy_version, now_ns=now_ns)
            if (not any(state.instance == session.instance for state in states)
                    or verify_semantic_evidence(graph, session, self.region).version != self.semantic_evidence_version):
                raise ValueError("observation_request_binding_changed")


@dataclass(frozen=True)
class Assessment:
    action: str
    reasons: tuple[str, ...]
    request: ObservationRequest | None = None
    scores: tuple[CandidateScore, ...] = ()
    metrics: dict | None = None


def _axes(lower, upper, resolution):
    first = np.ceil(np.asarray(lower) / resolution - .5).astype(int)
    end = np.ceil(np.asarray(upper) / resolution - .5).astype(int)
    return first, end


def _grid(snapshot, region, config):
    resolution = snapshot.config.resolution_m
    first, end = _axes(region.lower_m, region.upper_m, resolution)
    low, high = _axes(snapshot.config.lower_m, snapshot.config.upper_m, resolution)
    if np.any(first < low) or np.any(end > high):
        raise ValueError("task_region_outside_map")
    start, stop = np.maximum(first - 1, low), np.minimum(end + 1, high)
    count = int(np.prod(stop - start))
    if count > config.max_grid_cells or np.any(end <= first):
        raise ValueError("task_region_grid_budget")
    keys = tuple(product(*(range(a, b) for a, b in zip(start, stop))))
    critical = np.all((np.asarray(keys) >= first) & (np.asarray(keys) < end), axis=1)
    return keys, critical, low, high


@lru_cache(maxsize=8192)
def _ray(origin, key, resolution):
    point = (np.asarray(key) + .5) * resolution
    return tuple(ray_keys(np.asarray(origin), point, resolution))


def _visibility(snapshot, candidate, keys, values, strategy, config):
    origin = candidate.T_base_optical[:3, 3]
    if not len(keys):
        return np.empty(0)
    points = (np.asarray(keys) + .5) * snapshot.config.resolution_m
    optical = (points - origin) @ candidate.T_base_optical[:3, :3]
    valid = (optical[:, 2] > 0) & (np.linalg.norm(optical, axis=1) <= config.max_range_m)
    projected = optical[valid] @ candidate.K.T
    pixels = projected[:, :2] / projected[:, 2, None]
    in_fov = np.all((pixels >= -.5) & (pixels < [candidate.width - .5, candidate.height - .5]), axis=1)
    probabilities = np.zeros(len(keys))
    source = tuple(origin.tolist())
    outside = np.any(origin < snapshot.config.lower_m) or np.any(origin >= snapshot.config.upper_m)
    for index in np.flatnonzero(valid)[in_fov]:
        path = _ray(source, keys[index], snapshot.config.resolution_m)
        if any(values.get(key) == "occupied" for key in path):
            continue
        if strategy == "generic":
            probabilities[index] = 1.
        else:
            # Unknown segments contribute a non-unit probability, including an
            # external approach segment if the camera lies beyond the mapped ROI shell.
            low = snapshot.config.lower_m
            high = snapshot.config.upper_m
            resolution = snapshot.config.resolution_m
            gaps = sum(values.get(key) != "free" and all(lo <= (k + .5) * resolution < hi
                        for k, lo, hi in zip(key, low, high)) for key in path)
            probabilities[index] = config.unknown_transmittance ** (gaps + int(outside))
    return probabilities


def score_views(snapshot, region, candidates, *, now_ns, observed_ids=(), origins=(),
                config=ActiveConfig(), strategy="uncertainty", sigma_m=None):
    if strategy not in STRATEGIES:
        raise ValueError("unknown view scoring strategy")
    candidates = tuple(candidates)
    if len(candidates) > config.max_candidates or len({view.id for view in candidates}) != len(candidates):
        raise ValueError("invalid candidate pool size or duplicate ID")
    keys, critical, _, _ = _grid(snapshot, region, config)
    values = {cell.key: cell.state for cell in snapshot.entries}
    needed = np.array([values.get(key) not in EVIDENCED for key in keys], dtype=bool)
    target_keys = tuple(key for key, keep in zip(keys, needed) if keep)
    target_class = critical[needed]
    prior_origins = np.asarray(origins).reshape(-1, 3)
    midpoint = (np.asarray(region.lower_m) + region.upper_m) * .5
    scores = []
    for view in candidates:
        origin = view.T_base_optical[:3, 3]
        if (view.scene_version, view.calibration) != (snapshot.scene_version, snapshot.calibration):
            reason = "candidate_binding_mismatch"
        elif view.source == "simulation_proxy" and snapshot.source == "semantic_prediction":
            reason = "unverified_real_feasibility"
        elif now_ns > view.valid_until_ns:
            reason = "candidate_expired"
        elif view.feasibility != "reachable":
            reason = view.feasibility
        elif view.id in observed_ids or (len(prior_origins) and
                np.min(np.linalg.norm(prior_origins - origin, axis=1)) < .005):
            reason = "repeat_view"
        else:
            reason = None
        if reason:
            scores.append(CandidateScore(view.id, 0., 0., reason))
            continue
        chances = _visibility(snapshot, view, target_keys, values, strategy, config)
        important = float(chances[target_class].sum() / max(1, critical.sum()))
        context = float(chances[~target_class].sum() / max(1, (~critical).sum()))
        weight = .85 if strategy in {"task", "uncertainty"} else .5
        gain = weight * important + (1 - weight) * context
        quality = 1 / (1 + (np.linalg.norm(origin - midpoint) / config.max_range_m) ** 2)
        if strategy == "uncertainty":
            quality *= .5 if sigma_m is None else 1 / (1 + (sigma_m / config.max_sigma_m) ** 2)
        diversity = 1. if not len(prior_origins) else min(
            1., float(np.min(np.linalg.norm(prior_origins - origin, axis=1)) / .25))
        rank = gain * quality * (.6 + .4 * diversity) / (1 + view.travel_cost)
        usable_gain = important if strategy in {"task", "uncertainty"} else gain
        scores.append(CandidateScore(view.id, gain, float(rank),
                                     "eligible" if usable_gain >= config.min_gain else "zero_gain",
                                     important, context, int(np.count_nonzero(chances))))
    return tuple(scores)


def assess(session, atlas, occupancy_version, region, candidates, *, now_ns, observed_ids=(),
           sigma_m=None, graph=None, config=ActiveConfig(), strategy="uncertainty",
           uncertainty_source="unspecified", pose_unobservable=False):
    """Evaluate three independent gates. Live uncertainty comes only from scene-owned evidence.

    The caller uncertainty label is retained for API compatibility and has no authority.
    """
    if type(now_ns) is not int or now_ns < 0 or strategy not in STRATEGIES:
        raise ValueError("observation clock timestamp and valid strategy are required")
    try:
        snapshot = atlas.verify(occupancy_version, now_ns=now_ns)
    except ValueError as error:
        return Assessment("invalidated", (str(error),))
    if session.current_reason:
        return Assessment("invalidated", (session.current_reason,))
    if snapshot.source != session.source or snapshot.calibration != session.calibration:
        return Assessment("invalidated", ("scene_or_calibration_changed",))
    semantic = None
    if snapshot.source == "semantic_prediction":
        if (region.source, region.base, region.action) != ("affordance", snapshot.base, session.task.action):
            return Assessment("invalidated", ("task_region_provenance_unavailable",))
        if graph is None:
            return Assessment("invalidated", ("live_scene_required",))
        try:
            states = observed_states(graph, occupancy=atlas, occupancy_version=occupancy_version, now_ns=now_ns)
        except ValueError as error:
            return Assessment("invalidated", (str(error),))
        if not any(state.instance == session.instance for state in states):
            return Assessment("invalidated", ("instance_evidence_unavailable",))
        from .active_evidence import verify_semantic_evidence

        try:
            semantic = verify_semantic_evidence(graph, session, region)
        except ValueError as error:
            return Assessment("invalidated", (str(error),))
        sigma_m = semantic.sigma_m
    elif sigma_m is not None and (not np.isfinite(sigma_m) or sigma_m < 0):
        raise ValueError("invalid point uncertainty")
    if session.surfaces and (any((surf.base, surf.clock, surf.scene_version) !=
                                 (snapshot.base, snapshot.clock, snapshot.scene_version) for surf in session.surfaces)
                             or session.surfaces[-1].stamp_ns > snapshot.stamp_ns):
        return Assessment("invalidated", ("scene_or_calibration_changed",))
    if session.records and not 0 <= now_ns - session.records[0]["stamp_ns"] <= config.max_evidence_age_ns:
        return Assessment("invalidated", ("geometry_evidence_expired",))
    state = next((obj for obj in snapshot.objects if obj.instance == session.instance), None)
    if state is not None and (state.status in {"conflict", "expired", "pending"} or state.invalidates_reconstruction):
        return Assessment("invalidated", ("instance_" + state.status,))
    keys, critical, low, high = _grid(snapshot, region, config)
    values = {cell.key: cell.state for cell in snapshot.entries}
    sampled = np.array([values.get(key) in EVIDENCED for key in keys])
    roi_coverage = float(np.mean(sampled[critical]))
    inside = [cell for cell in snapshot.entries if all(l <= k < h for k, l, h in zip(cell.key, low, high))]
    unresolved = int(np.prod(high - low)) - sum(cell.state in EVIDENCED for cell in inside)
    geom = support(session.points, session.surfaces, session.origins, .005)
    points = session.points
    roi_points = int(np.count_nonzero(np.all((points >= region.lower_m) & (points < region.upper_m), axis=1)))
    measurement = {
        "measurement_unavailable": not session.surfaces or bool(session.latest_rejection),
        "weak_surface_support": (roi_points < config.min_points or geom["worst_view"] < config.min_measured_coverage
                                 or geom["normal_fraction"] < config.min_normal_fraction),
        "insufficient_view_diversity": (len(session.surfaces) < config.min_views
                                         or geom["view_baseline_m"] < config.min_baseline_m),
        "uncertainty_unknown": (strategy == "uncertainty" or semantic is not None) and sigma_m is None,
        "uncertainty_above_limit": ((strategy == "uncertainty" or semantic is not None)
                                    and sigma_m is not None and sigma_m > config.max_sigma_m),
    }
    if semantic is None:
        patches = [surface.xyz_m[np.all((surface.xyz_m >= region.lower_m)
                                        & (surface.xyz_m < region.upper_m), axis=1)]
                   for surface in session.surfaces]
        surface_ok, clearance_ok, detail = fixture_surface(
            patches, session.origins, snapshot.config, values, config)
    else:
        surface_ok, clearance_ok, detail = semantic_surface(
            semantic.affordance, session.surfaces, snapshot.config, values, config)
        detail["semantic_evidence_version"] = semantic.version
    critical_conflict = any(values.get(key) in {"conflict", "pending"}
                            for key, roi in zip(keys, critical) if roi)
    clearance = {
        "approach_clearance_unverified": not clearance_ok,
        "critical_region_unobserved": roi_coverage < config.min_roi_coverage,
        "critical_space_conflict": critical_conflict,
    }
    if pose_unobservable:
        measurement["pose_unobservable"] = True
    measurement_ok = not any(measurement.values())
    reasons = tuple(key for key, failed in {
        **measurement, "functional_surface_unconfirmed": not surface_ok, **clearance}.items() if failed)
    metrics = dict(critical_coverage=roi_coverage, critical_unknown=int((~sampled & critical).sum()),
                   global_unknown=unresolved, roi_points=roi_points, sigma_m=sigma_m,
                   measurement_sufficient=measurement_ok, functional_surface_sufficient=surface_ok,
                   clearance_sufficient=not any(clearance.values()), **detail, **geom)
    if atlas.current is not snapshot or (semantic is not None and not graph.is_current):
        return Assessment("invalidated", ("active_evidence_superseded",))
    if not reasons:
        metrics.update(occupancy_version=snapshot.version, geometry_version=session.evidence_version(),
                       scene_version=snapshot.scene_version, calibration=snapshot.calibration, source=snapshot.source)
        return Assessment("ready_for_planning", (), metrics=metrics)
    if max(len(observed_ids), len(session.records)) >= config.max_views:
        return Assessment("insufficient_evidence", (*reasons, "view_budget_exhausted"), metrics=metrics)
    candidates = tuple(candidates)
    scores = score_views(snapshot, region, candidates, now_ns=now_ns, observed_ids=observed_ids,
                         origins=session.origins, config=config, strategy=strategy, sigma_m=sigma_m)
    eligible = sorted((item for item in scores if item.reason == "eligible"),
                      key=lambda item: (-item.score, item.candidate_id))
    if not eligible:
        detail = "zero_information_gain" if any(item.reason == "zero_gain" for item in scores) else "no_usable_candidate"
        return Assessment("insufficient_evidence", (*reasons, detail), scores=scores, metrics=metrics)
    best = eligible[0]
    view = next(item for item in candidates if item.id == best.candidate_id)
    expiry = min(view.valid_until_ns, now_ns + config.request_ttl_ns,
                 snapshot.stamp_ns + snapshot.config.max_age_ns)
    if session.records:
        expiry = min(expiry, session.records[0]["stamp_ns"] + config.max_evidence_age_ns)
    request = ObservationRequest(PROPOSAL_SCHEMA, "", session.task.id, session.instance, region, view.id,
                                 tuple(map(tuple, view.T_base_optical.tolist())), tuple(map(tuple, view.K.tolist())),
                                 (view.width, view.height), snapshot.scene_version, snapshot.calibration,
                                 snapshot.version, session.evidence_version(), best.gain, now_ns, expiry,
                                 reasons, view.source, semantic.version if semantic is not None else None)
    request = replace(request, version=digest(request.payload()))
    return Assessment("request_observation", reasons, request, scores, metrics)
