"""Replay frozen simulated RGB-D candidates and grade the finalized log with separate reference geometry."""

import argparse
from collections import Counter
from dataclasses import asdict, is_dataclass, replace
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import platform
from time import perf_counter_ns, process_time_ns

import numpy as np
from scipy.spatial import cKDTree

from dexdemo.core.task_spec import Predicate, TaskSpec
from dexdemo.perception.occupancy import OccupancyConfig, OccupancyMap, ScanView
from dexdemo.perception.reconstruction import EMPTY, ReconstructionConfig, ReconstructionSession, select_geometry
from dexdemo.perception.rgbd import load_observation, observation_digest


SOURCE = "oracle_fixture"
FIXED_COUNTS = {"fixed_single": 1, "fixed_double": 2, "fixed_multi": 5}
ACTIVE_MODES = ("generic", "occlusion", "task", "uncertainty")
MODES = (*FIXED_COUNTS, "legacy", *ACTIVE_MODES)
CAPTURE_MATRIX = Path("config/perception/spec40-capture.json")
MAX_VIEWS = 5
CAPTURE_STEP_NS = 100_000_000
MAP = OccupancyConfig(resolution_m=.025, lower_m=(-.5, -.5, 0.), upper_m=(.5, .5, .45))
NOISE_SIGMA = dict(pixel_px=.25, depth_m=.001, extrinsic_translation_m=.0002,
                   extrinsic_rotation_rad=.001, kinematic_translation_m=.0002,
                   kinematic_rotation_rad=.001)
GRADE = dict(voxel_m=.005, distance_m=.008, min_coverage=.8, min_precision=.95)


def file_digest(path):
    return sha256(path.read_bytes()).hexdigest()


def _wire(value):
    if is_dataclass(value):
        return asdict(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"cannot serialize {type(value).__name__}")


def write_json(path, payload):
    with path.open("x") as output:
        json.dump(payload, output, indent=2, allow_nan=False, default=_wire)
        output.write("\n")


def read_json(path):
    return json.loads(path.read_text())


def policy(backend, matrix=CAPTURE_MATRIX):
    """Bind the experiment settings and algorithms before scoring independent cases."""
    from dexdemo.perception.active_perception import ActiveConfig

    root = Path(__file__).resolve().parents[2]
    inputs = [Path(__file__).resolve(), root / "scripts/perception/spec40_capture.py"]
    inputs += [root / f"dexdemo/perception/{name}.py" for name in (
        "active_perception", "active_evidence", "active_sufficiency", "scene_geometry", "uncertainty",
        "occupancy", "octomap_backend", "rgbd", "reconstruction", "geometry")]
    inputs += [root / CAPTURE_MATRIX, root / "scripts/perception/octomap/bridge.cpp"]
    matrix_digest = file_digest(matrix)
    try:
        simulator_version = version("mujoco")
    except PackageNotFoundError:
        simulator_version = None
    return dict(schema_version="spec40-policy-2", max_views=MAX_VIEWS, capture_step_ns=CAPTURE_STEP_NS,
                capture_matrix_sha256=matrix_digest,
                mujoco_version=simulator_version,
                fixed_counts=FIXED_COUNTS, legacy_profile="select_geometry_defaults",
                reconstruction=asdict(ReconstructionConfig(max_views=MAX_VIEWS)),
                occupancy=asdict(MAP), occupancy_backend=backend, active=asdict(ActiveConfig(max_views=MAX_VIEWS)),
                noise_simulation_assumptions=NOISE_SIGMA, independent_grade=GRADE,
                files={str(path.relative_to(root)): file_digest(path) for path in inputs if path.is_file()})


def freeze(output, backend, matrix=CAPTURE_MATRIX):
    write_json(output, policy(backend, matrix))


def _load_manifests(capture, split):
    names = []
    for path in sorted(capture.glob("*/manifest.json")):
        manifest = read_json(path)
        if manifest["schema_version"] != "spec40-manifest-1" or manifest["case_id"] != path.parent.name:
            raise ValueError(f"unexpected replay case manifest {path}")
        if manifest["split"] == split:
            names.append((path.parent, manifest, file_digest(path)))
    if not names:
        raise ValueError(f"no captures in split {split}")
    return names


def _candidates(manifest):
    candidates = {}
    for spec in manifest["candidates"]:
        name, intrinsics = spec["candidate_id"], spec["intrinsics"]
        if (name in candidates or Path(name).name != name or name in {".", ".."} or not name
                or type(spec["feasible"]) is not bool):
            raise ValueError("invalid or repeated candidate ID or feasibility")
        transform = np.asarray(spec["optical_to_world"])
        K = np.array([[intrinsics["fx"], 0., intrinsics["cx"]],
                      [0., intrinsics["fy"], intrinsics["cy"]], [0., 0., 1.]])
        candidates[name] = dict(transform=transform, K=K, width=intrinsics["width"],
                                height=intrinsics["height"], feasible=spec["feasible"])
    order = manifest.get("fixed_order", list(candidates))
    if len(set(order)) != len(order) or set(order) != set(candidates):
        raise ValueError("fixed order must be a permutation of the candidate pool")
    initial = manifest["initial_candidate_id"]
    if initial not in candidates or not candidates[initial]["feasible"]:
        raise ValueError("declared initial view must be available")
    return candidates, [name for name in order if name != initial]


def _acquire(folder, candidate, spec, manifest, index):
    """Only this function opens RGB-D and segmentation, for the already selected candidate."""
    path = folder / f"observations/{candidate}.npz"
    fixture = folder / f"fixtures/{candidate}.npz"
    archive_sha256 = file_digest(path)
    raw = load_observation(path)
    with np.load(fixture, allow_pickle=False) as labels:
        if labels["source"].item() != SOURCE or labels["observation_sha256"].item() != archive_sha256:
            raise ValueError(f"unbound segmentation fixture for {path}")
        identity_matches = (labels["target_id"].item() == manifest["target_id"]
                            and labels["target_label"].item() == manifest["target_label"])
        mask = labels["mask"]
    if (raw.depth_m.shape != (spec["height"], spec["width"]) or not np.allclose(raw.K, spec["K"], rtol=0, atol=1e-8)
            or not np.allclose(raw.T_base_optical, spec["transform"], rtol=0, atol=1e-8)):
        raise ValueError(f"selected RGB-D does not match candidate calibration {path}")
    if mask.dtype != bool or mask.shape != raw.valid.shape:
        raise ValueError(f"expected aligned Boolean segmentation fixture for {path}")
    stamp = (index + 1) * CAPTURE_STEP_NS
    replay_frame = replace(raw, rgb_time_ns=stamp + raw.rgb_time_ns - raw.depth_time_ns,
                           depth_time_ns=stamp, pose_time_ns=stamp + raw.pose_time_ns - raw.depth_time_ns)
    capture_record = dict(rgbd_sha256=archive_sha256, fixture_sha256=file_digest(fixture),
                          capture_times_ns=list(raw.times_ns), replay_times_ns=list(replay_frame.times_ns),
                          observation_digest=observation_digest(replay_frame), scene_version=raw.scene_version,
                          base=raw.base, clock=raw.clock, valid_depth_pixels=int(raw.valid.sum()),
                          target_valid_pixels=int((raw.valid & mask).sum()), fixture_source=SOURCE)
    return replay_frame, mask, identity_matches, capture_record


def _uncertainty(frame, surface):
    from dexdemo.perception.uncertainty import NoiseModel, propagate

    noise = NOISE_SIGMA
    model = NoiseModel(np.eye(2) * noise["pixel_px"]**2, noise["depth_m"]**2,
                       np.eye(3) * noise["extrinsic_translation_m"]**2,
                       np.eye(3) * noise["extrinsic_rotation_rad"]**2,
                       np.eye(3) * noise["kinematic_translation_m"]**2,
                       np.eye(3) * noise["kinematic_rotation_rad"]**2)
    matrices = propagate(frame, surface.uv, model)
    return np.sqrt(np.maximum(0., np.linalg.eigvalsh(matrices)[:, -1]))


def _time(wall, cpu):
    return dict(wall_ms=(perf_counter_ns() - wall) / 1e6, cpu_ms=(process_time_ns() - cpu) / 1e6)


def _fixed_decision(mode, session, observed, order, candidates, budget):
    # Fixed baselines declare readiness at their predetermined count on any
    # current accepted surface. Assessing false readiness is the evaluator's job.
    metrics = {}
    reasons = ()
    if mode == "legacy":
        _, old = select_geometry([session])
        metrics, reasons = old, tuple(old["reasons"])
        if old["action"] == "retain":
            return dict(action="ready_for_planning", reasons=("legacy_retain",), metrics=metrics, scores=(), request=None)
        limit = budget
    else:
        limit = FIXED_COUNTS[mode]
        if len(observed) == limit and session.records and session.latest_rejection is None:
            return dict(action="ready_for_planning", reasons=("fixed_protocol_complete",), metrics=metrics,
                        scores=(), request=None)
    scores = tuple(dict(candidate_id=name, reason=("already_observed" if name in observed
                                                   else "ordered" if candidates[name]["feasible"] else "unreachable"))
                   for name in order)
    selected = next((name for name in order if name not in observed and candidates[name]["feasible"]), None)
    if len(observed) >= limit:
        action, reason, request = "insufficient_evidence", "view_budget_exhausted", None
    elif selected is None:
        action, reason, request = "insufficient_evidence", "no_feasible_candidate", None
    else:
        action, reason = "request_observation", "fixed_schedule" if mode != "legacy" else "legacy_requests_view"
        request = dict(kind="scheduled", candidate_id=selected, expected_gain=None)
    return dict(action=action, reasons=(*reasons, reason), metrics=metrics, scores=scores, request=request)


def _active_decision(mode, manifest, candidates, latest, session, atlas, region, frame, observed, sigma_m):
    from dexdemo.perception.active_perception import ActiveConfig, ViewCandidate, assess

    config = ActiveConfig(max_views=MAX_VIEWS)
    current_pose = candidates[latest]["transform"][:3, 3]
    pool = tuple(ViewCandidate(name, spec["transform"], spec["K"], spec["width"], spec["height"],
                               float(np.linalg.norm(spec["transform"][:3, 3] - current_pose)),
                               "reachable" if spec["feasible"] else "unreachable",
                               (MAX_VIEWS + 1) * CAPTURE_STEP_NS, manifest["scene_version"], manifest["calibration"])
                 for name, spec in candidates.items())
    decision = assess(session, atlas, atlas.current.version, region, pool, now_ns=frame.depth_time_ns,
                      observed_ids=tuple(observed), sigma_m=sigma_m, config=config, strategy=mode)
    if decision.request is not None:
        try:
            decision.request.verify(atlas, session, now_ns=frame.depth_time_ns + CAPTURE_STEP_NS)
        except ValueError as error:
            return dict(action="invalidated", reasons=(str(error),), metrics=decision.metrics,
                        scores=decision.scores, request=None)
    return dict(action=decision.action, reasons=decision.reasons, metrics=decision.metrics, scores=decision.scores,
                request=asdict(decision.request) if decision.request is not None else None)


def _run_episode(folder, manifest, manifest_sha256, output, mode, backend):
    candidates, order = _candidates(manifest)
    task = TaskSpec(id="spec40-observe-task-region", action="grasp", timeout_s=1.,
                    goals=[Predicate(kind="held", subject=manifest["target_id"], unit="bool")])
    bounds = (manifest["roi_lower_m"], manifest["roi_upper_m"])
    session = ReconstructionSession(task, manifest["target_id"], manifest["calibration"],
                                    ReconstructionConfig(roi_m=bounds, max_views=MAX_VIEWS), source=SOURCE)
    native = None
    if backend == "octomap":
        from dexdemo.perception.octomap_backend import OctomapBackend

        native = OctomapBackend(MAP.resolution_m)
    atlas = OccupancyMap(MAP, backend=native)
    initial = manifest["initial_candidate_id"]
    request = dict(kind="initial", candidate_id=initial, expected_gain=None)
    path = output / manifest["case_id"] / mode
    path.mkdir(parents=True)
    active = mode in ACTIVE_MODES
    if active:
        from dexdemo.perception.active_perception import TaskRegion

        region = TaskRegion("operation", *bounds)
    episode_wall, episode_cpu = perf_counter_ns(), process_time_ns()
    steps, observed, point_sigmas = [], [], []
    travel_m = 0.
    decision = None
    while request is not None:
        started, cpu = perf_counter_ns(), process_time_ns()
        candidate = request["candidate_id"]
        if candidate in observed or candidate not in candidates or not candidates[candidate]["feasible"]:
            raise ValueError("policy requested a repeated, unknown or unavailable candidate")
        if len(observed) >= MAX_VIEWS:
            raise ValueError("policy exceeded the common view budget")
        position = candidates[candidate]["transform"][:3, 3]
        if observed:
            travel_m += float(np.linalg.norm(position - candidates[observed[-1]]["transform"][:3, 3]))
        before_read_ns = perf_counter_ns() - episode_wall
        frame, mask, identity_matches, capture = _acquire(folder, candidate, candidates[candidate], manifest, len(observed))
        observed.append(candidate)
        acquisition_time = _time(started, cpu)
        ingest_started, ingest_cpu = perf_counter_ns(), process_time_ns()
        snapshot, measured, geometry_version, rejection, sigma_m = None, EMPTY, None, None, None
        if not identity_matches:
            invalidation = "fixture_identity_conflict"
        elif frame.scene_version != manifest["scene_version"]:
            invalidation = "scene_version_changed"
        else:
            invalidation = None
            try:
                snapshot = atlas.update([ScanView(frame)], calibration=manifest["calibration"], source=SOURCE,
                                        expected_version=atlas.current.version if atlas.current else None)
            except ValueError as error:
                invalidation = str(error)
            if invalidation is None:
                update = session.ingest(frame, mask, capture["rgbd_sha256"], stationary=True,
                                        calibration=manifest["calibration"], now_ns=frame.depth_time_ns)
                rejection = update.reason
                geometry_version = session.evidence_version() if session.records and not session.current_reason else None
                invalidation = session.current_reason
                if rejection is None:
                    measured = session.surfaces[-1].xyz_m
                    if active:
                        point_sigmas.append(_uncertainty(frame, session.surfaces[-1]))
                if point_sigmas:
                    sigma_m = float(np.quantile(np.concatenate(point_sigmas), .95))
        ingest_time = _time(ingest_started, ingest_cpu)

        decide_started, decide_cpu = perf_counter_ns(), process_time_ns()
        if invalidation:
            decision = dict(action="invalidated", reasons=(invalidation,), metrics={}, scores=(), request=None)
        elif active:
            decision = _active_decision(mode, manifest, candidates, candidate, session, atlas, region,
                                        frame, observed, sigma_m)
        else:
            decision = _fixed_decision(mode, session, observed, order, candidates, MAX_VIEWS)
        decision_time = _time(decide_started, decide_cpu)
        evidence = path / f"{len(observed):02d}.npz"
        np.savez_compressed(evidence, measured_m=measured, geometry_m=session.points if not invalidation else EMPTY)
        steps.append(dict(candidate_id=candidate, request_before_read=request,
                          selected_at_episode_wall_ns=before_read_ns, capture=capture,
                          capture_times_ns=capture["capture_times_ns"], occupancy_version=snapshot.version if snapshot else None,
                          occupancy_outcomes=snapshot.outcomes if snapshot else (),
                          occupancy_backend_stats=dict(snapshot.native_stats) if snapshot else None,
                          geometry_version=geometry_version,
                          accepted_views=len(session.records), rejection=rejection, sigma_p95_m=sigma_m,
                          travel_m=travel_m, evidence=str(evidence.relative_to(output)),
                          evidence_sha256=file_digest(evidence), decision=decision,
                          timing=dict(acquisition=acquisition_time, integration=ingest_time, decision=decision_time)))
        # A terminal decision has no acquisition path, regardless of available files.
        request = decision["request"] if decision["action"] == "request_observation" else None
        if decision["action"] == "request_observation" and request is None:
            raise ValueError("missing requested candidate")
    return dict(case=manifest["case_id"], split=manifest["split"], manifest_sha256=manifest_sha256,
                target_id=manifest["target_id"], roi_m=bounds, mode=mode, action=decision["action"],
                reasons=decision["reasons"], captures=len(observed), travel_m=travel_m, steps=steps,
                timing=_time(episode_wall, episode_cpu))


def replay(capture, output, split, modes=MODES, frozen_policy=None, backend="numpy",
           matrix=CAPTURE_MATRIX):
    if not modes or len(set(modes)) != len(modes) or not set(modes) <= set(MODES):
        raise ValueError("unknown, repeated or missing comparison mode")
    if split == "holdout" and frozen_policy is None:
        raise ValueError("independent holdout replay requires a previously frozen policy")
    if backend not in {"numpy", "octomap"}:
        raise ValueError("unknown occupancy backend")
    settings = json.loads(json.dumps(policy(backend, matrix), default=_wire))
    if frozen_policy is not None:
        frozen = read_json(frozen_policy)
        if frozen != settings:
            raise ValueError("frozen policy no longer matches replay configuration and code")
    manifests = _load_manifests(capture, split)
    meta_path = capture / "capture_metadata.json"
    capture_metadata = read_json(meta_path) if meta_path.is_file() else None
    if split == "holdout" and (capture_metadata is None
            or capture_metadata.get("split") != split
            or capture_metadata.get("mujoco_version") != settings["mujoco_version"]
            or capture_metadata.get("source_matrix_sha256") != settings["capture_matrix_sha256"]
            or set(capture_metadata.get("case_ids", ())) != {manifest["case_id"] for _, manifest, _ in manifests}):
        raise ValueError("holdout must use the simulator and matrix recorded in the frozen policy")
    output.mkdir(parents=True, exist_ok=False)
    episodes = [_run_episode(folder, manifest, digest, output, mode, backend)
                for folder, manifest, digest in manifests for mode in modes]
    result = dict(schema_version="spec40-replay-1", complete=True, split=split, input_source=SOURCE,
                  candidate_feasibility="simulation_proxy", observation_cost_units=1,
                  platform=platform.platform(), python=platform.python_version(), numpy=version("numpy"),
                  scipy=version("scipy"), max_views=MAX_VIEWS, grade_configuration=GRADE,
                  frozen_policy_sha256=file_digest(frozen_policy) if frozen_policy else None,
                  policy=settings, capture_metadata=capture_metadata, episodes=episodes)
    write_json(output / "replay.json", result)
    return result


def _support(query, observations, distance_m):
    if not len(observations):
        return np.zeros(len(query), dtype=bool)
    return cKDTree(observations).query(query)[0] <= distance_m


def _grade_episode(episode, output, oracle, oracle_sha256, settings):
    lower, upper = episode["roi_m"]
    cropped = oracle[np.all((oracle >= lower) & (oracle < upper), axis=1)]
    if not len(cropped):
        raise ValueError(f"empty independent reference in target ROI for {episode['case']}")
    keys = np.floor(cropped / settings["voxel_m"]).astype(np.int64)
    _, membership = np.unique(keys, axis=0, return_inverse=True)
    cell_count = membership.max() + 1
    covered = np.zeros(cell_count, dtype=bool)
    steps, prior_scores = [], {}
    for step in episode["steps"]:
        path = output / step["evidence"]
        if step["evidence_sha256"] != file_digest(path):
            raise ValueError(f"changed replay evidence {path}")
        with np.load(path, allow_pickle=False) as data:
            measured, geometry = data["measured_m"], data["geometry_m"]
        support = _support(cropped, measured, settings["distance_m"])
        matched = np.zeros_like(covered)
        matched[membership[support]] = True
        actual = int((matched & ~covered).sum())
        covered |= matched
        record = step["request_before_read"]
        prediction = prior_scores.get(step["candidate_id"], {})
        prior_scores = {score["candidate_id"]: score for score in step["decision"]["scores"]}
        steps.append(dict(candidate_id=step["candidate_id"], predicted_gain=record.get("expected_gain"),
                          predicted_critical_gain=prediction.get("critical_gain"),
                          actual_gain_cells=actual, actual_gain_fraction=actual / cell_count,
                          cumulative_measured_coverage=float(covered.mean()), occupancy_version=step["occupancy_version"],
                          geometry_version=step["geometry_version"]))
    final_supported = _support(cropped, geometry, settings["distance_m"])
    final_covered = np.zeros_like(covered)
    final_covered[membership[final_supported]] = True
    coverage = float(final_covered.mean())
    precision = float(_support(geometry, cropped, settings["distance_m"]).mean()) if len(geometry) else 0.
    sufficient = coverage >= settings["min_coverage"] and precision >= settings["min_precision"]
    ready = episode["action"] == "ready_for_planning"
    return dict(case=episode["case"], split=episode["split"], mode=episode["mode"], steps=steps,
                oracle_sha256=oracle_sha256, oracle_cells=int(cell_count), final_coverage=coverage,
                final_precision=precision, sufficient=sufficient, false_ready=ready and not sufficient,
                declared_ready=ready, captures=episode["captures"], travel_m=episode["travel_m"],
                action=episode["action"], reasons=episode["reasons"], timing=episode["timing"])


def _summary(episodes):
    summaries = {}
    for mode in dict.fromkeys(row["mode"] for row in episodes):
        rows = [row for row in episodes if row["mode"] == mode]
        ready = sum(row["declared_ready"] for row in rows)
        false_ready = sum(row["false_ready"] for row in rows)
        summaries[mode] = dict(
            cases=len(rows), ready=ready, false_ready=false_ready, true_ready=ready - false_ready,
            false_ready_rate=false_ready / ready if ready else None,
            false_ready_episode_rate=false_ready / len(rows),
            sufficient_count=sum(row["sufficient"] for row in rows),
            sufficient_rate=sum(row["sufficient"] for row in rows) / len(rows),
            true_ready_rate=(ready - false_ready) / len(rows), mean_final_coverage=float(np.mean(
                [row["final_coverage"] for row in rows])),
            mean_captures=float(np.mean([row["captures"] for row in rows])),
            mean_cpu_ms=float(np.mean([row["timing"]["cpu_ms"] for row in rows])),
            terminal_actions=dict(Counter(row["action"] for row in rows)),
            terminal_reasons=dict(Counter(reason for row in rows for reason in row["reasons"])))
    return summaries


def evaluate(capture, replay_output, output):
    """Read reference geometry strictly after replay.json commits the episode log."""
    run_path = replay_output / "replay.json"
    run = read_json(run_path)
    if run["schema_version"] != "spec40-replay-1" or run["complete"] is not True:
        raise ValueError("evaluation requires a finalized replay")
    episodes, cached = [], {}
    for episode in run["episodes"]:
        name = episode["case"]
        if name not in cached:
            folder = capture / name
            if file_digest(folder / "manifest.json") != episode["manifest_sha256"]:
                raise ValueError(f"changed capture manifest {name}")
            path = folder / "oracle/surface.npz"
            with np.load(path, allow_pickle=False) as data:
                points = data["points_m"]
            if points.ndim != 2 or points.shape[1:] != (3,) or not np.isfinite(points).all():
                raise ValueError(f"invalid reference surface {name}")
            cached[name] = (points, file_digest(path))
        points, oracle_sha256 = cached[name]
        episodes.append(_grade_episode(episode, replay_output, points, oracle_sha256, run["grade_configuration"]))
    result = dict(schema_version="spec40-evaluation-1", replay_sha256=file_digest(run_path),
                  split=run["split"], grade_configuration=run["grade_configuration"],
                  episodes=episodes, summary=_summary(episodes))
    write_json(output, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    freeze_parser = commands.add_parser("freeze")
    freeze_parser.add_argument("output", type=Path)
    freeze_parser.add_argument("--backend", choices=("numpy", "octomap"), default="numpy")
    freeze_parser.add_argument("--matrix", type=Path, default=CAPTURE_MATRIX)
    replay_parser = commands.add_parser("replay")
    replay_parser.add_argument("capture", type=Path)
    replay_parser.add_argument("output", type=Path)
    replay_parser.add_argument("--split", choices=("development", "holdout"), required=True)
    replay_parser.add_argument("--backend", choices=("numpy", "octomap"), default="numpy")
    replay_parser.add_argument("--frozen-policy", type=Path)
    replay_parser.add_argument("--matrix", type=Path, default=CAPTURE_MATRIX)
    replay_parser.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    eval_parser = commands.add_parser("evaluate")
    eval_parser.add_argument("capture", type=Path)
    eval_parser.add_argument("replay", type=Path)
    eval_parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.command == "freeze":
        freeze(args.output, args.backend, args.matrix)
    elif args.command == "replay":
        replay(args.capture, args.output, args.split, args.modes, args.frozen_policy, args.backend, args.matrix)
    else:
        evaluate(args.capture, args.replay, args.output)


if __name__ == "__main__":
    main()
