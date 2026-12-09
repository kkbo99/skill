"""Replay frozen MuJoCo RGB-D captures and score occupancy against a separate geometric oracle."""
import argparse
from collections import Counter
from dataclasses import asdict, fields, is_dataclass, replace
from hashlib import sha256
import json
from pathlib import Path
import platform
import resource
from time import perf_counter_ns, process_time_ns

import numpy as np


MODES = ("static", "standard", "dynamic")
CAMERAS = ("fixed", "wrist")
SOURCE = "oracle_fixture"
CONFIG = dict(resolution_m=.02, lower_m=(-.4, -.4, 0.), upper_m=(.4, .4, .32),
              depth_edge_m=.05, depth_margin_m=.012, max_range_m=2.,
              max_cells=80_000, max_age_ns=500_000_000, max_skew_ns=20_000_000)
STATES = ("unknown", "free", "occupied", "expired", "conflict", "pending")
STATE_INDEX = {state: index for index, state in enumerate(STATES)}


def read_json(path):
    return json.loads(path.read_text())


def to_wire(value):
    if is_dataclass(value):
        return asdict(value)
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"cannot serialize {type(value).__name__}")


def write_json(path, data):
    path.write_text(json.dumps(data, default=to_wire, indent=2, allow_nan=False) + "\n")


def file_digest(path):
    return sha256(path.read_bytes()).hexdigest()


def fixture_view(observation_path, fixture_path):
    from dexdemo.perception.occupancy import ScanView
    from dexdemo.perception.rgbd import array_digest, load_observation
    from dexdemo.perception.scene_geometry import InstanceMask

    frame = load_observation(observation_path)
    digest = file_digest(observation_path)
    with np.load(fixture_path, allow_pickle=False) as fixture:
        if (fixture["schema_version"].item() != "spec38-fixture-1" or fixture["source"].item() != SOURCE
                or fixture["observation_sha256"].item() != digest or fixture["camera"].item() != frame.camera
                or fixture["stamp_ns"].item() != frame.depth_time_ns
                or fixture["scene_version"].item() != frame.scene_version):
            raise ValueError(f"unbound fixture for {observation_path}")
        robot, held = fixture["robot_mask"], fixture["held_mask"]
        if (fixture["robot_mask_sha256"].item() != array_digest(robot)
                or fixture["held_mask_sha256"].item() != array_digest(held)):
            raise ValueError(f"changed exclusion masks for {observation_path}")
        excluded = robot | held
        labels = fixture["instance_label"]
        kinds = fixture["instance_kind"]
        masks = fixture["instance_mask"]
    if masks.shape != (len(labels), *frame.valid.shape) or excluded.shape != frame.valid.shape:
        raise ValueError(f"incorrect fixture mask dimensions for {observation_path}")
    # The ID used by SceneGeometry has no object identity or mask row embedded in it.
    tokens = [sha256(f"{digest}:{row}".encode()).hexdigest()[:24] for row in range(len(labels))]
    detections = [InstanceMask(str(labels[row]), tokens[row], masks[row] & ~excluded)
                  for row in sorted(range(len(tokens)), key=tokens.__getitem__)
                  if np.count_nonzero(masks[row] & ~excluded) >= 8]
    classes = {str(label): str(kind) if kind != "unknown" else "rigid" for label, kind in zip(labels, kinds)}
    return ScanView(frame, excluded), detections, tokens, classes, digest, file_digest(fixture_path)


def scene_geometry(classes):
    from dexdemo.core.task_spec import Predicate, TaskSpec
    from dexdemo.perception.scene_geometry import SceneGeometry

    task = TaskSpec(id="spec38-offline-evaluation", action="grasp", timeout_s=1.,
                    goals=[Predicate(kind="held", subject="evaluation-only", unit="bool")])
    return SceneGeometry(task=task, kinds=classes, source=SOURCE)


def timing(start, cpu_start):
    return dict(wall_ms=(perf_counter_ns() - start) / 1e6,
                cpu_ms=(process_time_ns() - cpu_start) / 1e6)


def graph_record(graph, tokens, elapsed):
    return dict(source=graph.source, tokens=dict(zip(CAMERAS, tokens)), timing=elapsed,
                nodes=[dict(instance=node.state.instance, label=node.label, status=node.status,
                            revision=node.state.revision, geometry_version=node.state.geometry_version,
                            links=[(view.camera_id, view.local_id) for view in node.view_evidence])
                       for node in graph.nodes],
                stereo=graph.stereo, rejections=graph.rejections)


def event_hints(manifest, stamp_ns, graph):
    from dexdemo.perception.occupancy import EventHint

    records = []
    previous_stamp = -1 if graph is None else graph.stamp_ns
    for i, event in enumerate(manifest["events"], start=1):
        if not previous_stamp < event["stamp_ns"] <= stamp_ns:
            continue
        lower, upper = np.asarray(event["lower_m"]), np.asarray(event["upper_m"])
        prior = () if graph is None else graph.nodes
        candidates = [node.state.instance for node in prior if node.status == "visible"
                      and np.any(np.all((node.observed.xyz_m >= lower)
                                        & (node.observed.xyz_m <= upper), axis=1))]
        # Only a uniquely intersected prior track gets an instance-level hint.
        instance = candidates[0] if len(candidates) == 1 else f"unresolved-{i}"
        records.append(EventHint(event["event_id"], i, event["stamp_ns"], manifest["scene_version"],
                                 instance, tuple(event["lower_m"]), tuple(event["upper_m"]),
                                 event["phase"], event["result"]))
    return tuple(records)


def dump_snapshot(output, mode, snapshot, elapsed):
    excluded = {"entries", "changed"}
    metadata = {field.name: getattr(snapshot, field.name)
                for field in fields(snapshot) if field.name not in excluded}
    path = output / f"{mode}.npz"
    np.savez_compressed(path,
                        keys=np.asarray([cell.key for cell in snapshot.entries], dtype=np.int32).reshape(-1, 3),
                        states=np.asarray([STATE_INDEX[cell.state] for cell in snapshot.entries], dtype=np.uint8),
                        observed_ns=np.asarray([cell.observed_ns for cell in snapshot.entries], dtype=np.int64),
                        changed=np.asarray(snapshot.changed, dtype=np.int32).reshape(-1, 3))
    metadata.update(timing=elapsed, map_data_sha256=file_digest(path), map_file_bytes=path.stat().st_size,
                    entry_count=len(snapshot.entries), state_counts=Counter(cell.state for cell in snapshot.entries),
                    changed_count=len(snapshot.changed))
    write_json(output / f"{mode}.json", metadata)


def rejection_probes(mapping, views, old_views, old_version, calibration):
    from dexdemo.perception.occupancy import ScanView

    prior = mapping.current
    shifted_pose = replace(views[0].frame, pose_time_ns=views[0].frame.pose_time_ns + 50_000_000)
    attempts = (
        ("obsolete_expected_version", views, calibration, "stale-benchmark-input"),
        ("out_of_order_observation", old_views, calibration, prior.version),
        ("asynchronous_pose", (ScanView(shifted_pose, views[0].excluded), views[1]), calibration, prior.version),
        ("changed_calibration", views, f"{calibration}-changed", prior.version),
    )
    rows = []
    try:
        mapping.verify(old_version)
    except ValueError as exc:
        rows.append(dict(probe="obsolete_snapshot_read", outcome="rejected", detail=str(exc),
                         preserved=mapping.current is prior))
    else:
        rows.append(dict(probe="obsolete_snapshot_read", outcome="returned_obsolete_snapshot",
                         preserved=mapping.current is prior))
    for name, scans, calibration_id, expected in attempts:
        try:
            result = mapping.update(scans, calibration=calibration_id, expected_version=expected, source=SOURCE)
        except ValueError as exc:
            rows.append(dict(probe=name, outcome="rejected", detail=str(exc), preserved=mapping.current is prior,
                             revoked=mapping.current is None, historical_retained=mapping.historical is prior))
        else:
            rows.append(dict(probe=name, outcome="unchanged" if result is prior else "published",
                             returned_version=result.version, preserved=mapping.current is prior))
    return rows


def replay(capture, output, split):
    from dexdemo.perception import occupancy, octomap_backend, scene_geometry as geometry_module
    from dexdemo.perception.occupancy import OccupancyConfig, OccupancyMap
    from dexdemo.perception.octomap_backend import OctomapBackend
    from dexdemo.perception.rgbd import RGBDPair

    runs = [(path.parent, read_json(path)) for path in sorted((capture / "observations").glob("*/run.json"))]
    runs = [(folder, manifest) for folder, manifest in runs if split == "all" or manifest["split"] == split]
    if not runs:
        raise ValueError("no capture cases for selected split")
    config = OccupancyConfig(**CONFIG)
    metadata = read_json(capture / "matrix.json")
    grid = metadata["grid"]
    if (not np.isclose(grid["voxel_m"], config.resolution_m)
            or tuple(grid["lower_m"]) != config.lower_m or tuple(grid["upper_m"]) != config.upper_m):
        raise ValueError("capture and benchmark grid mismatch")
    output.mkdir(parents=True, exist_ok=False, mode=0o700)
    all_frames = []
    for folder, manifest in runs:
        case = folder.name
        if (manifest["schema_version"] != "spec38-capture-1" or manifest["case"] != case
                or tuple(manifest["cameras"]) != CAMERAS):
            raise ValueError(f"capture manifest mismatch for {case}")
        frames = sorted(folder.glob("*-fixed.npz"))
        if len(frames) != len(manifest["stamps_ns"]):
            raise ValueError(f"capture frame count mismatch for {case}")
        maps = {mode: OccupancyMap(config, backend=OctomapBackend(config.resolution_m), mode=mode)
                for mode in MODES}
        graph = geometry = first_views = first_dynamic_version = None
        for path, stamp_ns in zip(frames, manifest["stamps_ns"]):
            prefix = path.stem.removesuffix("-fixed")
            records = [fixture_view(folder / f"{prefix}-{camera}.npz",
                                    capture / "fixtures" / case / f"{prefix}-{camera}.npz")
                       for camera in CAMERAS]
            views, detections, tokens, classes, observations, fixtures = zip(*records)
            pair = RGBDPair(*(view.frame for view in views), max_skew_ns=config.max_skew_ns)
            if max(view.frame.depth_time_ns for view in views) != stamp_ns:
                raise ValueError(f"capture stamp mismatch for {case}/{prefix}")
            if first_views is None:
                first_views = views
                # Declare the fixture classes from the first observations, independent of the oracle archives.
                geometry = scene_geometry(classes[0] | classes[1])
            events = event_hints(manifest, stamp_ns, graph)
            start, cpu_start = perf_counter_ns(), process_time_ns()
            graph = geometry.update(pair, *detections, source=SOURCE)
            elapsed = timing(start, cpu_start)
            frame_output = output / case / prefix
            frame_output.mkdir(parents=True)
            write_json(frame_output / "graph.json", graph_record(graph, tokens, elapsed))
            write_json(frame_output / "input.json", dict(case=case, prefix=prefix, split=manifest["split"],
                       scene_version=manifest["scene_version"], stamp_ns=stamp_ns,
                       calibration=manifest["calibration_version"], observations=observations,
                       fixtures=fixtures, events=events))
            for mode, mapping in maps.items():
                prior = mapping.current
                start, cpu_start = perf_counter_ns(), process_time_ns()
                snapshot = mapping.update(views, calibration=manifest["calibration_version"],
                                          expected_version=None if prior is None else prior.version,
                                          events=events if mode == "dynamic" else (),
                                          scene_graph=graph, source=SOURCE)
                dump_snapshot(frame_output, mode, snapshot, timing(start, cpu_start))
            if first_dynamic_version is None:
                first_dynamic_version = maps["dynamic"].current.version
            all_frames.append(dict(case=case, prefix=prefix, split=manifest["split"]))
        if first_views is not views:
            write_json(output / case / "rejections.json",
                       rejection_probes(maps["dynamic"], views, first_views, first_dynamic_version,
                                        manifest["calibration_version"]))
    peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    files = [Path(__file__), *(Path(module.__file__) for module in (occupancy, octomap_backend, geometry_module))]
    write_json(output / "run.json", dict(schema="spec38-replay-1", source=SOURCE, config=asdict(config),
                                       source_sha256={path.name: file_digest(path) for path in files},
                                       frames=all_frames, modes=MODES,
                                       capture_matrix_sha256=metadata["source_matrix_sha256"],
                                       mujoco_version=metadata["mujoco_version"], python=platform.python_version(),
                                       numpy=np.__version__, host=platform.platform(), machine=platform.machine(),
                                       peak_rss_bytes=int(peak_rss if platform.system() == "Darwin" else peak_rss * 1024)))


def proportion(mask, domain):
    count, total = int(np.count_nonzero(mask & domain)), int(np.count_nonzero(domain))
    return dict(count=count, total=total, rate=count / total if total else None)


def grade_grid(states, occupied, surface, transient, vacated):
    physical = ~transient
    actual_free = physical & ~occupied
    declared_free = states == "free"
    declared_occupied = states == "occupied"
    return dict(wrong_free=proportion(declared_free, physical & occupied),
                wrong_occupied=proportion(declared_occupied, actual_free & ~surface),
                wrong_occupied_strict=proportion(declared_occupied, actual_free),
                historical_ghost=proportion(declared_occupied, actual_free & vacated),
                free_coverage=proportion(declared_free, actual_free),
                unknown=proportion(states == "unknown", physical),
                unresolved=proportion(~(declared_free | declared_occupied), physical))


def bounds_mask(points, bounds):
    low, high = np.asarray(bounds)
    return np.all((points >= low) & (points <= high), axis=1)


def check_identity(graph, truth, previous):
    token_maps = {camera: dict(zip(graph["tokens"][camera], truth["instance_id"].tolist()))
                  for camera in CAMERAS}
    wrongly_linked = []
    switch = []
    reidentified = []
    current = {}
    confirmed = set()
    for link in graph["stereo"]:
        left = token_maps["fixed"][link["fixed"]]
        right = token_maps["wrist"][link["wrist"]]
        if left == right:
            confirmed.add(left)
        else:
            wrongly_linked.append([left, right])
    for node in graph["nodes"]:
        if node["status"] != "visible":
            continue
        identities = {token_maps[camera][token] for camera, token in node["links"]}
        if len(identities) != 1:
            continue
        identity = identities.pop()
        track = node["instance"]
        last_truth = previous["track"].get(track)
        last_track = previous["truth"].get(identity)
        if last_truth is not None and last_truth != identity:
            switch.append([track, last_truth, identity])
        if last_track is not None and last_track != track:
            reidentified.append([identity, last_track, track])
        previous["track"][track] = identity
        current.setdefault(identity, []).append(track)
    for identity, tracks in current.items():
        if len(tracks) == 1:
            previous["truth"][identity] = tracks[0]
    eligible = truth["instance_id"][np.all(truth["visible_pixels"] >= 8, axis=1)].tolist()
    eligible = set(eligible) - {truth["held_id"].item()}
    return dict(stereo_confirmed=sorted(confirmed), wrong_stereo=wrongly_linked, track_switches=switch,
                reidentifications=reidentified, simultaneous_duplicate_tracks={
                    identity: tracks for identity, tracks in current.items() if len(tracks) > 1},
                eligible_but_unconfirmed=sorted(eligible - confirmed),
                association_rejections=Counter(rejection["reason"] for rejection in graph["rejections"]))


def ray_classification(points, frame, margin_m):
    """Offline projection of independent ground truth, never used to update the map."""
    optical = (points - frame.T_base_optical[:3, 3]) @ frame.T_base_optical[:3, :3]
    z = optical[:, 2]
    result = np.full(len(points), "outside", dtype="U12")
    positive = np.flatnonzero(z > 0)
    projected = optical[positive] @ frame.K.T
    pixels = np.rint(projected[:, :2] / projected[:, 2, None]).astype(int)
    use = np.all((pixels >= 0) & (pixels < frame.depth_m.shape[::-1]), axis=1)
    x, y = pixels[use].T
    candidates = positive[use]
    valid = frame.valid[y, x]
    result[candidates[~valid]] = "invalid"
    evaluated = candidates[valid]
    dz = frame.depth_m[y[valid], x[valid]] - z[evaluated]
    result[evaluated] = np.select([dz > margin_m, dz < -margin_m], ["in_front", "behind"], "at_surface")
    return result


def classify_old_site(path, inputs, truth, initial):
    from dexdemo.perception.rgbd import load_observation

    points = truth["points_m"]
    classifications = {}
    for camera, expected in zip(CAMERAS, inputs["observations"]):
        sample = path / f"{inputs['prefix']}-{camera}.npz"
        if file_digest(sample) != expected:
            raise ValueError(f"changed evaluation observation at {sample}")
        classifications[camera] = ray_classification(points, load_observation(sample), CONFIG["depth_margin_m"])
    target, = np.flatnonzero(initial["instance_id"] == truth["target_id"].item())
    old_site = initial["instance_occupied"][target]
    vacant = old_site & ~truth["occupied"] & ~truth["robot_occupied"] & ~truth["held_occupied"]
    first, second = (classifications[camera] for camera in CAMERAS)
    return dict(old_site=old_site, vacant_old_site=vacant,
                vacant_old_site_seen_in_front=vacant & ((first == "in_front") | (second == "in_front")),
                vacant_old_site_both_behind=vacant & (first == "behind") & (second == "behind"),
                vacant_old_site_both_invalid=vacant & (first == "invalid") & (second == "invalid"),
                old_site_still_solid=old_site & truth["occupied"])


def grade_frame(path, mode, truth, previous, previous_initial, ray_domains=None):
    metadata = read_json(path / f"{mode}.json")
    data_path = path / f"{mode}.npz"
    if metadata["map_data_sha256"] != file_digest(data_path):
        raise ValueError(f"map hash mismatch for {data_path}")
    resolution = CONFIG["resolution_m"]
    points = truth["points_m"]
    keys = np.floor(points / resolution).astype(np.int32)
    if not np.allclose(points, (keys + .5) * resolution):
        raise ValueError("oracle points are not on the frozen evaluation grid")
    target, = np.flatnonzero(truth["instance_id"] == truth["target_id"].item())
    occupied, surface = truth["occupied"], truth["surface"]
    transient = truth["robot_occupied"] | truth["held_occupied"]
    previous_targets = np.zeros(len(keys), dtype=bool)
    target_bounds = np.asarray(truth["instance_aabb_m"][target]).copy()
    for historic in (previous, previous_initial):
        if historic is None:
            continue
        if not np.array_equal(points, historic["points_m"]):
            raise ValueError("oracle grid changed during a trajectory")
        prior_target, = np.flatnonzero(historic["instance_id"] == truth["target_id"].item())
        previous_targets |= historic["instance_occupied"][prior_target]
        prior_bounds = historic["instance_aabb_m"][prior_target]
        target_bounds = np.stack((np.minimum(target_bounds[0], prior_bounds[0]),
                                  np.maximum(target_bounds[1], prior_bounds[1])))
    vacated = previous_targets & ~truth["instance_occupied"][target]
    with np.load(data_path, allow_pickle=False) as data:
        lookup = {tuple(key): state for key, state in zip(data["keys"], data["states"])}
        states = np.asarray(STATES)[[lookup.get(tuple(key), STATE_INDEX["unknown"]) for key in keys]]
        changed = (data["changed"] + .5) * resolution
    margin = np.array([[-resolution] * 3, [resolution] * 3])
    local = bounds_mask(points, target_bounds + margin)
    changed_local = bounds_mask(changed, target_bounds + margin)
    return dict(volume=grade_grid(states, occupied, surface, transient, vacated),
                local_volume=grade_grid(*(values[local] for values in
                                          (states, occupied, surface, transient, vacated))),
                changed_cells=int(len(changed)), changed_cells_in_target_region=int(changed_local.sum()),
                target_region_m=(target_bounds + margin).tolist(),
                evidence_by_state=Counter(states.tolist()), snapshot_version=metadata["version"],
                outcomes=metadata["outcomes"], timing=metadata["timing"],
                native_stats=dict(metadata["native_stats"]), map_file_bytes=metadata["map_file_bytes"],
                ray_domains={} if ray_domains is None else {
                    name: dict(voxels=int(mask.sum()), states=Counter(states[mask].tolist()))
                    for name, mask in ray_domains.items()})


def summarize(rows):
    result = {}
    for field in ("volume", "local_volume"):
        entries = [row[field] for row in rows]
        result[field] = {}
        for name in entries[0]:
            count, total = (sum(e[name][key] for e in entries) for key in ("count", "total"))
            result[field][name] = dict(count=count, total=total, rate=count / total if total else None)
    for name in ("cpu_ms", "wall_ms"):
        latency = [row["timing"][name] for row in rows]
        result[name] = dict(p50=float(np.percentile(latency, 50)), p95=float(np.percentile(latency, 95)))
    for name in ("changed_cells", "changed_cells_in_target_region", "map_file_bytes"):
        result[name] = dict(total=sum(row[name] for row in rows), max=max(row[name] for row in rows))
    result["peak_native_resources"] = {key: max(row["native_stats"][key] for row in rows)
                                       for key, value in rows[0]["native_stats"].items()
                                       if isinstance(value, int)}
    return result


def evaluate(oracle, replay_path, output, observations=None):
    manifest = read_json(replay_path / "run.json")
    if manifest["source"] != SOURCE:
        raise ValueError("expected labelled MuJoCo fixture replay")
    rows, previous, initial, identities, rejections = [], {}, {}, {}, {}
    for record in manifest["frames"]:
        case, prefix = record["case"], record["prefix"]
        path = replay_path / case / prefix
        inputs = read_json(path / "input.json")
        oracle_path = oracle / case / f"{prefix}.npz"
        with np.load(oracle_path, allow_pickle=False) as archive:
            truth = dict(archive.items())
        if (truth["schema_version"].item() != "spec38-oracle-1"
                or truth["source"].item() != "mujoco_primitive_solid_evaluation"
                or truth["stamp_ns"].item() != inputs["stamp_ns"]
                or truth["scene_version"].item() != inputs["scene_version"]
                or truth["calibration_version"].item() != inputs["calibration"]
                or truth["observation_sha256"].tolist() != inputs["observations"]):
            raise ValueError(f"replay/oracle evidence binding mismatch in {case}/{prefix}")
        graph = read_json(path / "graph.json")
        prior = previous.get(case)
        identity_state = identities.setdefault(case, dict(track={}, truth={}))
        ray_domains = None
        if observations is not None:
            ray_domains = classify_old_site(observations / case, inputs, truth, initial.get(case, truth))
        rows.append(dict(**record, stamp_ns=inputs["stamp_ns"], oracle_state=truth["event"].item(),
                         oracle_sha256=file_digest(oracle_path), visible_pixels=truth["visible_pixels"].tolist(),
                         dropped_depth_pixels=truth["depth_dropout_mask"].sum(axis=(1, 2)).tolist(),
                         identity=check_identity(graph, truth, identity_state),
                         modes={mode: grade_frame(path, mode, truth, prior, initial.get(case), ray_domains)
                                for mode in MODES}))
        initial.setdefault(case, truth)
        previous[case] = truth
        rejection_path = replay_path / case / "rejections.json"
        if case not in rejections and rejection_path.exists():
            rejections[case] = read_json(rejection_path)
    groups = {split: [row for row in rows if row["split"] == split] for split in {row["split"] for row in rows}}
    summary = {split: {mode: summarize([row["modes"][mode] for row in items]) for mode in MODES}
               for split, items in sorted(groups.items())}
    write_json(output, dict(schema="spec38-evaluation-1", replay=manifest, groups=summary, rows=rows,
                            rejection_probes=rejections))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    replay_parser = modes.add_parser("replay", help="read only observations, manifests and fixture masks")
    replay_parser.add_argument("capture", type=Path)
    replay_parser.add_argument("output", type=Path)
    replay_parser.add_argument("--split", default="all")
    evaluation_parser = modes.add_parser("evaluate", help="read the replay and independent oracle grid")
    evaluation_parser.add_argument("oracle", type=Path, help="capture's oracle directory")
    evaluation_parser.add_argument("replay", type=Path)
    evaluation_parser.add_argument("output", type=Path)
    evaluation_parser.add_argument("--observations", type=Path,
                                   help="verify before/behind/missing old-site depths from raw observations")
    args = parser.parse_args()
    if args.mode == "replay":
        replay(args.capture, args.output, args.split)
    else:
        evaluate(args.oracle, args.replay, args.output, args.observations)


if __name__ == "__main__":
    main()
