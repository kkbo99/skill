"""Run the online-eligible reconstruction using only measured inputs and a named test ROI."""
import argparse
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import platform
import resource
from time import perf_counter

import numpy as np

from dexdemo.core.task_spec import Predicate, TaskSpec
from dexdemo.perception.reconstruction import (
    ReconstructionConfig, ReconstructionSession, reconstruction_trials, select_geometry,
)
from dexdemo.perception.rgbd import load_observation


def read_views(folder, source):
    for path in sorted((folder / "rgbd").glob("*.npz")):
        observation = sha256(path.read_bytes()).hexdigest()
        with np.load(folder / "fixture" / path.name, allow_pickle=False) as data:
            if data["source"].item() != source or data["observation_sha256"].item() != observation:
                raise ValueError("region does not bind to observation and source")
            mask = data["mask"]
        yield load_observation(path), mask, observation


def profiles(matrix, case):
    config = ReconstructionConfig.resolve({
        "task": {"max_views": 4, "max_voxels": 35_000, "max_samples": 120_000},
        "objects": {"object:1": {
            "defaults": {"voxel_m": .005}, "regions": {"operation": {"roi_m": case["roi"]}},
        }},
    }, "object:1", "operation")
    variants = {f"{method}-{v*1000:g}mm": replace(config, backend=method, voxel_m=v)
                for method in ("first_hit", "centroid", "representative") for v in matrix["voxel_m"]}
    variants.update({f"tsdf-{v*1000:g}mm-t{t*1000:g}-w{w:g}": replace(
        config, backend="tsdf", voxel_m=v, truncation_m=t, weight_threshold=w)
        for v, t, w in matrix["tsdf"]})
    return variants


def save(path, xyz, surfaces=()):
    np.savez_compressed(path, xyz_m=xyz,
                        visible_xyz_m=np.concatenate([s.xyz_m for s in surfaces]) if surfaces else np.empty((0, 3)),
                        visible_normals=np.concatenate([s.normals for s in surfaces]) if surfaces else np.empty((0, 3)),
                        visible_uv=np.concatenate([s.uv for s in surfaces]) if surfaces else np.empty((0, 2), int),
                        view_point_counts=np.array([len(s.xyz_m) for s in surfaces], dtype=int),
                        normal_valid=np.concatenate([np.isfinite(s.normals).all(axis=1) for s in surfaces])
                        if surfaces else np.empty(0, bool))


def run(capture, output):
    matrix_path = capture / "matrix.json"
    matrix = json.loads(matrix_path.read_text())
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for case in matrix["cases"]:
        if not (capture / case["id"] / "input").is_dir():
            continue
        folder = output / case["id"]
        folder.mkdir()
        task = TaskSpec(id="inspect-geometry", action="grasp", timeout_s=1.,
                        goals=[Predicate(kind="held", subject="object:1", unit="bool")])
        configurations = profiles(matrix, case)
        sessions = {key: ReconstructionSession(task, "object:1", matrix["calibration"], config,
                                              source="oracle_fixture")
                    for key, config in configurations.items()}
        for index, (frame, mask, observation) in enumerate(
                read_views(capture / case["id"] / "input", "oracle_fixture"), 1):
            stage = folder / f"{index:02d}"
            stage.mkdir()
            results, rejections = {}, {}
            for method, session in sessions.items():
                start = perf_counter()
                event = session.ingest(frame, mask, observation, stationary=True)
                duration = (perf_counter() - start) * 1e3
                results[method] = duration
                rejections[method] = event.reason
                filename = f"{method}.npz"
                save(stage / filename, session.points)
                rows.append(dict(case=case["id"], split=case["split"], stage=index, backend=method,
                                 ms=duration, accepted=len(session.records), reason=event.reason,
                                 scene_version=frame.scene_version, observation=observation,
                                 points=len(session.points), configuration=vars(session.config),
                                 version=session.evidence_version(), records=list(session.records),
                                 blocks=len(session.volume.blocks) if session.volume is not None else None,
                                 working_bytes_lower_bound=(
                                     sum(s.xyz_m.nbytes + s.normals.nbytes + s.uv.nbytes for s in session.surfaces)
                                     + session.points.nbytes
                                     + (len(session.volume.blocks) * 8**3 * 20 if session.volume is not None else 0)),
                                 file=f"{case['id']}/{index:02d}/{filename}"))
            baseline = sessions["representative-5mm"]
            start = perf_counter()
            choices = ["representative-5mm"]
            latest = rejections["representative-5mm"]
            _, assessment = select_geometry([baseline], latest_rejection=latest, **matrix["strategy"])
            for method, resolution in reconstruction_trials(assessment):
                name = f"{method}-{resolution*1000:g}mm"
                choices.append(name + "-t15-w0.5" if method == "tsdf" else name)
            available = [sessions[key] for key in choices]
            chosen, decision = select_geometry(available, latest_rejection=latest, **matrix["strategy"])
            duration = (perf_counter() - start) * 1e3
            selected = next(key for key in choices if sessions[key] is chosen)
            ms = sum(results[key] for key in choices) + duration
            save(stage / "adaptive.npz", chosen.points, baseline.surfaces)
            rows.append(dict(case=case["id"], split=case["split"], stage=index, backend="adaptive",
                             ms=ms, selection_ms=duration, accepted=len(chosen.records),
                             selected=selected, attempted=choices, decision=decision,
                             reason=decision["action"], points=len(chosen.points),
                             scene_version=frame.scene_version, observation=observation,
                             configuration=vars(chosen.config), version=chosen.evidence_version(selection=decision),
                             records=list(chosen.records),
                             file=f"{case['id']}/{index:02d}/adaptive.npz"))
            (stage / "observed.json").write_text(json.dumps({"source": "oracle_fixture",
                "records": baseline.records, "task": task.model_dump(mode="json"), "instance": baseline.instance, "calibration": baseline.calibration,
                "base": frame.base, "clock": frame.clock, "scene_version": frame.scene_version}, indent=2) + "\n")
        checkpoint = {key: sessions[key].checkpoint() for key in ("representative-5mm", "tsdf-10mm-t30-w0.5")}
        (folder / "checkpoints.json").write_text(json.dumps(checkpoint, indent=2, allow_nan=False) + "\n")
    if not rows:
        raise ValueError("no input observations")
    (output / "run.json").write_text(json.dumps(dict(
        source="oracle_fixture", matrix_sha256=sha256(matrix_path.read_bytes()).hexdigest(),
        platform=platform.platform(),
        process_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss *
        (1 if platform.system() == "Darwin" else 1024), rows=rows), indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.capture, args.output)


if __name__ == "__main__":
    main()
