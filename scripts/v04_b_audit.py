"""Reintegrate and verify every recorded B0 or B1 dynamics attempt."""
import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from dexdemo.planning.dexterous_grasp import Contact, GraspCandidate
from dexdemo.simulation.grasp_scene import GraspScene, GraspModel
from dexdemo.simulation.grasp_validation import validate_grasp
from dexdemo.simulation.o6_grasp import O6Grasp
from dexdemo.simulation.scene import Box
from scripts.v04_b0_benchmark import MANIFEST


def verify(root, entry, verdict, trace):
    artifact = root/entry["trace"]
    if sha256(artifact.read_bytes()).hexdigest() != entry["sha256"]:
        raise ValueError(f"{artifact}: hash mismatch")
    result = json.loads(json.dumps(asdict(verdict)))
    if result != {key: entry[key] for key in result}:
        raise ValueError(f"{artifact}: verdict mismatch")
    with np.load(artifact, allow_pickle=False) as recorded:
        if set(recorded.files) != set(trace) or any(
                not np.array_equal(recorded[key], trace[key]) for key in trace):
            raise ValueError(f"{artifact}: trace mismatch")


def audit_b0(root, report, hand):
    manifest_bytes = Path(report.get("manifest_path", MANIFEST)).read_bytes()
    if (sha256(manifest_bytes).hexdigest() != report["manifest_sha256"]
            or json.loads(manifest_bytes) != report["manifest"]):
        raise ValueError("frozen manifest mismatch")
    manifest = report["manifest"]
    expected = [(mode, case) for mode in manifest["modes"] for case in manifest["cases"]]
    if [(row["mode"], row["case"]) for row in report["rows"]] != expected:
        raise ValueError("matrix row coverage mismatch")
    count = 0
    measured_friction = {}
    for row in report["rows"]:
        case = row["case"]
        scene = GraspScene(row["scene_xml"], ("surface",), case.get("friction", .8))
        candidates = {entry["index"]: entry for entry in row["candidates"]}
        attempts = row["attempts"]
        if (sorted(candidates) != list(range(manifest["candidate_budget"]))
                or len(row["candidates"]) != len(candidates)
                or sum(not c["failures"] for c in candidates.values()) != row["static_passes"]
                or len(attempts) > manifest["rollout_budget"]
                or bool(attempts and attempts[0]["success"]) != row["first_success"]
                or any(t["success"] for t in attempts) != row["final_success"]):
            raise ValueError(f"{case['id']}: candidate or outcome accounting mismatch")
        for entry in attempts:
            seed = candidates[entry["candidate"]]
            if seed["failures"]:
                raise ValueError(f"{case['id']}: rejected candidate was executed")
            candidate = GraspCandidate(**{**seed, "contacts": tuple(Contact(**c) for c in seed["contacts"])})
            verdict, trace = validate_grasp(scene, hand, candidate, preload=entry["preload_rad"])
            verify(root, entry, verdict, trace)
            count += 1
            if case.get("explicit_pair_friction") and case["id"] not in measured_friction:
                rig = GraspModel(scene, hand, candidate.position, candidate.xyzw,
                                 approach_axis=candidate.approach_axis)
                samples = [int(c[0]) for c in trace["contacts"] if c[9] > 1e-4 and (
                    (int(c[1]) in rig.hand_geoms and int(c[2]) in rig.object_geoms)
                    or (int(c[2]) in rig.hand_geoms and int(c[1]) in rig.object_geoms))]
                if samples:
                    rig.data.qpos[:] = trace["qpos"][samples[0]]
                    mj.mj_forward(rig.model, rig.data)
                    values = [float(c.friction[0]) for c in rig.data.contact
                              if set(c.geom) & set(rig.hand_geoms) and set(c.geom) & set(rig.object_geoms)]
                    if not values or not np.allclose(values, scene.friction, atol=1e-10):
                        raise ValueError(f"{case['id']}: effective friction mismatch {values}")
                    measured_friction[case["id"]] = values[0]
    if len(measured_friction) != sum(c.get("explicit_pair_friction", False) for c in report["manifest"]["cases"]):
        raise ValueError("physical friction probes were missing")
    print(f"B0: {count} trajectories identical, measured hand-object friction {measured_friction}")


def audit_b1(root, report, hand):
    from dexdemo.planning.arm_grasp import TimedPath
    from dexdemo.simulation.arm_grasp import ArmGraspScene
    from scripts.v04_b1_benchmark import ARCHIVE, CASES, load_candidates

    if sha256(ARCHIVE.read_bytes()).hexdigest() != report["candidate_archive_sha256"]:
        raise ValueError("A candidate archive mismatch")
    for path, digest in report["asset_sha256"].items():
        if sha256(Path(path).read_bytes()).hexdigest() != digest:
            raise ValueError(f"{path}: model asset mismatch")
    if [case["name"] for case in report["cases"]] != [name for name, *_ in CASES]:
        raise ValueError("B1 scenario coverage mismatch")
    count = 0
    for case in report["cases"]:
        obstacles = tuple(Box(**box) for box in case["obstacles"])
        allowed = ("grip",) if case["object"] == "tweezers" else ("surface",)
        scene = GraspScene(case["scene_xml"], allowed, .8, obstacles)
        rig = ArmGraspScene(scene, hand, base=report["base_m"])
        candidates = {candidate.index: candidate for candidate in load_candidates(case["object"])}
        passes = 0
        for attempt in case["attempts"]:
            if "plan" not in attempt:
                continue
            plan = {key: (TimedPath(np.asarray(value["positions"]), np.asarray(value["times"]))
                          if key in ("transit", "approach", "lift") else np.asarray(value))
                    for key, value in attempt["plan"].items()}
            np.testing.assert_array_equal(plan["transit"].positions[0], case["start_rad"])
            np.testing.assert_array_equal(plan["initial_hand"], case["initial_hand_rad"])
            candidate = candidates[attempt["candidate"]]
            np.testing.assert_array_equal(plan["palm_target"][:3, 3], candidate.position)
            rotation = np.empty(9)
            mj.mju_quat2Mat(rotation, np.roll(candidate.xyzw, 1))
            np.testing.assert_allclose(plan["palm_target"][:3, :3], rotation.reshape(3, 3), atol=1e-12)
            if attempt["physical"]["success"] != ("open_control" in attempt):
                raise ValueError("every successful closing trial must have one open-hand control")
            passes += int(attempt["physical"]["success"])
            for kind in ("physical", "open_control"):
                if kind not in attempt:
                    continue
                entry = attempt[kind]
                closing = kind == "physical"
                if entry["closing"] != closing or (not closing and entry["success"]):
                    raise ValueError("invalid B1 closing/open-control outcome")
                verdict, arrays = rig.run(plan, close=closing, grasp_settle_s=case["phase_grasp_settle_s"])
                command_speed = np.max(abs(np.diff(arrays["ctrl"][:, :7], axis=0)), axis=0)/.001
                np.testing.assert_allclose(command_speed, entry["peak_arm_command_speed_rad_s"], atol=1e-10)
                verify(root, entry, verdict, arrays)
                count += 1
        if bool(passes) != case["success"] or passes > 1:
            raise ValueError(f"{case['name']}: outcome accounting mismatch")
        print(f"B1: {case['name']} rerun matches archived trajectories")
    print(f"B1: {count} trajectories identical")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    report = json.loads((args.directory/"report.json").read_text())
    if report["mujoco"] != mj.__version__ or report["numpy"] != np.__version__:
        raise ValueError("runtime versions differ")
    auditor = audit_b1 if "backend" in report else audit_b0
    auditor(args.directory, report, O6Grasp())
