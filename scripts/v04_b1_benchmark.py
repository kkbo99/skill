"""Offline seven-drive grasp benchmark, seeded only by accepted A geometry candidates."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter, time

import mujoco as mj
import numpy as np

from dexdemo.core.task_spec import (
    AffordanceRegion, FramePose, GraspProgram, ObjectState, PlanRequest, PlanResult,
    Predicate, TaskSpec,
)
from dexdemo.planning.contracts import digest
from dexdemo.planning.dexterous_grasp import Contact, DexterousGraspPlanner, GraspCandidate
from dexdemo.simulation.arm_grasp import ARM_LIMITS, BASE_M, P4_IK_SEED, ArmGraspScene
from dexdemo.simulation.arm_o6 import ARM, URDF
from dexdemo.simulation.o6 import ROOT
from dexdemo.simulation.o6_grasp import O6Grasp
from dexdemo.simulation.scene import Box
from scripts.v04_grasp_benchmark import fixture

ARCHIVE = Path("docs/evidence/v04_a/report.json")
STARTS = {
    "start_1": [.18, .09, -.18, .20, -.15, .12, .14],
    "start_2": [.27, .06, -.11, .13, -.09, .16, .20],
}
CASES = (("box_1", "box", "start_1", False), ("box_2", "box", "start_2", False),
         ("box_blocked", "box", "start_1", True), ("tweezers", "tweezers", "start_1", False),
         ("box_swept_guard", "box", "start_1", "swept"))
PRELOADS = (.004, .012, .025)
CANDIDATE_BUDGET = 9
SETTLE = .22


def load_candidates(name, archive=ARCHIVE):
    rows = json.loads(archive.read_text())["cases"]
    case = next(c for c in rows if c["name"] == name)
    return [GraspCandidate(**{**c, "contacts": tuple(Contact(**item) for item in c["contacts"])})
            for c in case["candidates"] if not c["failures"]]


def serialize_plan(plan):
    return {key: (dict(positions=value.positions.tolist(), times=value.times.tolist())
                  if key in ("transit", "approach", "lift") else asdict(value)
                  if key == "finger_closure" else np.asarray(value).tolist())
            for key, value in plan.items()}


def grasp_request(rig, name, start, hand):
    model = rig.model
    fixture = rig.fixture
    pose = model.qpos0[rig.object_start:rig.object_start+7]
    fixture_version = digest({
        "xml": fixture.fixture_xml,
        "obstacles": [asdict(box) for box in fixture.obstacles],
        "regions": list(fixture.allowed_regions),
        "friction": fixture.friction,
        "assets": [[name, sha256(data).hexdigest()] for name, data in fixture.assets],
    })
    robot_version = digest({
        "arm_urdf": sha256(URDF.read_bytes()).hexdigest(),
        "o6_model": sha256((ROOT / "o6_right.xml").read_bytes()).hexdigest(),
        "mount": rig.mount.tolist(),
        "base": model.body("base_link").pos.tolist(),
        "velocity": rig.velocity.tolist(),
        "gains": model.actuator_gainprm.tolist(),
    })
    timestamp = time()
    task = TaskSpec(id=f"grasp-{name}", action="grasp", timeout_s=120.,
                    goals=[Predicate(kind="held", subject=name, unit="bool")])
    target = ObjectState(instance=name, kind="compliant" if name == "tweezers" else "rigid",
                         source="oracle", revision=0, geometry_version=fixture_version,
                         friction=fixture.friction, physics_source="assumed",
                         pose=FramePose(parent="world", child=name, xyz_m=pose[:3].tolist(),
                                        xyzw=np.roll(pose[3:], -1).tolist()))
    arm_names = [model.joint(int(model.actuator_trnid[i, 0])).name for i in range(7)]
    affordances = [AffordanceRegion(frame=name, region=region, action="grasp",
                                    contact_policy="allowed", evidence="fixture_policy")
                   for region in fixture.allowed_regions]
    return PlanRequest(task=task, target=target, affordances=affordances,
                       scene_version=fixture_version, robot_version=robot_version,
                       arm_names=arm_names, arm_rad=np.asarray(start).tolist(), hand_names=list(rig.hand.names),
                       hand_rad=np.asarray(hand).tolist(), captured_at_s=timestamp)


def solve_grasp(rig, candidate, request, *, preload, diagnostics=None):
    if request != grasp_request(rig, request.target.instance, request.arm_rad, request.hand_rad).model_copy(
            update={"captured_at_s": request.captured_at_s}):
        raise ValueError("planning snapshot changed")
    try:
        plan = rig.plan(candidate, request.arm_rad, current_hand=request.hand_rad, preload=preload,
                        diagnostics=diagnostics)
    except ValueError as error:
        return None, PlanResult.for_request(request, failure=str(error))
    payload = {key: value for key, value in serialize_plan(plan).items()
               if key != "approach_outward"} | {"palm_pose": FramePose(
        parent="world", child="palm", xyz_m=list(candidate.position), xyzw=list(candidate.xyzw)
    ).model_dump(mode="json")}
    return plan, PlanResult.for_request(request, candidate=GraspProgram.model_validate(payload))


def validate_grasp(rig, request, outcome, plan, *, approach_outward=None):
    current = grasp_request(rig, request.target.instance, request.arm_rad, request.hand_rad)
    outcome.require_current(current, time())
    serialized = serialize_plan(plan)
    outward = serialized.pop("approach_outward", None)
    if (outcome.candidate is None
            or (outward is None) != (approach_outward is None)
            or (outward is not None and not np.array_equal(outward, approach_outward))
            or outcome.candidate.model_dump(exclude={"palm_pose"}) != serialized):
        raise ValueError("candidate plan changed after planning")


def run(case, output, archive=ARCHIVE):
    from dataclasses import replace

    name, object_name, start_name, blocked = case
    hand = O6Grasp()
    scene = fixture(object_name)
    if blocked == "swept":
        scene = replace(scene, obstacles=(Box("swept_guard", (0., -.08, .181), (.019, .015, .014)),))
    elif blocked:
        scene = replace(scene, obstacles=(Box("approach_guard", (0., 0., .245), (.17, .17, .025)),))
    rig = ArmGraspScene(scene, hand)
    start = P4_IK_SEED + STARTS[start_name]
    hand_start = np.clip([.11, 1.19, .38, .40, .32, .28], *hand.bounds.T)
    directory = output/name
    directory.mkdir()
    candidates = load_candidates(object_name, archive)[:CANDIDATE_BUDGET]
    attempts = []

    def simulate(plan, row, close):
        validate_grasp(rig, request, outcome, plan, approach_outward=candidate.approach_axis)
        run_started = perf_counter()
        result, arrays = rig.run(plan, close=close, grasp_settle_s=SETTLE)
        path = directory / f"{row['candidate']:02}_{row['preload_rad']:.3f}_{'close' if close else 'open'}.npz"
        np.savez_compressed(path, **arrays)
        return dict(**asdict(result), dynamics_seconds=perf_counter()-run_started, closing=close, trace=str(path.relative_to(output)),
                    sha256=sha256(path.read_bytes()).hexdigest(),
                    peak_arm_speed_rad_s=np.max(abs(arrays["qvel"][:, :7]), axis=0).tolist(),
                    peak_arm_command_speed_rad_s=(np.max(abs(np.diff(arrays["ctrl"][:, :7], axis=0)), axis=0)
                                                  / .001).tolist())

    for candidate in candidates:
        for preload in PRELOADS:
            row = dict(candidate=candidate.index, preload_rad=preload)
            start_time = perf_counter()
            request = grasp_request(rig, object_name, start, hand_start)
            row["screen"] = {}
            plan, outcome = solve_grasp(rig, candidate, request, preload=preload,
                                        diagnostics=row["screen"])
            row["plan_result"] = outcome.model_dump(mode="json", exclude={"candidate"})
            if outcome.failure:
                row.update(planning_failure=outcome.failure, plan_seconds=perf_counter()-start_time)
                attempts.append(row)
                # An unreachable or initially blocked geometry is preload-independent.
                if outcome.failure in ("InitialCollision", "NoJointPlan:KinematicUnreachable"):
                    break
                continue
            row["plan_seconds"] = perf_counter()-start_time
            row["plan"] = serialize_plan(plan)
            row["plan_request"] = request.model_dump(mode="json")
            row["plan_palm_pose"] = outcome.candidate.palm_pose.model_dump(mode="json")
            row["physical"] = simulate(plan, row, True)
            attempts.append(row)
            if row["physical"]["success"]:
                row["open_control"] = simulate(plan, row, False)
                if row["open_control"]["success"]:
                    raise RuntimeError("open-hand control passed")
                break
        if "open_control" in attempts[-1]:
            break
    return dict(name=name, object=object_name, start_rad=start.tolist(),
                initial_hand_rad=hand_start.tolist(), obstacles=[asdict(box) for box in scene.obstacles],
                candidates=[c.index for c in candidates], attempts=attempts,
                success=any(r.get("physical", {}).get("success") for r in attempts),
                mount_flange_palm=rig.mount.tolist(), limits_rad=ARM_LIMITS.tolist(),
                phase_grasp_settle_s=SETTLE, scene_xml=scene.fixture_xml,
                command_velocity_rad_s=rig.velocity.tolist(), urdf_velocity_rad_s=rig.hardware_velocity.tolist())



def run_v2(output, phase_a, phase_b0):
    """Run three policies sequentially under the same per-scene limits."""
    from dataclasses import replace
    from scripts.v04_b0_benchmark import MANIFEST, fixture as b0_fixture
    import subprocess

    manifest = json.loads(MANIFEST.read_text())
    oblique = next(item for item in manifest["cases"] if item["id"] == "oblique")
    oblique_row = next(row for row in json.loads(phase_b0.read_text())["rows"]
                       if row["case"] == oblique and row["mode"] == "multi_direction")
    oblique_priors = [GraspCandidate(**{**c, "contacts": tuple(Contact(**item) for item in c["contacts"])})
                      for c in oblique_row["candidates"] if not c["failures"]]
    archives = {name: load_candidates(name, phase_a) for name in ("box", "tweezers")}
    cases = (*CASES, ("oblique_1", "oblique", "start_1", False), ("oblique_2", "oblique", "start_2", False))
    matrix = [
        dict(name=name, object=object_name, start=start_name, obstacle=obstacle,
             candidates={"oblique": 3, "tweezers": 7}.get(object_name, 9),
             dynamics=0 if obstacle else 3 if object_name == "tweezers" else 2,
             closure_queries=256 * {"oblique": 3, "tweezers": 7}.get(object_name, 9))
        for name, object_name, start_name, obstacle in cases
    ]
    seed = 0
    policies = ("fixed", "random", "guided")
    (output/"manifest.json").write_text(json.dumps(dict(
        version=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        working_diff_sha256=sha256(subprocess.check_output(["git", "diff", "--binary", "HEAD"])).hexdigest(),
        policies=policies, seed=seed, preloads=PRELOADS, ik_seeds_per_preload=12,
        ik_iterations=200, open_after_success=1, matrix=matrix, mujoco=mj.__version__,
        oblique_fixture=oblique, phase_a_sha256=sha256(phase_a.read_bytes()).hexdigest(),
        phase_b0_sha256=sha256(phase_b0.read_bytes()).hexdigest(),
        closure_count_unit="one midpoint FK and pair distance batch"), indent=2)+"\n")
    results = []
    for policy in policies:
        for limit in matrix:
            started = perf_counter()
            name, object_name = limit["name"], limit["object"]
            directory = output/policy/name
            directory.mkdir(parents=True)
            scene = b0_fixture(oblique) if object_name == "oblique" else fixture(object_name)
            if limit["obstacle"] == "swept":
                scene = replace(scene, obstacles=(Box("swept_guard", (0., -.08, .181), (.019, .015, .014)),))
            elif limit["obstacle"]:
                scene = replace(scene, obstacles=(Box("approach_guard", (0., 0., .245), (.17, .17, .025)),))
            planner = DexterousGraspPlanner()
            rig = ArmGraspScene(scene, planner.hand)
            start = P4_IK_SEED + STARTS[limit["start"]]
            hand_start = np.clip([.11, 1.19, .38, .40, .32, .28], *rig.hand.bounds.T)
            priors = (oblique_priors if object_name == "oblique" else archives[object_name])[:limit["candidates"]]
            if policy == "fixed":
                proposals = ((candidate, None, {}) for candidate in priors)
            else:
                proposals = planner.proposals(scene, limit["candidates"], seed, strategy=policy, priors=priors)
            remaining = [limit["closure_queries"]]
            dynamics = 0
            rows, feedback = [], None
            while True:
                proposed = perf_counter()
                try:
                    candidate, closure, metadata = proposals.send(feedback)
                except StopIteration:
                    break
                row = dict(candidate=asdict(candidate), proposal=metadata,
                           generation_seconds=perf_counter()-proposed, attempts=[])
                rows.append(row)
                feedback = {"stage": "contact" if "InsufficientContactForce" in candidate.failures else "geometry"}
                if candidate.failures or metadata.get("duplicate"):
                    row["feedback"] = feedback
                    continue
                for preload in PRELOADS:
                    diagnostics = {}
                    attempt = dict(preload_rad=preload, diagnostics=diagnostics)
                    rows[-1]["attempts"].append(attempt)
                    plan_started = perf_counter()
                    try:
                        plan = rig.plan(candidate, start, current_hand=hand_start, preload=preload,
                                        seed=seed, diagnostics=diagnostics, closure_fractions=closure,
                                        closure_budget=remaining)
                    except ValueError as exc:
                        failure = str(exc)
                        attempt.update(failure=failure, plan_seconds=perf_counter()-plan_started)
                        if "ClosureCollision" in failure:
                            stage = "closure"
                        elif "KinematicUnreachable" in failure:
                            stage = "ik"
                        else:
                            stage = "geometry"
                        feedback = {**diagnostics, "stage": stage}
                        if failure in ("InitialCollision", "NoJointPlan:KinematicUnreachable"):
                            break
                        continue
                    attempt.update(plan=serialize_plan(plan), plan_seconds=perf_counter()-plan_started)
                    feedback = {"stage": "path", **diagnostics}
                    if limit["obstacle"]:
                        attempt["negative_control_failed"] = True
                        break
                    if dynamics >= limit["dynamics"]:
                        break
                    dynamics += 1
                    for close in (True, False):
                        simulated = perf_counter()
                        verdict, trace = rig.run(plan, close=close, grasp_settle_s=SETTLE, telemetry=True)
                        path = directory / f"{candidate.index:02}-{preload:.3f}-{int(close)}.npz"
                        np.savez_compressed(path, **trace)
                        key = "physical" if close else "open_control"
                        error = trace["hand_error_rad"]
                        force = trace["hand_force_nm"]
                        margin = trace["hand_force_margin_nm"]
                        attempt[key] = dict(**asdict(verdict), trace=str(path.relative_to(output)),
                                            sha256=sha256(path.read_bytes()).hexdigest(),
                                            seconds=perf_counter()-simulated,
                                            tracking_error_rad=float(np.max(abs(error))),
                                            peak_drive_nm=float(np.max(abs(force))))
                        if margin.size:
                            attempt[key]["load_margin_nm"] = float(margin.min())
                        if close and not verdict.success:
                            break
                    measured = attempt["physical"]
                    feedback = {**diagnostics, "stage": "dynamics",
                                "tracking_error_rad": measured["tracking_error_rad"],
                                "slip_m": measured["max_slip_m"]}
                    if "load_margin_nm" in measured:
                        feedback["load_margin_nm"] = measured["load_margin_nm"]
                        if feedback["load_margin_nm"] <= 1e-6:
                            feedback["stage"] = "load"
                    if measured["success"] or dynamics >= limit["dynamics"]:
                        break
                row["feedback"] = feedback
                if any(a.get("physical", {}).get("success") for a in row["attempts"]):
                    break
            attempts = [a for row in rows for a in row["attempts"]]
            counts = dict(
                proposals=len(rows), unique=sum(not row["proposal"].get("duplicate") for row in rows),
                geometry=sum(not row["candidate"]["failures"] for row in rows),
                ik_queries=sum(a["diagnostics"].get("ik_calls", 0) for a in attempts),
                ik_seeds=sum(a["diagnostics"].get("ik_seeds", 0) for a in attempts),
                approach_ik=sum(a["diagnostics"].get("approach_ik_passes", 0) for a in attempts),
                closure_checks=sum(a["diagnostics"].get("closure_checks", 0) for a in attempts),
                closure_rejections=sum(a["diagnostics"].get("closure_rejections", 0) for a in attempts),
                closure_queries=limit["closure_queries"]-remaining[0],
                path_searches=sum(a["diagnostics"].get("path_searches", 0) for a in attempts),
                planned=sum("plan" in a for a in attempts), dynamics=dynamics,
                physical_passes=sum(a.get("physical", {}).get("success", False) for a in attempts),
                open_passes=sum(a.get("open_control", {}).get("success", False) for a in attempts),
                open_controls=sum("open_control" in a for a in attempts),
                obstacle_leaks=sum(a.get("negative_control_failed", False) for a in attempts))
            result = dict(policy=policy, case=name, counts=counts, seconds=perf_counter()-started, rows=rows)
            results.append(result)
            (directory/"result.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
            print(policy, name, counts, flush=True)
    (output/"report.json").write_text(json.dumps(results, indent=2, allow_nan=False)+"\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--motion-v2", action="store_true")
    parser.add_argument("--phase-a-report", type=Path, default=ARCHIVE)
    parser.add_argument("--phase-b0-report", type=Path, default=Path("docs/evidence/v04_b0/report.json"))
    args = parser.parse_args()
    if args.motion_v2 and args.workers != 1:
        parser.error("--motion-v2 requires --workers 1")
    if not args.phase_a_report.is_file():
        parser.error("generate the phase A report first or pass --phase-a-report")
    if args.motion_v2 and not args.phase_b0_report.is_file():
        parser.error("generate the phase B0 report first or pass --phase-b0-report")
    args.output.mkdir(parents=True)
    if args.motion_v2:
        run_v2(args.output, args.phase_a_report, args.phase_b0_report)
        return
    started = perf_counter()
    if args.workers == 1:
        results = [run(case, args.output, args.phase_a_report) for case in CASES]
    else:
        with ProcessPoolExecutor(args.workers) as workers:
            results = list(workers.map(run, CASES, [args.output]*len(CASES), [args.phase_a_report]*len(CASES)))
    assets = {str(path.relative_to(Path.cwd())): sha256(path.read_bytes()).hexdigest()
              for base in (ARM, ROOT) for path in sorted(base.rglob("*")) if path.is_file()}
    report = dict(backend="mujoco_cpu_damped_flange_ik_rrt", mujoco=mj.__version__,
                  numpy=np.__version__, asset_sha256=assets, base_m=BASE_M,
                  elapsed_seconds=perf_counter()-started,
                  candidate_archive_sha256=sha256(args.phase_a_report.read_bytes()).hexdigest(), cases=results)
    (args.output/"report.json").write_text(json.dumps(report, allow_nan=False, indent=2)+"\n")
    for row in results:
        print(row["name"], row["success"], f"{len(row['attempts'])} attempts",
              [(a["candidate"], a["preload_rad"]) for a in row["attempts"] if a.get("physical", {}).get("success")])


if __name__ == "__main__":
    main()
