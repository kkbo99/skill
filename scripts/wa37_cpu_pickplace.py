"""Bounded CPU seven-axis planning from previously verified PHY-01 wrist priors."""

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import numpy as np

from dexdemo.planning.wa37_grasp import PHY_PROFILE, retrieve_grasps, wrist_inputs
from dexdemo.simulation.arm_grasp import ArmGraspScene, BASE_M, P4_IK_SEED
from scripts.v04_b1_benchmark import STARTS
from scripts.v04_grasp_benchmark import fixture
from dexdemo.simulation.o6_grasp import O6Grasp


def box_rig(base):
    scene = replace(
        fixture("box"), friction=0.8, support_friction=1.0, independent_friction=True
    )
    from xml.etree import ElementTree as ET
    from copy import deepcopy
    from dexdemo.simulation.wa37_arm_execution import TRANSFER

    xml = ET.fromstring(scene.fixture_xml)
    pedestal = deepcopy(xml.find(".//geom[@name='pedestal_0']"))
    pedestal.set("name", "receiving_pedestal")
    pedestal.set("pos", f"{TRANSFER} 0 .03")
    xml.find("worldbody").append(pedestal)
    placement_scene = replace(scene, fixture_xml=ET.tostring(xml, encoding="unicode"))
    rig = ArmGraspScene(placement_scene, O6Grasp(), base=base)
    m = rig.model
    if not np.all(abs(m.actuator_gear[rig.drives, 0]) == 1):
        raise ValueError("UnexpectedHandTransmission")
    m.actuator_forcelimited[rig.drives] = True
    m.actuator_forcerange[rig.drives] = [-4.0, 4.0]
    return rig


def pickup_plan(rig, candidate, closure, diagnostics):
    if closure is None:
        raise ValueError("UncertifiedClosure")
    a, mid, end = np.asarray(closure.positions)
    fractions = np.divide(
        mid - a, end - a, out=np.zeros_like(a), where=end != a
    )
    return rig.plan(
        candidate,
        P4_IK_SEED + STARTS["start_1"],
        preload=0.012,
        diagnostics=diagnostics,
        closure_fractions=fractions,
        closure_budget=[4096],
    )


def run(history, output, base=BASE_M):
    output.mkdir(parents=True, exist_ok=False)
    reports = []
    prior = json.loads((history / "report.json").read_text())
    lookup = retrieve_grasps(
        object_id="box",
        scene_revision="wa37_dual_pedestal/" + str(tuple(base)),
        action="pick_place",
        validation_scope="seven_axis_simulation",
        min_level="generated",
        physical_profile=PHY_PROFILE,
        allow_prior=True,
        top_k=24,
    )
    if not lookup["ok"]:
        raise ValueError(f"WristLibraryUnavailable: {lookup}")
    sources = [
        item
        for item in lookup["candidates"]
        if item.get("prior_only")
        and item.get("source_validation_level") == "sim_verified"
    ]
    rig = box_rig(base)
    for row in prior:
        if row["case"] != "nominal" or not row["success"]:
            continue
        trace = history / row["trace"]
        if hashlib.sha256(trace.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError("WristEvidenceDigestMismatch")
        matches = [
            item
            for item in sources
            if row["sha256"] in item["evidence_hashes"].values()
        ]
        if len(matches) != 1:
            raise ValueError("WristPriorBindingMismatch")
        entry = matches[0]
        _, _, candidate, closure, drive = wrist_inputs(entry)
        if drive.torque_cap_nm != 4.0 or drive.gain_scale != 1.0:
            raise ValueError("WristDriveProfileMismatch")
        candidate = replace(candidate, index=row["candidate"])
        record = dict(
            base_m=list(base),
            candidate=candidate.index,
            grasp_id=entry["grasp_id"],
            prior_sha256=row["sha256"],
            planning={},
        )
        reports.append(record)
        try:
            plan = pickup_plan(rig, candidate, closure, record["planning"])
            record["planned"] = True
            from dexdemo.simulation.wa37_arm_execution import execute_cases

            record["trials"] = execute_cases(rig, plan, output, candidate.index)
        except ValueError as exc:
            record["failure"] = str(exc)
        (output / "report.json").write_text(
            json.dumps(reports, indent=2, allow_nan=False)
        )
        print(candidate.index, record.get("failure", "planned"), flush=True)

    audit(output)


def audit(output):
    """Evaluate a complete control pair, including fresh passive-body dynamics replay."""
    from scripts.wa37_replay import replay

    report = json.loads((output / "report.json").read_text())
    results = []
    for entry in report:
        if "trials" not in entry:
            continue
        closed, opened = entry["trials"]
        if closed["closed"] is not True or opened["closed"] is not False:
            raise ValueError("InvalidControlPair")
        pair = [
            replay(output / "arm.mjb", output / run["trace"])
            for run in (closed, opened)
        ]
        results.append(
            dict(
                grasp_id=entry["grasp_id"],
                closed=pair[0],
                open=pair[1],
                passed=bool(
                    closed["success"]
                    and pair[0].get("stable_receiver_release")
                    and not opened["success"]
                    and opened["failure"] == "ContactTimeout"
                ),
            )
        )
    (output / "paired-audit.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n"
    )
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("history", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--base", type=float, nargs=3, default=BASE_M)
    args = parser.parse_args()
    run(args.history, args.output, args.base)
