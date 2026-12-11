"""Planning-only R6 placement diagnostics; C1 semantic labels are simulation assumptions."""

import argparse
import json
from pathlib import Path

import numpy as np
from dexdemo.planning.arm_grasp import ArmIK
from dexdemo.planning.wa37_grasp import index_data
from dexdemo.planning.wa37_landing import receiver_goals
from dexdemo.planning.wa37_c1_tasks import competition_tasks
from dexdemo.planning.wa37_pickplace import CompetitionRig
from dexdemo.simulation.o6_grasp import O6Grasp


def run(output, asset, receiver, key):
    record = index_data()["entries"][key]["record"]
    if record["asset_id"] != asset:
        raise ValueError("CandidateAssetMismatch")
    rig = CompetitionRig(record["asset_ref"], receiver, O6Grasp())
    ik = ArmIK(rig.model, rig.limits, rig.palm, qpos=rig.arm_q, dofs=rig.arm_dofs)
    report = dict(
        asset=asset,
        receiver=receiver,
        grasp_id=key,
        scope="terminal_ik_only",
        rule_status="user_confirmed",
        assigned_receiver=competition_tasks()["receiver_by_instance"][asset],
    )
    solutions = list(
        receiver_goals(rig, np.asarray(record["T_object_palm"]), ik, None, report)
    )
    report["found_terminal_ik"] = bool(solutions)
    output.write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("asset")
    parser.add_argument("receiver")
    parser.add_argument("grasp_id")
    args = parser.parse_args()
    run(args.output, args.asset, args.receiver, args.grasp_id)
