"""Rebind the C1 carton to its measured supported pose and test a supported release."""
import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from dexdemo.planning.wa37_assets import dish_fixture
from dexdemo.planning.wa37_contact import contact_screen
from dexdemo.planning.wa37_grasp import digest, file_hash, source_record, storage, store_records, validate_grasp, wrist_inputs
from dexdemo.simulation.grasp_scene import APPROACH, GraspModel
from dexdemo.simulation.wa37_supported_release import PROFILE


def run(parent):
    if parent["asset_id"] != "milk_carton_1" or not contact_screen(parent)["ok"]:
        raise ValueError("ExpectedScreenedCarton")
    scene, hand, candidate, _, _ = wrist_inputs(parent)
    rig = GraspModel(scene, hand, candidate.position, candidate.xyzw, approach_axis=candidate.approach_axis)
    rig.initialize_hand(candidate.opening, APPROACH)
    mj.mj_step(rig.model, rig.data, nstep=450)
    mj.mj_forward(rig.model, rig.data)
    rest = rig.data.qpos[-7:].copy()
    pose = dict(frame="world", position=rest[:3].tolist(), xyzw=np.roll(rest[3:], -1).tolist())
    scene = dish_fixture(parent["asset_ref"], pose)
    row = source_record(candidate, grasp_id="o6_task_settled/"+digest([parent["grasp_id"], pose, PROFILE])[:24],
                        scene=scene, hand=hand, asset=parent["asset_ref"], region=parent["region_ref"],
                        revision=parent["scene_revision"]+"/settled", profile=parent["physics_profile"],
                        object_pose=pose, backend="o6_task_settled", version=file_hash(
                            Path(__file__).resolve().parents[1]/"dexdemo/planning/wa37_contact.py"),
                        seed=0, evidence={"parent_record": digest(parent)}, preload=parent["preload_rad"])
    row.update(release_profile=PROFILE, hand_prior=parent["hand_prior"], parent_grasp_id=parent["grasp_id"])
    row["contact_precheck"] = contact_screen(row)
    # wrist_inputs reconstructs actuator controls, not geometric verdicts. Recompute
    # the two prior geometry gates on this supported pose and retain their lineage.
    parent_flags = set(parent["geometric_failures"])
    unresolved = parent_flags - {"CollisionDetected", "InsufficientContactForce"}
    row["geometric_failures"] = sorted(unresolved | set(row["contact_precheck"]["failures"]))
    if row["geometric_failures"] or not row["contact_precheck"]["ok"]:
        return dict(ok=False, reason_code="ContactPrecheckFailed", row=row)
    store_records([row])
    result = validate_grasp(grasp_id=row["grasp_id"], scene_ref=row["scene_revision"],
                            physical_profile=row["physics_profile"], seed=0)
    if "run_id" in result:
        lineage = dict(parent_id=parent["grasp_id"], parent_sha256=digest(parent),
                       parent_geometry_failures=sorted(parent_flags),
                       supported_pose_precheck=row["contact_precheck"],
                       supported_pose_geometry_failures=row["geometric_failures"])
        (storage()/result["run_id"]/"geometry-lineage.json").write_text(json.dumps(lineage, indent=2))
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("index", type=Path)
    p.add_argument("parent_id")
    args = p.parse_args()
    entry = json.loads(args.index.read_text())["entries"][args.parent_id]["record"]
    print(json.dumps(run(entry), indent=2))
