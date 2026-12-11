"""Check the first grasp-library gate for a seven-axis Oracle PickPlace request."""
import argparse
import json
from pathlib import Path

from dexdemo.core.task_spec import Predicate, TaskSpec
from dexdemo.simulation.arm_grasp import P4_IK_SEED
from dexdemo.toolbox import Toolbox
from scripts.v04_arm_gpu_benchmark import model
from scripts.v04_b1_benchmark import STARTS, grasp_request


def run(output):
    rig = model()
    snapshot = grasp_request(rig, "box", P4_IK_SEED + STARTS["start_1"],
                             [.11, 1.19, .38, .40, .32, .28])
    task = TaskSpec(id="wa37-pickplace-box", action="rigid", timeout_s=120.,
                    goals=[Predicate(kind="inside", subject="box", reference="receiving_bin", unit="bool")])
    request = type(snapshot).model_validate({**snapshot.model_dump(), "task": task.model_dump()})
    lookup = dict(object_id=request.target.instance, region="surface", action="pick_place",
                  scene_revision=request.scene_version, robot_version=request.robot_version,
                  min_level="sim_verified", top_k=1)
    toolbox = Toolbox()
    try:
        result = toolbox.call("retrieve_grasps", lookup)
    finally:
        toolbox.close()
    report = dict(scope="grasp_library_admission_only", observation_source=request.target.source,
                  request=request.model_dump(mode="json"), request_binding=request.binding(),
                  library_request=lookup, result=result)
    output.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
    print(json.dumps({"admitted_by_library": result["ok"], "reason": result["reason_code"]}))
    return result["ok"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    raise SystemExit(0 if run(args.output) else 2)
