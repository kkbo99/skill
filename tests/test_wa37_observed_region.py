"""Run the B #47 measured-AFF publication in its own source/dependency environment."""
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest


def run_producer_fixture():
    sys.path.insert(0, str(Path.cwd()))
    sys.path.insert(0, str(Path.cwd() / "tests"))
    from test_object_affordance_frames import inputs, publish, request_for, estimate_region
    import dexdemo.planning
    dexdemo.planning.__path__.insert(0, str(Path(__file__).resolve().parents[1] / "dexdemo/planning"))
    from dexdemo.planning.wa37_observed_region import region_goal

    graph, session, atlas, version, region, provider = inputs()
    for binding in provider.affordances:
        publication = publish(binding, request_for(binding, session.task))
        provider.affordances[binding] = publication
    _, region, _ = publication.in_base()
    pose = estimate_region(graph, session, atlas, version, region, "plane", now_ns=100)
    args = dict(instance=session.instance, region_id="rim", scene_version=graph.scene_version,
                max_sigma_m=.003, required_observables=["visible_origin", "unoriented_normal"],
                hand_shape_ref=dict(joint_names=["rh_thumb_cmc_pitch", "rh_thumb_cmc_yaw",
                    "rh_index_mcp_pitch", "rh_middle_mcp_pitch", "rh_ring_mcp_pitch", "rh_pinky_mcp_pitch"],
                    positions=[.11, 1.19, .38, .40, .32, .28]),
                palm_xyzw=[-.55244828,.41209392,.48983243,.53389483], offset_world_m=[0.,0.,.08], now_ns=100)
    def goal(**change):
        return region_goal(pose, graph, session, atlas, region, **(args | change))
    proposal = goal()
    record = pose.consume(graph, session, atlas, region, now_ns=100)
    assert np.allclose(proposal["palm_pose_ref"]["position"], np.array(record["result"]["origin_m"]) + [0,0,.08])
    assert proposal["task_pose_ref"]["status"] == "partial"
    assert proposal["task_pose_ref"]["version"] == pose.version
    assert proposal["task_pose_ref"]["observable"] == record["result"]["observable"]
    for change, reason in [
        ({"instance":"other"}, "binding"), ({"region_id":"other"}, "binding"),
        ({"scene_version":"stale"}, "binding"), ({"max_sigma_m":.001}, "uncertainty"),
        ({"required_observables":["object_rotation"]}, "unobservable"),
        ({"now_ns":10**12}, "expired")]:
        with pytest.raises(ValueError, match=reason):
            goal(**change)
    print(json.dumps(proposal))
    provider.affordances.clear()
    with pytest.raises(ValueError):
        goal()


@pytest.fixture(scope="module")
def published_goal():
    here = Path(__file__).resolve().parents[1]
    upstream = Path(os.environ.get("DEXDEMO_POSE_SOURCE", here.parent / ".skill-obj50"))
    if not (upstream / "tests/test_object_affordance_frames.py").is_file():
        pytest.skip("upstream #47 integration fixture unavailable")
    python = os.getenv("DEXDEMO_POSE_PYTHON", sys.executable)
    available = subprocess.run([python, "-c", "import importlib.util as u,sys;sys.exit(u.find_spec('open3d') is None)"])
    if available.returncode:
        pytest.skip("upstream Open3D interpreter unavailable")
    result = subprocess.run([python, __file__],
                            cwd=upstream, text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
    proposal = json.loads(result.stdout)
    assert proposal["task_pose_ref"]["instance"] == "cup:1"
    return proposal


def test_live_affordance_pose_producer(published_goal):
    assert published_goal["palm_pose_ref"]["position"] == pytest.approx([.02, 0, .68])


def test_measured_goal_enters_dish_motion(published_goal, monkeypatch):
    from dexdemo.planning.wa37_motion import names, plan_motion, rig_for
    from dexdemo.planning.wa37_assets import dish_asset
    from dexdemo.simulation.arm_o6 import SDK_ARCHIVE, URDF
    from dexdemo.simulation.o6 import ROOT
    from dexdemo.simulation.arm_grasp import P4_IK_SEED
    from scripts.v04_b1_benchmark import STARTS

    root = Path(os.getenv("DEXDEMO_WORKER_C_ROOT", Path.home() / "Downloads/worker_c_c1"))
    if not ((root / "generated/scene.xml").is_file() and SDK_ARCHIVE.is_file()
            and URDF.is_file() and (ROOT / "o6_right.xml").is_file()):
        pytest.skip("private C1 and robot fixtures unavailable")
    monkeypatch.setenv("DEXDEMO_WORKER_C_ROOT", str(root))
    ref = published_goal["task_pose_ref"]
    scene = dict(fixture="worker_c_dish", scene_revision=1, observed_scene_version=ref["scene_version"],
                 object_pose=ref["object_pose"], asset_ref=dish_asset("cup_1", "wall"), obstacles=[])
    rig = rig_for(scene)
    state = dict(joint_names=names(rig), positions=(P4_IK_SEED + STARTS["start_1"]).tolist())
    def solve(current):
        return plan_motion(start_state=state, goalset_ref=[published_goal], phase="pregrasp",
                           collision_scene_ref=current, budget=1)
    assert solve(scene)["reason_code"] == "ik_unreachable"
    assert solve(scene | {"observed_scene_version":"stale"})["reason_code"] == "stale_snapshot"
    assert solve(scene | {"asset_ref":dish_asset("plate_1", "wall")})["reason_code"] == "task_region_binding_mismatch"


if __name__ == "__main__":
    run_producer_fixture()
