"""Operator-local integration across grasp, path planning and feedback tools."""
import pytest

from dexdemo.toolbox import Toolbox


def test_joint_operator_evidence(tmp_path, monkeypatch):
    monkeypatch.setenv("WA37_GRASP_RUNS", str(tmp_path / "empty"))
    box = Toolbox(tmp_path / "joint.sqlite")
    try:
        missing = box.call("retrieve_grasps", {
            "object_id": "box", "scene_revision": "v04_a_nominal/box",
        })
        assert not missing["ok"] and missing["reason_code"]
        path = box.call("plan_articulation", {
            "part_ref": {"joint_type": "slide", "axis": [1, 0, 0], "anchor": [0, 0, 0],
                         "limits": [0, .2], "current": .01, "target": .07, "frame": "world",
                         "palm_pose": {"position": [0, 0, .2], "xyzw": [0, 0, 0, 1]}},
            "grasp_id": "reference", "steps": 3,
        })
        assert path["ok"] and path["mode"] == "offline" and not path["verified"]
        assert path["data"]["palm_targets"][-1]["position"] == pytest.approx([.06, 0, .2])
        sensor = box.call("read_tactile", {"robot_id": "right"})
        assert not sensor["ok"] and sensor["reason_code"] == "communication_lost"
        assert len({r["operation_id"] for r in (missing, path, sensor)}) == 3
    finally:
        box.close()
