"""Integration checks against the controlled Worker C static export and SAM publications."""
import os
from pathlib import Path

import pytest

from dexdemo.perception.competition_observations import replay_goal


@pytest.fixture(scope="module")
def frozen_export():
    location = os.environ.get("SYS_INT_POSE46_INPUTS")
    library = os.environ.get("SYS_INT_OCTOMAP_LIBRARY")
    if not location or not library:
        pytest.skip("requires the controlled #46 RGB-D/SAM bundle and native OctoMap bridge")
    return Path(location), Path(library)


@pytest.mark.parametrize(("group", "instance", "primitive", "reason"), [
    ("-objects", "spoon:1", "plane", "task_region_binding_mismatch"),
    ("", "bowl:1", "circle", "ambiguous_task_target"),
    ("-objects", "cloth:1", "plane", "target_missing"),
])
def test_worker_c_replay_at_competition_planner(frozen_export, group, instance, primitive, reason):
    inputs, library = frozen_export
    result = replay_goal(inputs / f"bundle{group}", inputs / f"predictions{group}", library,
                         instance=instance, primitive=primitive,
                         scene_version="5b8000c398e4d1bd6e52731d339b9761f6844f213ecdbaf0caa11b62384038b3",
                         required_observables=["visible_origin"], max_sigma_m=.002,
                         hand_shape_ref="o6-open", palm_xyzw=[0, 0, 0, 1], offset_world_m=[0, 0, .1])
    assert result["source"] == "semantic_prediction"
    assert result["status"] == "rejected" and result["reason"] == reason
    assert result["motion_authorized"] is False and "goal" not in result
    if instance == "spoon:1":
        assert result["stage"] == "worker_a_region_goal"
        assert result["object_state"]["pose"] is None
        record = result["pose_evidence"]
        assert result["affordance"]["evidence"] == record["region"]["evidence"]
        assert result["affordance"]["frame"] == record["base"] == "table"
        assert result["object_state"]["geometry_version"] == record["geometry_version"]
        assert set(record["result"]["observable"]) == {"visible_origin", "unoriented_normal"}
        assert len(record["observations"]) == 2


def test_host_tool_has_no_agent_arguments_and_requires_host_configuration(monkeypatch):
    from dexdemo.perception.competition_observations import observe_competition_target
    from dexdemo.toolbox import LocalTool

    tool = LocalTool(observe_competition_target)
    assert tool.accepts({})
    assert not tool.accepts({"request": "override.json"})
    monkeypatch.delenv("WORKER_B_REQUEST", raising=False)
    assert observe_competition_target()["reason_code"] == "observation_configuration_missing"
