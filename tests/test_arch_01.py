import math

import pytest

from dexdemo.core.task_spec import FramePose, ObjectState, Predicate, TaskSpec


@pytest.mark.parametrize(("kind", "predicate", "unit", "axis"), [
    ("rigid", "inside", "bool", None),
    ("revolute", "joint_min", "rad", [0., 0., 1.]),
    ("prismatic", "joint_min", "m", [1., 0., 0.]),
    ("compliant", "tool_gap_max", "m", None),
])
def test_functional_goal_round_trip(kind, predicate, unit, axis):
    pose = FramePose(parent="world", child="object", xyz_m=[1., 2., 3.],
                     xyzw=[0., 0., math.sqrt(.5), math.sqrt(.5)])
    assert pose.to_parent([1., 0., 0.]) == pytest.approx([1., 3., 3.])
    target = ObjectState(instance="object", kind=kind, source="oracle", revision=1,
                         pose=pose, joint_axis=axis, joint_range=[0., 1.] if axis else None)
    goal = Predicate(kind=predicate, subject="object", value=None if unit == "bool" else .02,
                     unit=unit, reference="basket" if unit == "bool" else None)
    task = TaskSpec(id="demo", action=kind, goals=[goal], timeout_s=10.)
    assert TaskSpec.model_validate_json(task.model_dump_json()) == task
    assert ObjectState.model_validate_json(target.model_dump_json()) == target
    with pytest.raises(ValueError):
        ObjectState(instance="object", kind=kind, source="oracle", revision=1)


def test_plan_binding_rejects_expired_and_changed_snapshots():
    from dexdemo.core.task_spec import PlanRequest, PlanResult

    task = TaskSpec(id="demo", action="grasp",
                    goals=[Predicate(kind="held", subject="obj", unit="bool")], timeout_s=2.)
    request = PlanRequest(task=task, target=ObjectState(instance="obj", kind="rigid", source="unknown", revision=1),
                          scene_version="scene", robot_version="robot", arm_names=["a"],
                          arm_rad=[0.], hand_names=["h"], hand_rad=[0.], captured_at_s=100.)
    result = PlanResult.for_request(request, failure="unreachable")
    result.require_current(request, 101.)
    with pytest.raises(ValueError, match="expired"):
        result.require_current(request, 102.01)
    with pytest.raises(ValueError, match="changed"):
        result.require_current(request.model_copy(update={"scene_version": "changed"}), 101.)
