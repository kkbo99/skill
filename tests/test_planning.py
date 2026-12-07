from dataclasses import replace

import pytest

from dexdemo.planning import MotionPlanner
from dexdemo.safety import Rejected


@pytest.fixture
def planner(make):
    c = make()
    return MotionPlanner(c.gateway, c.config)


def test_swept_obstacle_and_replan(planner):
    plan = planner.plan_to_pose((.44, .06, .12), .10)
    assert plan.valid
    planner.scene.add_box("wall", (.3925, .06, .12), (.0001, .02, .02))
    with pytest.raises(Rejected, match="scene"):
        planner.execute_trajectory(plan, "operator")
    blocked = planner.replan(plan)
    assert not blocked.valid and "wall" in blocked.reason
    planner.scene.remove("wall")
    assert planner.execute_trajectory(planner.replan(blocked), "operator").tcp == pytest.approx((.44, .06, .12))


def test_cancel_and_start_change(planner):
    plan = planner.plan_to_pose((.44, .06, .12), .1)
    planner.cancel_trajectory(plan)
    with pytest.raises(Rejected, match="cancel"):
        planner.execute_trajectory(plan, "operator")
    new = planner.replan(plan)
    via = planner.plan_cartesian_path([(.34, .06, .15), (.4, .06, .15)], .1)
    assert (.34, .06, .15) in via.trajectory.points
    planner.execute_trajectory(via, "operator")
    assert not planner.validate_trajectory(new).valid


def test_joint_and_trajectory_constraints(planner):
    assert not planner.plan_to_joint_state({"gantry_x": .4}, .1).valid
    assert not planner.plan_to_pose((.44, .06, .12), .2).valid
    assert not planner.plan_to_pose((.44, .06, float("nan")), .1).valid
    plan = planner.plan_to_joint_state(dict(gantry_x=.44, gantry_y=.06, gantry_z=.12), .1)
    assert plan.valid
    traj = plan.trajectory
    for bad in [replace(traj, times=traj.times[:-1]), replace(traj, points=traj.points[:-1], times=traj.times[:-1]),
                replace(traj, times=tuple(t / 10 for t in traj.times))]:
        with pytest.raises(Rejected):
            planner.execute_trajectory(replace(plan, trajectory=bad), "operator")


def test_attachment_collision_and_detachment(planner):
    scene = planner.scene
    scene.update("battery", (.34, .06, .08))
    assert not planner.plan_to_pose((.34, .06, .08), .02).valid
    plan = planner.plan_to_pose((.34, .06, .08), .02, contacts=("battery",))
    planner.execute_trajectory(plan, "operator")
    scene.attach("battery", (0, 0, 0))
    scene.add_box("pin", (.39, .068, .08), (.001, .001, .001))
    assert not planner.plan_to_pose((.44, .06, .08), .1).valid
    scene.detach("battery", (.34, .06, .0016))
    assert planner.plan_to_pose((.44, .06, .08), .1).valid


def test_default_stand_requires_vertical_contact(planner):
    target = (.32, .09, .045)
    plan = planner.plan_to_pose(target, .02, contacts=("tool_stand",))
    assert not plan.valid and "tool_stand" in plan.reason
    above = planner.plan_to_pose((.32, .09, .08), .1)
    planner.execute_trajectory(above, "operator")
    assert not planner.plan_to_pose(target, .02).valid
    assert planner.plan_to_pose(target, .02, contacts=("tool_stand",)).valid
    assert not planner.plan_to_pose((.32, .09, .03), .02, contacts=("tool_stand",)).valid


def test_stale_plan_and_missing_authorization(make):
    c = make(hold=False, authorize=False)
    planner = MotionPlanner(c.gateway, c.config)
    plan = planner.plan_to_pose((.4, .06, .12), .1)
    with pytest.raises(Rejected, match="stale"):
        planner.execute_trajectory(replace(plan, stamp=plan.stamp - 10), "operator")
    with pytest.raises(Rejected, match="unauthorized"):
        planner.execute_trajectory(plan, "operator")
    assert c.robot.arm_steps == 0


def test_overflight_uses_actual_obstacle_height(planner):
    planner.scene.add_box("barrier", (.39, .06, .105), (.01, .06, .07))
    direct = planner.plan_to_pose((.44, .06, .12), .1)
    assert not direct.valid
    alternate = planner.replan(direct, overflight=True)
    assert alternate.valid and max(p[2] for p in alternate.waypoints) > .14
    planner.execute_trajectory(alternate, "agent")
    assert planner.gateway.adapter.kinematic_tip == pytest.approx((.44, .06, .12))


def test_unreachable(planner):
    plan = planner.plan_to_pose((.75, .06, .12), .1)
    assert not plan.valid and "outside_workspace" in plan.reason
