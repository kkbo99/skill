import math
import pytest

from dexdemo.control import Control


def ok(c, name, **args):
    result = c.call(name, args)
    assert result["ok"], result
    return result["data"]


def test_default_empty(cfg):
    c = Control(cfg)
    try:
        c.start()
        assert not c.robot.tool_in_hand and not c.robot.tool_presented
        assert not c.call("execute_tool_acquisition")["ok"]
    finally:
        c.close()


def acquire(c):
    ok(c, "get_robot_status")
    ok(c, "inspect_workspace")
    ok(c, "locate_target", label="battery")
    plan = ok(c, "plan_tool_acquisition")
    ok(c, "execute_tool_acquisition")
    ok(c, "verify_tool_grasp")
    ok(c, "estimate_tool_tcp")
    ok(c, "prepare_tweezer")
    return plan


def pick(c):
    for name in ("approach_target", "fine_align", "grasp_target", "lift_target", "verify_grasp"):
        ok(c, name)


def test_changed_inputs(make):
    plans = []
    for pose, battery, start in [((.32,.09,.35),(.45,-.05),.33), ((.46,.07,-1.1),(.39,.04),.38)]:
        c = make(hold=False, tool_pose=pose, battery_xy=battery)
        c.robot.q[c.robot.arm[0]] = start
        plan = acquire(c)
        assert abs(plan["yaw"] - pose[2]) < .1
        assert math.dist(c.skills.tip_offset, c.robot.tip_bias) < .001
        pick(c)
        ok(c, "place_target", container="container_right")
        ok(c, "verify_placement", label="battery", container="container_right")
        assert c.robot.tool_in_hand and not c.robot.carried
        plans.append((plan, c.skills.planner.requests))
    assert plans[0][0]["pregrasp"] != plans[1][0]["pregrasp"]
    assert plans[0][1] != plans[1][1]


def test_missing(make):
    c = make(hold=False, missing_tool=True)
    assert not c.call("plan_tool_acquisition")["ok"]
    assert c.robot.arm_steps == 0


def test_recover(make):
    c = make(hold=False, tool_failures=1)
    first = ok(c, "plan_tool_acquisition")
    assert c.call("execute_tool_acquisition")["retryable"]
    assert acquire(c)["grasp"] != first["grasp"]


def test_preheld(make):
    c = make()
    ok(c, "locate_target", label="battery")
    ok(c, "prepare_tweezer")
    assert not c.robot.arm_steps and c.skills.tip_offset


def test_transport_loss(make):
    c = make(hold=False, transport_slip=True)
    acquire(c)
    pick(c)
    assert not c.call("place_target", {"container":"container_right"})["ok"]
    assert not c.skills.placement


def test_alignment_failure(make, monkeypatch):
    c = make(hold=False)
    acquire(c)
    ok(c, "approach_target")
    monkeypatch.setattr(c.vision, "detect_tweezer_tips", lambda f: {"ok":False, "reason":"occluded"})
    assert not c.call("fine_align")["ok"]
    assert not c.call("grasp_target")["ok"]


def test_failed_battery_grasp(make):
    c = make(hold=False, grasp_slips=1)
    acquire(c)
    for name in ("approach_target", "fine_align", "grasp_target", "lift_target"):
        ok(c, name)
    assert not c.call("verify_grasp")["ok"]
    assert not c.call("place_target", {"container":"container_right"})["ok"]


def test_bounded_failure(make):
    c = make(hold=False, tool_failures=9)
    for _ in range(3):
        ok(c, "plan_tool_acquisition")
        assert not c.call("execute_tool_acquisition")["ok"]
    assert c.call("plan_tool_acquisition")["reason"] == "attempts_exhausted"


def test_moved_tool_invalidates_plan(make):
    c = make(hold=False)
    ok(c, "plan_tool_acquisition")
    c.robot.tool_pose = (.37, .08, .1)
    assert c.call("execute_tool_acquisition")["reason"] == "tool_moved"
    assert not c.robot.arm_steps


def test_tcp_outlier(make):
    c = make()
    c.robot.tip_bias = (.025, 0, 0)
    ok(c, "locate_target", label="battery")
    assert c.call("prepare_tweezer")["reason"] == "tcp_out_of_range"
    assert not c.call("approach_target")["ok"]


def test_unauthorized_empty_hand(make):
    c = make(hold=False, authorize=False)
    ok(c, "plan_tool_acquisition")
    before = dict(c.robot.q)
    r = c.call("execute_tool_acquisition")
    assert r["status"] == "rejected" and "unauthorized" in r["reason"]
    assert before == c.robot.q
