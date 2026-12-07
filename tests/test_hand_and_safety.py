import time

import pytest

from dexdemo.adapters.base import Trajectory
from dexdemo.adapters.mock import MockRobotAdapter
from dexdemo.config import Config, NotConfigured
from dexdemo.hand import HandSkills
from dexdemo.safety import Authorizer, Rejected, SafetyGateway, SafetyStop


@pytest.fixture
def rig(cfg):
    robot = MockRobotAdapter(cfg)
    robot.connect()
    auth = Authorizer(cfg)
    auth.grant_mock()
    gw = SafetyGateway(robot, cfg, auth)
    return robot, gw, HandSkills(gw, cfg)


def move(gw, target, speed=0.1):
    return gw.execute("arm", gw.adapter.plan_tcp_move(target, speed), skill="move_tcp", level=8,
                      source="agent", tcp_target=target)


def test_hold_open_close_release_pressure_keep_tool(rig):
    robot, gw, hand = rig
    assert hand.get_tool_state()["held"] is False
    assert hand.hold_tool()
    for _ in range(5):
        hand.close_tweezer()
        assert robot.gap < 0.001
        hand.release_pressure()
        assert robot.gap > 0.019 and hand.verify_tool_grasp()


def test_release_tool_is_different_from_release_pressure(rig):
    robot, gw, hand = rig
    hand.hold_tool()
    hand.release_tool()
    assert not robot.tool_in_hand and gw.latched is None
    with pytest.raises(Rejected, match="tool_not_held"):
        hand.open_tweezer()


def test_unauthorized_rejected_and_nothing_moves(cfg):
    robot = MockRobotAdapter(cfg)
    robot.connect()
    hand = HandSkills(SafetyGateway(robot, cfg, Authorizer(cfg)), cfg)
    before = dict(robot.q)
    with pytest.raises(Rejected, match="unauthorized"):
        hand.hold_tool()
    assert robot.q == before


def test_limits(rig):
    robot, gw, hand = rig
    run = lambda **k: gw.execute("hand", Trajectory(("thumb_1",), (k["t"],), ((k["q"],),)),
                                 skill=k.get("skill", "single_joint"), level=5, source="operator")
    for kw, match in (({"q": 9.0, "t": 60}, "joint_limit"), ({"q": 1.0, "t": 0.01}, "velocity_limit"),
                      ({"q": float("nan"), "t": 1}, "malformed"), ({"q": .1, "t": 1, "skill": "made_up"}, "not_verified")):
        with pytest.raises(Rejected, match=match):
            run(**kw)
    with pytest.raises(Rejected, match="outside_workspace"):
        move(gw, (0.4, 0.0, -0.05))
    with pytest.raises(Rejected, match="speed"):
        move(gw, (0.4, 0.0, 0.1), speed=1.0)
    assert gw.latched is None and robot.arm_steps == 0


@pytest.mark.parametrize("fault,reason", [({"comm_loss_at_arm_step": 5}, "communication_lost"),
                                          ({"tool_slip_at_arm_step": 5}, "tool_slipped")])
def test_fault_during_motion_stops_and_latches(cfg, fault, reason):
    robot = MockRobotAdapter(cfg, **fault)
    robot.connect()
    auth = Authorizer(cfg)
    auth.grant_mock()
    gw = SafetyGateway(robot, cfg, auth)
    HandSkills(gw, cfg).hold_tool()
    with pytest.raises(SafetyStop, match=reason):
        move(gw, (0.5, -0.1, 0.1))
    assert robot.arm_steps <= 8
    robot.comm_ok = True
    with pytest.raises(SafetyStop):
        move(gw, (0.4, 0.0, 0.1))


def test_watchdog_catches_slip_while_idle(rig):
    robot, gw, hand = rig
    hand.hold_tool()
    gw.start_watchdog(0.005)
    robot.tool_in_hand = False
    time.sleep(0.3)
    gw.close()
    assert gw.latched.startswith("tool_slipped")


@pytest.mark.parametrize("value,reason", [(False, "estop_active"), (None, "estop_feedback_missing")])
def test_estop(rig, value, reason):
    robot, gw, hand = rig
    robot.estop_ok = value
    with pytest.raises(SafetyStop, match=reason):
        hand.hold_tool()


def test_real_template_has_no_executable_pose(rig):
    real = Config("config/real")
    hand = HandSkills(rig[1], real)
    with pytest.raises(NotConfigured):
        hand.pose("tweezer_closed")
    assert real.get("robot.safety.verified_skills") in (None, [])


def test_real_authorization_levels(tmp_path):
    auth = Authorizer(Config("config/real"), tmp_path)
    with pytest.raises(Rejected):
        auth.grant_mock()
    assert "no human" in auth.refusal(5, "operator")
    with pytest.raises(Rejected):
        auth.authorize(5, "op", 60)
    with pytest.raises(Rejected):
        auth.accept(3, "op", "skipping ahead")
    for n in range(1, 5):
        auth.accept(n, "op", "ok")
    auth.authorize(5, "op", 60)
    assert auth.refusal(5, "operator") is None
    assert "needs level 6" in auth.refusal(6, "operator")
    assert "needs level 10" in auth.refusal(5, "agent")
    auth.authorize(5, "op", 0.01)
    time.sleep(0.02)
    assert "expired" in auth.refusal(5, "operator")
