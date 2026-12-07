import pytest

from dexdemo.adapters.base import Trajectory
from dexdemo.config import Config, NotConfigured
from dexdemo.hand import POSES, smooth_trajectory
from dexdemo.safety import Rejected


def test_default_dimensions(make):
    c = make(hold=False)
    d = c.call("get_robot_status")["data"]["dimensions"]
    assert d == dict(hand_dof=6, arm_dof=3, hand_feedback=6, hand_actuators=6)
    assert len(c.hand.get_joint_positions()) == d["hand_feedback"]
    assert len(c.robot.q) == d["hand_feedback"] + d["arm_dof"]
    for name in POSES:
        assert tuple(c.hand.pose(name)) == tuple(c.robot.actuators)
    real = Config("config/real")
    assert real.dimensions()["hand_dof"] == 6
    assert real.dimensions()["hand_actuators"] is real.dimensions()["arm_dof"] is None
    assert all(real.get("poses.poses." + name) is None for name in POSES)


def test_passive_feedback_is_not_an_action(cfg):
    from dexdemo.control import Control
    cfg.data["robot"]["hand"]["joints"].append("coupled")
    cfg.data["robot"]["mock"]["mimic"] = {"coupled": {"parent":"index_1", "scale":.5, "offset":.01}}
    c = Control(cfg)
    try:
        c.start(hold_tool=True)
        c.hand.close_tweezer()
        q = c.hand.get_joint_positions()
        assert q["coupled"] == pytest.approx(.5*q["index_1"]+.01)
        assert len(q) > len(c.hand.pose("tweezer_closed"))
        with pytest.raises(Rejected):
            c.gateway.check("hand", Trajectory(("coupled",), (1.,), ((.1,),)), "single_joint", 5, "operator")
    finally:
        c.close()


def test_wrong_action_dimension(make):
    c = make()
    c.robot.poses["tool_acquisition"]["unexpected_axis"] = 0.
    with pytest.raises(NotConfigured):
        c.hand.pose("tool_acquisition")
    with pytest.raises(ValueError):
        smooth_trajectory(["a","b"], [0.,0.], [0.], [1.,1.])
    with pytest.raises(Rejected, match="malformed"):
        c.gateway.check("hand", Trajectory(("index_1",), (1.,), ((.1,.2),)), "single_joint", 5, "operator")


def test_different_hand_layout(cfg):
    from dexdemo.control import Control
    hand = cfg.data["robot"]["hand"]
    removed = hand["joints"].pop(0)
    hand["actuated_joints"].remove(removed)
    hand["dof"] -= 1
    for pose in cfg.data["poses"]["poses"].values():
        del pose[removed]
    c = Control(cfg)
    try:
        c.start(hold_tool=True)
        c.hand.close_tweezer()
        c.hand.release_pressure()
        assert c.hand.verify_tool_grasp()
        assert len(c.hand.get_joint_positions()) == hand["dof"]
    finally:
        c.close()


def test_empty_hand_has_no_tool_closure(make):
    c = make(hold=False)
    assert c.hand.get_tool_state()["closure"] is None
