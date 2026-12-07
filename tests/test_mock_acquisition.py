import math

import pytest

from dexdemo.adapters.mock import MockRobotAdapter


@pytest.mark.parametrize("offset, angle, held", [
    (0.006, 0, True), (-0.006, 0, True), (0.015, 0, False), (0, 0.4, False),
])
def test_handle_alignment(cfg, offset, angle, held):
    r = MockRobotAdapter(cfg, tool_pose=(0.38, 0.1, 1.1))
    r.tool_presented = False
    x, y, yaw = r.tool_pose
    r.grasp_yaw = yaw + angle
    r.q.update(zip(r.arm, (x + offset * math.cos(yaw), y + offset * math.sin(yaw), r.tool_height)))
    r.q.update(r.poses["tweezer_hold"])
    r._physics()
    assert r.tool_in_hand is held


def test_transport_slip_after_verification(cfg):
    r = MockRobotAdapter(cfg, transport_slip=True)
    r.connect()
    r.q.update(r.poses["tweezer_closed"])
    r._physics()
    x, y, z = r.objects["battery"]
    r.q.update(zip(r.arm, (x - r.tip_bias[0], y - r.tip_bias[1], z)))
    r.carried = "battery"
    for delta in (0.03, 0.08):
        target = (x - r.tip_bias[0] - delta, y - r.tip_bias[1], 0.1)
        r.execute("arm", r.plan_tcp_move(target, 0.1), lambda: None)
        assert bool(r.carried) == (delta < 0.05)
    assert r.objects["battery"][2] == z
