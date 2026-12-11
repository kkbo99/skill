import math
from types import SimpleNamespace as NS

import pytest

from dexdemo.adapters import wa37_runtime


def sample(cycle=2, stamp=2, age=.01):
    health = NS(ok=True, age_seconds=age, sampled_unix_ns=stamp)
    return NS(arm_health=health, ethercat_cycle=cycle, motion_latched=False,
              arms=[NS(id="right", positions_deg=[90.] * 7)],
              hands=[NS(id="right", health=health, positions_raw=[20] * 6, fault_codes=[0] * 6)])


def pair(second, times=(1., 1.01, 1.05, 1.06)):
    frames = iter([sample(1, 1), second])
    host = wa37_runtime.RuntimeReads(client=NS(state=lambda: next(frames)), clock=iter(times).__next__)
    result = host.read_robot_state()
    assert result["reason_code"] == "sensor_stale"
    return host.read_robot_state()


def test_bound_runtime_requires_observed_advancement_and_converts_units():
    result = pair(sample())
    assert result["ok"]
    assert result["data"]["arm_position_rad"] == pytest.approx([math.pi / 2] * 7)
    assert result["data"]["hand_position_raw"] == [20] * 6
    assert result["data"]["device_stamp"] is None


@pytest.mark.parametrize("field,value,reason", [
    ("cycle", 1, "sensor_stale"), ("stamp", 1, "sensor_stale"),
    ("age", .4, "sensor_stale"), ("age", float("nan"), "sensor_stale"),
    ("position", float("inf"), "invalid_feedback"), ("fault", 1, "device_fault"),
    ("hand", [], "invalid_feedback"), ("arm_missing", [], "invalid_feedback"),
    ("latched", True, "safety_latched")])
def test_bad_state(field, value, reason):
    state = sample()
    if field == "cycle":
        state.ethercat_cycle = value
    elif field == "stamp":
        state.hands[0].health.sampled_unix_ns = value
    elif field == "age":
        state.arm_health.age_seconds = value
    elif field == "position":
        state.arms[0].positions_deg[0] = value
    elif field == "fault":
        state.hands[0].fault_codes[0] = value
    elif field == "hand":
        state.hands[0].positions_raw = value
    elif field == "arm_missing":
        state.arms = value
    else:
        state.motion_latched = value
    assert pair(state)["reason_code"] == reason


def test_delayed_rpc_rejected_without_comparing_wall_clocks():
    assert pair(sample(), (1., 1.01, 1.05, 1.5))["reason_code"] == "sensor_stale"


def test_default_cli_cannot_select_hardware_or_submit_samples():
    tools = wa37_runtime.TOOLS
    assert set(tools) == {"read_robot_state", "read_tactile"}
    for read in tools.values():
        assert read()["reason_code"] == "communication_lost"
        assert read(robot_id="left")["reason_code"] == "unknown_robot"
        assert read(max_age_s=float("inf"))["reason_code"] == "invalid_request"


def test_tactile_cache_reports_saturation_without_freshness_or_contact():
    class API:
        hand_type, hand_joint = "right", "O6"

        def get_state(self):
            return [0] * 6

        def range_to_arc_right(self, raw, model):
            return [0.] * 6

        def __getattr__(self, name):
            if name in ("get_" + finger + "_matrix_touch" for finger in
                        ("thumb", "index", "middle", "ring", "little")):
                return lambda: [[255, 2, 3, 4]] * 10
            raise AssertionError(name)

    result = wa37_runtime.RuntimeReads(o6_api=API()).read_tactile()
    assert result["reason_code"] == "sensor_stale"
    assert result["data"]["raw_upper_rail_cells"]["thumb"] == 10
    assert result["data"]["contact"] == "unknown"
    assert result["data"]["valid_for_contact"] is False


def test_communication_errors_do_not_disclose_backend_details():
    def offline():
        raise OSError("private device address")
    result = wa37_runtime.RuntimeReads(client=NS(state=offline)).read_robot_state()
    assert result["reason_code"] == "communication_lost"
    assert "private" not in str(result)


def test_control_stop_latches_and_cannot_certify_physical_stop(cfg):
    from dexdemo.control import Control
    control = Control(cfg)
    try:
        result = wa37_runtime.request_control_stop(control, "test-stop")
        assert result["ok"] and result["data"]["physical_stop_confirmed"] is None
        assert control.gateway.latched == "safe_stop: test-stop"
        assert wa37_runtime.request_control_stop(control, "second")["data"]["latched"] == control.gateway.latched
    finally:
        control.close()


def test_runtime_health_rejection_precedes_missing_payload():
    state = sample()
    state.arm_health.ok = False
    state.arms = []
    assert pair(state)["reason_code"] == "sensor_stale"


def test_reconnect_requires_new_baseline():
    frames = iter([sample(1, 1), None, sample(3, 3), sample(4, 4)])

    def state():
        frame = next(frames)
        if frame is None:
            raise ConnectionError()
        return frame

    host = wa37_runtime.RuntimeReads(client=NS(state=state))
    results = [host.read_robot_state()["reason_code"] for _ in range(4)]
    assert results == ["sensor_stale", "communication_lost", "sensor_stale", None]


def test_control_timeout_latches_and_stops_mock_trajectory(make):
    import time
    from dexdemo.safety import SafetyStop
    control = make(hold=False)
    planner = control.skills.planner
    plan = planner.plan_to_pose((.35, .06, .12), .05)
    assert plan.valid
    control.gateway.deadline = time.monotonic() - 1
    with pytest.raises(SafetyStop, match="skill_timeout"):
        planner.execute_trajectory(plan, "operator")
    assert control.gateway.latched == "skill_timeout"
    assert control.robot.arm_steps < len(plan.trajectory.points)


def test_control_refuses_modified_midpoint_before_motion(make):
    from dataclasses import replace
    from dexdemo.safety import Rejected
    control = make(hold=False)
    planner = control.skills.planner
    plan = planner.plan_to_pose((.35, .06, .12), .05)
    points = list(plan.trajectory.points)
    assert len(points) >= 3
    points[1] = (.35, .08, .12)
    modified = replace(plan, trajectory=replace(plan.trajectory, points=tuple(points)))
    with pytest.raises(Rejected, match="modified trajectory"):
        planner.execute_trajectory(modified, "operator")
    assert control.robot.arm_steps == 0
