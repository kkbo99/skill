import threading

import pytest
from dexdemo.skills import tool_schemas

ARGS = {"tool_id": "tweezers_01", "required_functions": ["stable_hold"]}


def test_acquire_and_replay(make):
    c = make(hold=False, tool_pose=(.36, .09, -.35))
    assert "acquire_tool" in {s["name"] for s in tool_schemas()}
    r = c.call("acquire_tool", ARGS, request_id="take")
    assert r["verified"] and r["verification_level"] == "mock", r
    assert r["data"]["backend"] == "legacy_mock" and not c.robot.on_stand
    assert c.robot.tool_in_hand and c.skills.pending is None
    steps = c.robot.arm_steps
    assert c.call("acquire_tool", ARGS, request_id="take") == r
    c.call("_begin_task")
    assert c.call("get_world_state")["data"]["held_tool"] == "verified"
    assert not c.call("acquire_tool", ARGS)["ok"] and c.robot.arm_steps == steps


@pytest.mark.parametrize("kwargs", [{"missing_tool": True}, {"authorize": False}, {"hold": True}])
def test_fail_before_motion(make, kwargs):
    c = make(**{"hold": False, **kwargs})
    r = c.call("acquire_tool", ARGS)
    assert not r["ok"] and not r["verified"] and c.robot.arm_steps == 0


def test_failed_contact_and_unsupported_function(make):
    c = make(hold=False, tool_failures=1)
    assert not c.call("acquire_tool", dict(ARGS, required_functions=["squeeze"]))["ok"]
    assert c.robot.arm_steps == 0
    r = c.call("acquire_tool", ARGS)
    assert r["reason"] == "tool_grasp_failed" and not r["verified"]
    assert c.call("acquire_tool", ARGS)["verified"]


def test_cancel_while_planning(make, monkeypatch):
    c = make(hold=False)
    entered, resume = threading.Event(), threading.Event()
    capture = c.vision.capture_image

    def delayed():
        entered.set()
        resume.wait(3)
        return capture()

    monkeypatch.setattr(c.vision, "capture_image", delayed)
    result = {}
    t = threading.Thread(target=lambda: result.update(c.call("acquire_tool", ARGS, request_id="cancel")))
    t.start()
    try:
        assert entered.wait(1)
        op = c.call("acquire_tool", ARGS, request_id="cancel")
        assert op["status"] == "planning"
        assert c.call("cancel_operation", {"operation_id": op["operation_id"]})["ok"]
    finally:
        resume.set()
        t.join()
    assert result["status"] == "cancelled" and c.gateway.latched
    assert not c.robot.arm_steps and c.skills.pending is None


def test_verifier_requires_new_visual_evidence(make, monkeypatch):
    c = make(hold=False)
    capture = c.vision.capture_image
    old = capture()
    monkeypatch.setattr(c.vision, "capture_image", lambda: old if c.robot.tool_in_hand else capture())
    r = c.call("acquire_tool", ARGS)
    assert c.robot.tool_in_hand and not r["verified"] and not r["ok"]


def test_real_adapter_blocked_even_with_mock_grant(make):
    c = make(hold=False)
    c.robot.mode = "real"
    r = c.call("acquire_tool", ARGS)
    assert r["status"] == "rejected" and not c.robot.arm_steps


def test_registry_discovery_is_conservative(make):
    c = make(hold=False, authorize=False)
    info = c.call("discover_skills")["data"]["acquire_tool"]
    assert info["registered"] and not info["executable"]
    c.auth.grant_mock()
    assert c.call("discover_skills")["data"]["acquire_tool"]["executable"]
    c.call("safe_stop")
    assert not c.call("discover_skills")["data"]["acquire_tool"]["executable"]
