import sqlite3
import threading

from dexdemo.control import Control, Client


def test_new_task_keeps_payload_and_transform(make):
    c = make()
    for name in ("locate_target", "prepare_tweezer", "approach_target", "fine_align",
                 "grasp_target", "lift_target", "verify_grasp"):
        assert c.call(name, {"label": "battery"} if name == "locate_target" else {})["ok"]
    offset = c.skills.tip_offset
    c.call("_begin_task")
    assert c.skills.holding == "object" and c.skills.tip_offset == offset
    assert not c.call("locate_target", {"label": "red"})["ok"]
    assert c.call("get_world_state")["data"]["payload"] == "verified"


def test_duplicate_and_conflict(make):
    c = make(hold=False)
    assert c.call("plan_tool_acquisition")["ok"]
    r = c.call("execute_tool_acquisition", request_id="once")
    steps = c.robot.arm_steps
    assert r["ok"] and steps
    assert c.call("execute_tool_acquisition", request_id="once") == r
    assert c.call("prepare_tweezer", request_id="once")["status"] == "rejected"
    assert c.robot.arm_steps == steps
    assert c.call("get_operation_status", {"operation_id": r["operation_id"]}) == r


def test_parallel_and_stop(make, monkeypatch):
    c = make()
    entered, release = threading.Event(), threading.Event()
    original = c.vision.capture_image

    def delayed():
        entered.set()
        release.wait(3)
        return original()

    monkeypatch.setattr(c.vision, "capture_image", delayed)
    t = threading.Thread(target=lambda: c.call("inspect_workspace", request_id="slow"))
    t.start()
    try:
        assert entered.wait(1)
        assert c.call("inspect_workspace", request_id="slow")["status"] == "executing"
        assert c.skills.run("prepare_tweezer")["status"] == "rejected"
        assert c.call("safe_stop", {"reason": "test"})["ok"] and c.gateway.latched
    finally:
        release.set()
        t.join()


def test_recovery_and_evidence(cfg, tmp_path):
    c = Control(cfg, log_dir=tmp_path)
    c.start()
    r = c.call("plan_tool_acquisition", request_id="lost")
    c.close()
    with sqlite3.connect(tmp_path / "mock.sqlite") as db:
        assert db.execute("select count(*) from evidence").fetchone()[0] == 1
        db.execute("update episodes set result=null")
    c = Control(cfg, log_dir=tmp_path)
    try:
        c.start()
        old = c.call("plan_tool_acquisition", request_id="lost")
        assert old["operation_id"] == r["operation_id"]
        assert old["status"] == "unknown" and not old["retryable"]
        assert c.skills.pending is None
    finally:
        c.close()


def test_invalid_and_unreachable(make):
    c = make()
    for args in ([], {"label": float("nan")}, {"label": 2}, {"label": ""}):
        assert c.call("locate_target", args)["status"] == "rejected"
    assert not c.gateway.latched
    r = Client("/nonexistent/robot.sock").call("prepare_tweezer")
    assert r["status"] == "unknown" and r["operation_id"] and not r["retryable"]


def test_journal_has_one_owner(cfg, tmp_path):
    import pytest
    c = Control(cfg, log_dir=tmp_path)
    try:
        with pytest.raises(BlockingIOError):
            Control(cfg, log_dir=tmp_path)
    finally:
        c.close()


def test_payload_without_task_cannot_move(make):
    c = make()
    c.skills.holding = "maybe"
    c.call("_begin_task")
    before = c.robot.arm_steps
    assert c.call("lift_target")["status"] == "rejected"
    assert c.robot.arm_steps == before


def test_restart_after_uncertain_motion_blocks_new_motion(cfg, tmp_path):
    c = Control(cfg, log_dir=tmp_path)
    c.start()
    c.call("plan_tool_acquisition")
    c.call("execute_tool_acquisition", request_id="interrupted")
    c.close()
    with sqlite3.connect(tmp_path / "mock.sqlite") as db:
        db.execute("update episodes set result=null, phase='executing' where id='agent_interrupted'")
    c = Control(cfg, log_dir=tmp_path)
    try:
        c.start()
        assert c.call("get_world_state")["data"]["payload"] == "unknown"
        assert c.call("execute_tool_acquisition", request_id="interrupted")["status"] == "unknown"
        assert c.call("prepare_tweezer")["status"] == "rejected"
        assert c.robot.arm_steps == 0
    finally:
        c.close()


def test_socket_timeout_queries_same_motion(make, tmp_path, monkeypatch):
    import tempfile
    from pathlib import Path
    c = make(hold=False)
    assert c.call("plan_tool_acquisition")["ok"]
    entered, resume = threading.Event(), threading.Event()
    original = c.vision.capture_image

    def delayed():
        entered.set()
        resume.wait(3)
        return original()

    monkeypatch.setattr(c.vision, "capture_image", delayed)
    with tempfile.TemporaryDirectory(dir="/tmp") as directory:
        path = str(Path(directory) / "c")
        with c.serve(path) as server:
            try:
                slow = Client(path, timeout=.1)
                uncertain = slow.call("execute_tool_acquisition", request_id="socket")
                assert entered.is_set() and uncertain["status"] == "unknown"
                args = {"operation_id": uncertain["operation_id"]}
                client = Client(path)
                assert client.call("get_operation_status", args)["status"] == "executing"
                resume.set()
                import time
                deadline = time.monotonic() + 3
                while time.monotonic() < deadline:
                    if client.call("get_operation_status", args)["ok"]:
                        break
                    time.sleep(.01)
                assert c.robot.tool_in_hand and client.call("get_operation_status", args)["ok"]
                steps = c.robot.arm_steps
                assert client.call("execute_tool_acquisition", request_id="socket")["ok"]
                assert c.robot.arm_steps == steps
            finally:
                resume.set()
                server.shutdown()
