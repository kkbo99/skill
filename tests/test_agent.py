"""End to end through OpenRUA, with a scripted endpoint in place of GPT."""
import asyncio
import json
import tempfile
from pathlib import Path

import pytest
from openrua.testing import check_manifest

from dexdemo.agent.runner import MANIFEST, run_task
from dexdemo.testing import scripted_llm

TASK = "使用镊子夹取桌面上的红色小球，并放入右侧容器。"


def test_openrua_conformance():
    assert check_manifest(MANIFEST).name == "dexhand-gpt"


@pytest.fixture
def run(make, monkeypatch, tmp_path):
    def go(tasks=(TASK,), verdict_args=None, **faults):
        llm, url = scripted_llm.start()
        monkeypatch.setenv("OPENAI_BASE_URL", url)
        monkeypatch.setenv("OPENAI_API_KEY", "offline-test")
        monkeypatch.setenv("DEXDEMO_LLM_LABEL", "scripted-not-gpt")
        control = make(**faults)
        sock = str(Path(tempfile.mkdtemp(prefix="dx", dir="/tmp")) / "s")   # AF_UNIX paths must be short
        server = control.serve(sock)
        try:
            options = {} if verdict_args is None else {"verdict_args": verdict_args}
            result = asyncio.run(run_task(list(tasks), sock, tmp_path, show=lambda s: None, timeout_s=60, **options))
        finally:
            server.shutdown()
            llm.shutdown()
        events = [json.loads(l) for l in open(Path(result["log"]) / "events.jsonl")]
        return control, result, [e["name"] for e in events if e["kind"] == "tool_started"], llm.requests
    return go


def test_normal_task(run):
    control, r, tools, requests = run()
    assert r["agent_status"] == "completed" and r["placement_verified"]["container"] == "container_right", r
    assert r["safety_stop"] is None and r["mode"] == "mock"
    sent = [o for o in requests[-1]["input"] if o.get("type") == "function_call_output" and isinstance(o["output"], list)]
    assert sent[0]["output"][1]["image_url"].startswith("data:image/jpeg;base64,")
    assert b"offline-test" not in b"".join(p.read_bytes() for p in Path(r["log"]).iterdir())


def test_multi_turn(run):
    _, r, tools, _ = run(tasks=(TASK, TASK))
    assert r["agent_status"] == "completed" and tools.count("get_robot_status") == 2


def test_target_missing(run):
    _, r, tools, _ = run(missing_objects=["red"])
    assert tools[-1] == "locate_target" and r["placement_verified"] is None
    turn, = r["turns"]
    assert turn["task_status"] == "failed" and turn["reason_code"] == "target_not_found"
    assert turn["evidence_ids"] == turn["failure_evidence_ids"] == turn["operations"][-1]["evidence_ids"]


def test_limited_retry_succeeds(run):
    _, r, tools, _ = run(grasp_slips=1)
    assert r["placement_verified"] and r["grasp_attempts"] == 2


def test_limited_retry_gives_up(run):
    _, r, tools, _ = run(grasp_slips=99)
    assert r["placement_verified"] is None and r["grasp_attempts"] == 3


@pytest.mark.parametrize("fault,reason", [({"tool_slip_at_arm_step": 30}, "tool_slipped"), ({"comm_loss_at_arm_step": 30}, "communication_lost")])
def test_safety_abort(run, fault, reason):
    _, r, tools, _ = run(**fault)
    assert reason in r["safety_stop"] and r["placement_verified"] is None and tools[-1] == "approach_target"


def test_dead_worker_ends_the_run_and_stops_the_robot(run, monkeypatch):
    monkeypatch.setattr("dexdemo.agent.runner.agent_settings", lambda: ("m", {"max_steps": "not-a-number"}))
    _, r, tools, _ = run()
    assert r["agent_status"] in ("disconnected", "unknown") and "agent ended" in r["safety_stop"] and not tools


@pytest.mark.parametrize("failures", [0, 1])
def test_empty_hand_battery_openrua(run, failures):
    c, result, tools, _ = run(tasks=("拿起镊子，夹取纽扣电池，放到右侧容器。",), hold=False, tool_failures=failures)
    assert result["placement_verified"]["label"] == "battery", result
    assert tools.count("acquire_tool") == failures + 1 and c.robot.tool_in_hand
    assert "execute_tool_acquisition" not in tools
    if failures:
        turn, = result["turns"]
        assert turn["task_status"] == "verified" and turn["reason_code"] is None
        failed = next(op for op in turn["operations"] if op["status"] == "failed")
        assert turn["failure_evidence_ids"] == failed["evidence_ids"]
        first = tools.index("acquire_tool")
        second = tools.index("acquire_tool", first + 1)
        assert "inspect_workspace" in tools[first + 1:second]
    assert tools.index("estimate_tool_tcp") < tools.index("fine_align")

def test_text_only_followup_cannot_inherit_placement(run, monkeypatch):
    original = scripted_llm.decide
    def decide(items):
        if any(m.get("content") == "only report" for m in items if m.get("role") == "user"):
            return None, "placement verified"
        return original(items)
    monkeypatch.setattr(scripted_llm, "decide", decide)
    _, r, _, _ = run(tasks=(TASK, "only report"))
    assert not r["all_tasks_verified"]
    assert r["placement_verified"] is None
    first, second = r["turns"]
    assert first["task_verified"] and first["evidence_ids"]
    assert first["task_id"] != second["task_id"]
    assert not second["task_verified"] and not second["evidence_ids"]
    assert first["task_status"] == "verified" and second["task_status"] == "unverified"
    assert first["evidence_ids"] == first["operations"][-1]["evidence_ids"]
    assert {op["task_id"] for op in first["operations"]} == {first["task_id"]}
    assert not second["tool_calls"]
    events = [json.loads(line) for line in (Path(r["log"]) / "events.jsonl").read_text().splitlines()]
    assert all(e["turn_id"] == first["turn_id"] and e["task_id"] == first["task_id"]
               for e in events if e["kind"] == "tool_started")


def test_mcp_refuses_real_mode_before_starting_task(monkeypatch):
    from dexdemo.agent import mcp
    ops = []
    class RealControl:
        def call(self, op):
            ops.append(op)
            return {"mode": "real", "ok": True}
    monkeypatch.setattr(mcp, "Client", lambda path: RealControl())
    with pytest.raises(SystemExit):
        mcp.main("unused")
    assert ops == ["_mode"]


def test_rejected_task_start_does_not_stop_other_operation(run, monkeypatch):
    from dexdemo.control import Control
    original = Control.call
    stop_requests = []

    def busy(control, op, *args, **kwargs):
        if op == "_begin_task":
            return {"ok": False, "reason": "another skill is running"}
        if op == "safe_stop":
            stop_requests.append(op)
        return original(control, op, *args, **kwargs)
    monkeypatch.setattr(Control, "call", busy)
    with pytest.raises(RuntimeError, match="another skill is running"):
        run()
    assert stop_requests == []


@pytest.mark.parametrize("container,expected", [("container_left", "failed"), ("container_right", "verified")])
def test_task_goal_binds_requested_container(run, container, expected):
    _, result, _, _ = run(verdict_args=[{"container": container}])
    turn, = result["turns"]
    assert turn["task_status"] == expected
    if expected == "failed":
        assert turn["reason_code"] == "GoalArgumentMismatch" and turn["failure_evidence_ids"]
        assert result["placement_verified"] is None
