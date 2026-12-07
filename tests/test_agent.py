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
    def go(tasks=(TASK,), **faults):
        llm, url = scripted_llm.start()
        monkeypatch.setenv("OPENAI_BASE_URL", url)
        monkeypatch.setenv("OPENAI_API_KEY", "offline-test")
        monkeypatch.setenv("DEXDEMO_LLM_LABEL", "scripted-not-gpt")
        control = make(**faults)
        sock = str(Path(tempfile.mkdtemp(prefix="dx", dir="/tmp")) / "s")   # AF_UNIX paths must be short
        server = control.serve(sock)
        try:
            result = asyncio.run(run_task(list(tasks), sock, tmp_path, show=lambda s: None, timeout_s=60))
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


def test_empty_hand_battery_openrua(run):
    c, result, tools, _ = run(tasks=("拿起镊子，夹取纽扣电池，放到右侧容器。",), hold=False, tool_failures=1)
    assert result["placement_verified"]["label"] == "battery", result
    assert tools.count("plan_tool_acquisition") == 2 and c.robot.tool_in_hand
    assert tools.index("estimate_tool_tcp") < tools.index("fine_align")
