import pytest

from dexdemo.agent.worker import Brain


class SimulationClient:
    def __init__(self, tools):
        self.tools = tools

    def call(self, name):
        assert name == "_competition_tools"
        return {"ok": True, "mode": "simulation", "tools": self.tools}


def test_worker_uses_only_control_catalog(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "offline-test")
    monkeypatch.setenv("DEXDEMO_AGENT_PROFILE", "competition")
    schema = {"name": "OpenLid", "description": "Open a simulated lid",
              "parameters": {"type": "object", "properties": {"receiver": {"type": "string"}},
                             "required": ["receiver"], "additionalProperties": False}}
    brain = Brain("offline", None, 1, SimulationClient([schema]))
    assert [tool["name"] for tool in brain.tools] == ["OpenLid"]
    assert "OpenLid" in brain.instructions or "competition" in brain.instructions
    with pytest.raises(ValueError, match="catalog"):
        Brain("offline", None, 1, SimulationClient([]))


def test_scripted_box_uses_plan_returned_by_control():
    import json
    from dexdemo.competition_run import scripted_decider, MISSIONS
    choose = scripted_decider(["box-transfer"])
    history = [{"role": "user", "content": MISSIONS["box-transfer"].prompt}]
    name, _, _ = choose(history)
    assert name == "retrieve_grasps"
    history.append({"type": "function_call_output", "output": json.dumps({
        "ok": True, "data": {"candidates": [{"grasp_id": "actual-id"}]}})})
    assert choose(history)[:2] == ("plan_box_transfer", {"grasp_id": "actual-id"})
    history.append({"type": "function_call_output", "output": json.dumps({
        "ok": True, "data": {"plan_id": "returned-by-control"}})})
    assert choose(history)[:2] == ("execute_box_transfer", {"plan_id": "returned-by-control"})
    history.append({"type": "function_call_output", "output": '{"ok":false,"reason":"blocked"}'})
    assert choose(history)[0] is None


def test_simulation_client_waits_for_physical_operations(monkeypatch):
    from dexdemo.agent.worker import control_client
    monkeypatch.setenv("DEXDEMO_AGENT_PROFILE", "competition")
    assert control_client().timeout >= 900
    monkeypatch.delenv("DEXDEMO_AGENT_PROFILE")
    assert control_client().timeout == 90
