import math

from dexdemo.toolbox import Toolbox


def test_operator_journal_and_input_boundary(tmp_path):
    calls = []

    def check_collision(*, path):
        calls.append(path)
        return {"ok": False, "reason_code": "payload_collision", "index": 2}

    tools = Toolbox(tmp_path / "operations.sqlite", [{"check_collision": check_collision}])
    try:
        result = tools.call("check_collision", {"path": [[0.1]]}, "once")
        assert result["reason_code"] == "payload_collision"
        assert result["mode"] == "offline" and not result["verified"]
        assert tools.call("check_collision", {"path": [[0.1]]}, "once") == result
        assert tools.call("check_collision", {"path": []}, "once")["reason"] == "request_conflict"
        for invalid in ({"path": math.nan}, {"foo": 3}, {}):
            assert tools.call("check_collision", invalid)["reason_code"] == "invalid_arguments"
        for name in ("safe_stop", "execute_plan", "get_world_state"):
            assert tools.call(name, {})["reason_code"] == "unknown_tool"
        assert calls == [[[0.1]]]
    finally:
        tools.close()
