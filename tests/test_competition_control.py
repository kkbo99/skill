from tempfile import TemporaryDirectory

from dexdemo.competition import CompetitionControl
from dexdemo.control import Client


def test_box_ipc_task_bound_handles(tmp_path):
    control = CompetitionControl(tmp_path, profile="box")
    sockets = TemporaryDirectory(dir="/tmp")
    path = sockets.name + "/c.sock"
    server = control.serve(path)
    client = Client(path)
    try:
        assert client.call("_mode")["mode"] == "simulation"
        assert client.call("_competition_tools")["tools"]
        assert not client.call("_begin_task", {"verdict_tool": "retrieve_grasps"})["ok"]
        first = client.call("_begin_task")
        assert first["ok"]
        assert not client.call("verify_box_transfer", {"execution_id": "../arm.mjb"})["ok"]
        assert not client.call("_verdict")["task_verified"]
        assert not client.call("read_robot_state", {})["ok"]
        assert not client.call("_verdict")["evidence_ids"]
        second = client.call("_begin_task")
        assert second["task_id"] != first["task_id"]
    finally:
        server.shutdown()
        server.server_close()
        control.close()
        sockets.cleanup()


def test_task_argument_binding_and_idempotency(tmp_path):
    control = CompetitionControl(tmp_path, profile="box")
    try:
        goal = {"name": "verify_box_transfer", "arguments": {"execution_id": "expected"}}
        assert control.call("_begin_task", {"verdict_tool": goal})["ok"]
        result = control.call("verify_box_transfer", {"execution_id": "different"}, request_id="one")
        assert not result["ok"]
        assert control.call("_verdict")["reason_code"] == "GoalArgumentMismatch"
        assert control.call("_verdict")["failure_evidence_ids"] == result["evidence_ids"]
        assert control.call("verify_box_transfer", {"execution_id": "different"}, request_id="one") == result
        conflict = control.call("verify_box_transfer", {"execution_id": "expected"}, request_id="one")
        assert conflict["reason_code"] == "request_conflict"
    finally:
        control.close()
