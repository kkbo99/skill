from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

import mujoco as mj

from dexdemo import competition
from dexdemo.control import Client


class SteppingSession(competition._CompetitionSession):
    """Exercise a continuous MuJoCo call through the regular supervisor socket."""

    def call(self, op, args=None, *, request_id=None):
        if op != "step_until_stopped":
            return super().call(op, args, request_id=request_id)
        model = mj.MjModel.from_xml_string(
            '<mujoco><worldbody><body><freejoint/><geom size=".05"/></body></worldbody></mujoco>')
        data = mj.MjData(model)
        mj.mj_step(model, data)
        # Wrist experiments spawn another native interpreter under Control.
        writer = """
from pathlib import Path
import sys
import mujoco as mj
model = mj.MjModel.from_xml_string('<mujoco/>')
data = mj.MjData(model)
with Path(sys.argv[1]).open('w') as record:
    while True:
        mj.mj_step(model, data, nstep=1024)
        print(data.time, file=record, flush=True)
"""
        subprocess.Popen([sys.executable, "-c", writer, str(self.output / "child-steps")])
        (self.output / "started").write_text(str(data.time))
        for _ in range(10000):
            mj.mj_step(model, data, nstep=10000)
        (self.output / "finished").touch()
        return {"ok": True}


def test_stop_during_native_motion_over_socket(tmp_path, monkeypatch):
    monkeypatch.setattr(competition, "_CompetitionSession", SteppingSession)
    control = competition.CompetitionControl(tmp_path, profile="box")
    with TemporaryDirectory(dir="/tmp") as sockets:
        socket = str(Path(sockets) / "control.sock")
        server = control.serve(socket)
        client = Client(socket, timeout=10)
        try:
            task = client.call("_begin_task")
            with ThreadPoolExecutor(max_workers=1) as pool:
                action = pool.submit(client.call, "step_until_stopped")
                try:
                    deadline = time.monotonic() + 5
                    steps = control.output / "child-steps"
                    while not (steps.exists() and steps.stat().st_size):
                        assert time.monotonic() < deadline
                        time.sleep(.01)
                    stop = Client(socket, timeout=2).call("safe_stop", {"reason": "operator interrupt"})
                    assert stop["ok"]
                    assert not control.process.worker.is_alive()
                    assert not (control.output / "finished").exists()
                    assert action.result(timeout=2)["status"] == "aborted"
                    size = steps.stat().st_size
                    time.sleep(.08)
                    assert steps.stat().st_size == size
                    assert not client.call("_begin_task")["ok"]
                    assert not client.call("step_until_stopped")["ok"]
                    verdict = client.call("_verdict")
                    assert verdict["task_id"] == task["task_id"]
                    assert verdict["safety_stop"] == stop["data"]["latched"]
                    assert not verdict["task_verified"] and not verdict["evidence_ids"]
                finally:
                    control.close()
        finally:
            server.shutdown()
            server.server_close()
            control.close()


def test_unknown_holding_invalidates_existing_goal_evidence(tmp_path):
    session = competition._CompetitionSession(tmp_path, "box")
    try:
        assert session.call("_begin_task")["ok"]
        session.evidence[session.default_goal] = ["previous-success"]
        session.sim.world.holding = "unknown"
        verdict = session.call("_verdict")
        assert not verdict["task_verified"] and verdict["safety_stop"]
        assert not session.call("_begin_task")["ok"]
    finally:
        session.close()


def test_wrist_has_single_verifier_and_no_placement_verdict(tmp_path):
    session = competition._CompetitionSession(tmp_path, "wrist")
    try:
        catalog = session.call("_competition_tools")
        assert [tool["function"]["name"] for tool in catalog["tools"]] == ["verify_carton_wrist"]
        assert session.call("_begin_task")["ok"]
        session.evidence["verify_carton_wrist"] = ["unit-test"]
        verdict = session.call("_verdict")
        assert verdict["task_verified"] and verdict["placement"] is None
    finally:
        session.close()
