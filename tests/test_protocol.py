import threading
import time
from contextlib import contextmanager

import pytest


@pytest.fixture
def request_data(make):
    from dexdemo.planning.snapshot import capture
    return capture(make(hold=False), "sample")


@contextmanager
def running(backend=None):
    from planning_service.server import Server
    from dexdemo.planning.client import Client
    with Server(("127.0.0.1", 0), "offline-test", backend) as server:
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": .01})
        thread.start()
        try:
            yield Client(server.server_address, "offline-test")
        finally:
            server.shutdown()
            thread.join()


def test_http_and_idempotency(request_data):
    from dexdemo.planning.validator import validate
    r = request_data
    with running() as client:
        assert client.get("/health")["alive"]
        assert not client.get("/ready")["gpu"]
        assert client.get("/v1/capabilities")["backend"] == "fake"
        a = client.submit(r)
        assert client.submit(r) == a
        with pytest.raises(ValueError, match="409"):
            client.submit(r.model_copy(update={"seed": 6}))
        start = time.monotonic()
        plan = client.solve(r)
        assert plan.backend == "fake" and not plan.validation_report.physical_verified
        assert plan.status == "candidate" and plan.verification_level == "mock"
        assert validate(plan, r, r, start) == plan
        assert client.get("/v1/plans/" + plan.plan_id) == plan.model_dump(mode="json")
        client.token = "wrong"
        with pytest.raises(ValueError, match="401"):
            client.submit(r)


def test_bad_input_and_real_denial(request_data):
    with running() as client:
        for key, value in [("extra", True), ("schema_version", "2"), ("mode", "real"),
                           ("robot_model", {}), ("history", ["../../etc"]), ("seed", True)]:
            with pytest.raises(ValueError, match="422"):
                client.post("/v1/grasp/jobs", {**request_data.model_dump(mode="json"), key: value})
        pose = request_data.object_pose
        for q in ([1., 0., 0., 1.], [0., 0., 0., float("nan")]):
            with pytest.raises(ValueError):
                type(pose).model_validate({**pose.model_dump(), "xyzw": q})


def test_reject_tampering_and_drift(request_data):
    from dexdemo.planning.validator import validate
    r = request_data
    with running() as client:
        start = time.monotonic()
        p = client.solve(r)
        for bad in (p.model_copy(update={"request_digest": "0" * 64}),
                    p.model_copy(update={"artifact_hash": "0" * 64}),
                    p.model_copy(update={"valid_for_s": 10000.})):
            with pytest.raises(ValueError):
                validate(bad, r, r, start)
        for current in (r.model_copy(update={"scene": r.scene.model_copy(update={"revision": 99})}),
                        r.model_copy(update={"mode": "real"}),
                        r.model_copy(update={"hand": r.hand.model_copy(update={"positions": [0.]})})):
            with pytest.raises(ValueError):
                validate(p, r, current, start)
        with pytest.raises(ValueError):
            validate(p, r, r, start - 300)
        for point in ([999., 1., 1.], [float("inf")], [0.]):
            raw = p.model_dump()
            raw["actions"][0]["arm"]["positions"] = [point]
            with pytest.raises(ValueError):
                validate(raw, r, r, start)


def test_cancel_timeout_and_late_result(request_data):
    from planning_service.fake import FakeBackend

    class Slow(FakeBackend):
        def solve(self, request, cancelled):
            time.sleep(.15)
            return super().solve(request, cancelled)

    with running(Slow()) as client:
        job = client.submit(request_data)
        assert client.cancel(job)["status"] == "cancelled"
        r = request_data.model_copy(update={"request_id": "slow"})
        job = client.submit(r)
        with pytest.raises(TimeoutError):
            client.solve(r, timeout=.04)
        time.sleep(.2)
        for key in ("sample", "slow"):
            status = client.status(client.submit(request_data.model_copy(update={"request_id": key})))
            assert status["status"] == "cancelled" and status["plan_id"] is None


def test_unreachable(request_data):
    from dexdemo.planning.client import Client
    with pytest.raises(ConnectionError):
        Client(("127.0.0.1", 0), "test").solve(request_data)


def test_control_probe_never_executes(make):
    from dexdemo.planning.snapshot import probe
    c = make(hold=False)
    before = dict(c.robot.q)
    with running() as client:
        p = probe(c, client)
        assert p.status == "candidate" and c.skills.pending is None
        assert not c.call("execute_tool_acquisition", {"plan_id": p.plan_id})["ok"]
        assert before == c.robot.q


def test_rehashed_motion_is_still_rejected(request_data):
    from dexdemo.planning.contracts import digest
    from dexdemo.planning.validator import validate
    with running() as client:
        start = time.monotonic()
        raw = client.solve(request_data).model_dump()
        raw["actions"][0]["arm"]["positions"][0][0] += .001
        raw["artifact_hash"] = digest(raw["actions"])
        raw["evidence_ids"] = ["trace_" + raw["artifact_hash"]]
        with pytest.raises(ValueError, match="forbids motion"):
            validate(raw, request_data, request_data, start)


def test_backend_failure_without_fallback(request_data):
    class Broken:
        def solve(self, request, cancelled):
            raise RuntimeError("internal")

    with running(Broken()) as client:
        with pytest.raises(ValueError, match="backend_failed"):
            client.solve(request_data)


def test_fake_rejects_unavailable_mapping(request_data):
    from dexdemo.planning.contracts import digest
    raw = request_data.model_dump()
    raw["hand"]["joint_names"] = ["unknown"]
    raw["hand"]["positions"] = [0.]
    raw["joint_mapping_hash"] = digest([raw["arm"]["joint_names"], ["unknown"]])
    with pytest.raises(ValueError):
        type(request_data).model_validate(raw)


def test_changed_scene_after_submit_blocks_probe(make):
    from dexdemo.planning.snapshot import probe
    c = make(hold=False)
    with running() as client:
        class ChangingScene:
            def solve(self, request):
                candidate = client.solve(request)
                c.skills.planner.scene.add_box("new", (.4, .1, .1), (.01, .01, .01))
                return candidate

        with pytest.raises(ValueError, match="scene"):
            probe(c, ChangingScene())
        assert c.robot.arm_steps == 0


def test_service_budget_expires(request_data):
    from planning_service.fake import FakeBackend

    class Late(FakeBackend):
        def solve(self, request, cancelled):
            time.sleep(.08)
            return super().solve(request, cancelled)

    r = request_data.model_copy(update={"budget": request_data.budget.model_copy(update={"timeout_s": .02})})
    with running(Late()) as client:
        job = client.submit(r)
        time.sleep(.2)
        status = client.status(job)
        assert status["status"] == "failed" and status["error"] == "planning_timeout"
        assert status["plan_id"] is None
