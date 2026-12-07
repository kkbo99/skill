import http.client
import json
import time
from contextlib import suppress

from .contracts import GraspPlan, Job, digest


class Client:
    def __init__(self, address, token):
        if address[0] != "127.0.0.1" or not token:
            raise ValueError("local Fake profile requires authenticated loopback")
        self.address, self.token = address, token

    def _call(self, method, path, data, timeout):
        conn = http.client.HTTPConnection(*self.address, timeout=timeout)
        try:
            body = None if data is None else json.dumps(data, allow_nan=False)
            conn.request(method, path, body, {"Authorization": "Bearer " + self.token,
                                             "Content-Type": "application/json"})
            response = conn.getresponse()
            if not 200 <= response.status < 300:
                raise ValueError(f"planner HTTP {response.status}")
            raw = response.read(1048577)
            if len(raw) > 1048576:
                raise ValueError("oversized reply")
            return json.loads(raw)
        except TimeoutError:
            raise
        except (OSError, http.client.HTTPException) as exc:
            raise ConnectionError("planner_unavailable") from exc
        finally:
            conn.close()

    def get(self, path, timeout=2):
        return self._call("GET", path, None, timeout)

    def post(self, path, data, timeout=2):
        return self._call("POST", path, data, timeout)

    def submit(self, request, timeout=2):
        reply = self.post("/v1/grasp/jobs", request.model_dump(mode="json"), timeout)
        return Job.model_validate(reply).job_id

    def status(self, job, timeout=2):
        reply = Job.model_validate(self.get(f"/v1/jobs/{job}", timeout))
        if reply.job_id != job:
            raise ValueError("job mismatch")
        return reply.model_dump()

    def cancel(self, job):
        return Job.model_validate(self.post(f"/v1/jobs/{job}/cancel", {}, .25)).model_dump()

    def solve(self, request, timeout=None):
        budget = request.budget.timeout_s
        deadline = time.monotonic() + (budget if timeout is None else min(timeout, budget))

        def remaining():
            left = deadline - time.monotonic()
            if left <= 0:
                raise TimeoutError("planning_timeout")
            return left

        job = self.submit(request, remaining())
        try:
            while True:
                info = self.status(job, remaining())
                if info["status"] == "succeeded":
                    plan = GraspPlan.model_validate(self.get("/v1/plans/" + info["plan_id"], remaining()))
                    remaining()
                    if plan.plan_id != info["plan_id"] or plan.request_digest != digest(request):
                        raise ValueError("plan mismatch")
                    return plan
                if info["error"] == "planning_timeout":
                    raise TimeoutError("planning_timeout")
                if info["status"] in ("cancelled", "failed"):
                    raise ValueError(info["error"] or "cancelled")
                time.sleep(min(.01, remaining()))
        except (TimeoutError, ConnectionError):
            with suppress(OSError, ValueError):
                self.cancel(job)
            raise
