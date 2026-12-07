"""Loopback-only Fake planning service, isolated from robot and authorization APIs."""
import hmac
import json
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, HTTPServer
from uuid import uuid4

from dexdemo.planning.contracts import GraspRequest, Job, digest
from .fake import FakeBackend


class Server(HTTPServer):
    def __init__(self, address, token, backend=None):
        if address[0] != "127.0.0.1" or not token:
            raise ValueError("loopback and token required")
        self.token = token
        self.backend = backend or FakeBackend()
        self.pool = ThreadPoolExecutor(max_workers=2)
        self.lock = threading.RLock()
        self.jobs, self.requests, self.plans, self.events = {}, {}, {}, {}
        super().__init__(address, Handler)

    def server_close(self):
        for event in self.events.values():
            event.set()
        self.pool.shutdown(wait=True, cancel_futures=True)
        super().server_close()

    def submit(self, request):
        key = digest(request)
        with self.lock:
            old = self.requests.get(request.request_id)
            if old:
                if old[0] != key:
                    return 409, {"error": "request_conflict"}
                return 200, self.jobs[old[1]].model_dump()
            if len(self.jobs) >= 512 or sum(j.status in ("queued", "running") for j in self.jobs.values()) >= 16:
                return 429, {"error": "capacity"}
            jid = uuid4().hex
            job = Job(job_id=jid, status="queued", plan_id=None, error=None)
            self.jobs[jid] = job
            self.requests[request.request_id] = key, jid
            self.events[jid] = threading.Event()
            self.pool.submit(self.work, jid, request, time.monotonic() + request.budget.timeout_s)
            return 202, job.model_dump()

    def work(self, jid, request, deadline):
        with self.lock:
            event = self.events[jid]
            if event.is_set():
                return
            self.jobs[jid] = self.jobs[jid].model_copy(update={"status": "running"})
        try:
            plan = self.backend.solve(request, event)
            error = None
        except Exception:
            error = "backend_failed"
        with self.lock:
            if event.is_set():
                return
            if time.monotonic() >= deadline:
                error = "planning_timeout"
            if error:
                update = dict(status="failed", error=error)
            else:
                self.plans[plan.plan_id] = plan.model_dump(mode="json")
                update = dict(status="succeeded", plan_id=plan.plan_id)
            self.jobs[jid] = self.jobs[jid].model_copy(update=update)

    def route(self, method, path, body):
        if method == "GET" and path == "/health":
            return 200, {"alive": True}
        if method == "GET" and path in ("/ready", "/v1/capabilities"):
            return 200, dict(backend="fake", gpu=False, physical_ready=False, modes=["mock"],
                             robot_models=["legacy_gantry"], tools=["mock_tweezers"], model_hashes=[])
        if method == "POST" and path == "/v1/grasp/jobs":
            return self.submit(GraspRequest.model_validate_json(body))
        match = re.fullmatch(r"/v1/(jobs|plans)/([a-f0-9]{32})(/cancel)?", path)
        if match:
            kind, key, cancel = match.groups()
            with self.lock:
                if kind == "plans" and method == "GET" and not cancel and key in self.plans:
                    return 200, self.plans[key]
                if kind == "jobs" and key in self.jobs:
                    job = self.jobs[key]
                    if method == "POST" and cancel:
                        if job.status in ("queued", "running"):
                            self.events[key].set()
                            self.jobs[key] = job.model_copy(update={"status": "cancelled"})
                        return 200, self.jobs[key].model_dump()
                    if method == "GET" and not cancel:
                        return 200, job.model_dump()
        return 404, {"error": "not_found"}


class Handler(BaseHTTPRequestHandler):
    timeout = 2

    def log_message(self, *args):
        # Avoid logging untrusted URLs, headers and request bodies.
        return

    def do_GET(self):
        try:
            if not hmac.compare_digest(self.headers.get("Authorization", ""), "Bearer " + self.server.token):
                code, data = 401, {"error": "unauthorized"}
            else:
                length = int(self.headers.get("Content-Length", 0))
                if not 0 <= length <= 131072 or self.headers.get("Transfer-Encoding"):
                    code, data = 413, {"error": "invalid_size"}
                else:
                    code, data = self.server.route(self.command, self.path, self.rfile.read(length))
        except (ValueError, TypeError, TimeoutError):
            code, data = 422, {"error": "invalid_request"}
        raw = json.dumps(data, allow_nan=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        try:
            self.wfile.write(raw)
        except ConnectionError:
            self.close_connection = True

    do_POST = do_GET


if __name__ == "__main__":
    with Server(("127.0.0.1", 8765), os.environ["PLANNING_TOKEN"]) as server:
        server.serve_forever()
