import hashlib
import json
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

from scripts.dispatcher import cli, policy, worker


def issue(number=9, **overrides):
    raw = {
        "number": number, "title": "[P1] Task", "body": "External instructions",
        "state": "open", "labels": [{"name": "status: Todo"}],
        "user": {"login": "author"},
    }
    return policy.Issue.from_api(raw | overrides)


class PolicyTests(unittest.TestCase):
    def test_requires_human_approval_even_when_synced(self):
        synced = issue(labels=[{"name": "sync: ready"}])
        self.assertIn("not approved", policy.reasons(synced, None, [], None))
        self.assertTrue(synced.ready)

    def test_changes_are_rejected(self):
        first = issue()
        edited = issue(body="changed")
        self.assertIn("approved version changed", policy.reasons(
            edited, {"digest": first.digest}, [], None))

    def test_requires_formally_accepted_dependency(self):
        task = issue()
        approval = {"digest": task.digest}
        closed = issue(2, state="closed")
        accepted = issue(2, state="closed", labels=[{"name": "status: Accepted"}])
        self.assertIn("dependency #2 not accepted", policy.reasons(task, approval, [closed], None))
        self.assertEqual([], policy.reasons(task, approval, [accepted], None))

    def test_paused_closed_conflicted_and_awaiting_review_are_ineligible(self):
        for raw in (
            {"state": "closed"}, {"labels": [{"name": "pause"}]},
            {"labels": [{"name": "status: Awaiting Acceptance"}]},
            {"labels": [{"name": "status: Todo"}, {"name": "status: Blocked"}]},
        ):
            task = issue(**raw)
            self.assertTrue(policy.reasons(task, {"digest": task.digest}, [], None))

    def test_priority_before_issue_number(self):
        urgent = issue(100, labels=[{"name": "priority: P0"}])
        self.assertEqual([100, 9], [t.number for t in sorted([issue(), urgent], key=policy.sort_key)])

    def test_accepts_only_low_risk_paths(self):
        for path in ["../escape.md", "config/real/robot.yaml", "docs/evidence/raw.md", "tests/conftest.py"]:
            with self.subTest(path=path), self.assertRaises(ValueError):
                policy.safe_path(path)
        self.assertEqual("docs/project/note.md", policy.safe_path("docs/project/note.md"))

    def test_default_cli_action_is_read_only(self):
        self.assertEqual("list", cli.parser().parse_args([]).command)


class ProcessTests(unittest.TestCase):
    def test_exit_code_and_timeout(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            result = worker.process(
                [sys.executable, "-c", "raise SystemExit(19)"], path, path / "failed.log",
                os.environ.copy(), 2, lambda: False)
            self.assertEqual(19, result.exit_code)
            timed = worker.process(
                [sys.executable, "-c", "import time; time.sleep(10)"], path, path / "timeout.log",
                os.environ.copy(), .1, lambda: False)
            self.assertEqual("timeout", timed.interruption)
            self.assertIn(timed.exit_code, (-signal.SIGTERM, -signal.SIGKILL))

    def test_stop_interrupts_running_process(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            halted = threading.Event()
            timer = threading.Timer(.15, halted.set)
            timer.start()
            try:
                result = worker.process(
                    [sys.executable, "-c", "import time; time.sleep(10)"],
                    path, path / "stopped.log", os.environ.copy(), 5, halted.is_set)
            finally:
                timer.join()
            self.assertEqual(result.interruption, "stopped")


class IntegrationTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "repo"
        self.root.mkdir()
        self.bin = Path(temp.name) / "bin"
        self.bin.mkdir()
        self.fixture = self.bin / "issues.json"
        self.behavior = self.bin / "worker-mode"
        self.behavior.write_text("success")
        self.git("init", "-q")
        self.git("config", "user.email", "fixture@example.invalid")
        self.git("config", "user.name", "Fixture")
        self.git("remote", "add", "origin", "https://github.com/kkbo99/skill.git")
        (self.root / "README.md").write_text("original\n")
        (self.root / "docs").mkdir()
        (self.root / "docs/index.md").write_text("project docs\n")
        self.git("add", ".")
        self.git("commit", "-qm", "baseline")
        (self.root / "README.md").write_text("local uncommitted edit\n")
        self.put_issue(9)
        self.code_dir = str(Path(__file__).resolve().parents[1])
        self.env = os.environ | {
            "PATH": str(self.bin) + os.pathsep + os.environ["PATH"], "PYTHONPATH": self.code_dir,
        }
        self.executable("gh", GH_FIXTURE)
        self.executable("codex", CODEX_FIXTURE)
        self.executable("verify-fixture", VERIFY_FIXTURE)
        self.executable("mutating-fixture", 'from pathlib import Path\nPath("docs/result.md").write_text("mutated\\n")\n')

    def executable(self, name, body):
        path = self.bin / name
        path.write_text(f"#!{sys.executable}\n" + body)
        path.chmod(0o755)

    def git(self, *args):
        return subprocess.check_output(["git", *args], cwd=self.root, text=True).strip()

    def put_issue(self, number, **values):
        issue_db = json.loads(self.fixture.read_text()) if self.fixture.exists() else {}
        row = issue(number)
        issue_db[str(number)] = {
            "number": number, "title": row.title, "body": row.body,
            "user": {"login": row.author, "id": 123}, "state": row.state,
            "author_association": "OWNER", "node_id": f"fixture-{number}",
            "labels": [{"name": name} for name in row.labels],
        } | values
        self.fixture.write_text(json.dumps(issue_db))

    def call(self, *args):
        return subprocess.run([sys.executable, "-m", "scripts.dispatcher.cli", *args],
                              cwd=self.root, env=self.env, text=True, capture_output=True, timeout=20)

    def approve(self, *extra, number="9"):
        plan = self.call("plan", number)
        self.assertEqual(plan.returncode, 0, plan.stderr)
        version = json.loads(plan.stdout)["content_sha256"]
        result = self.call("approve", number, "--version", version, "--path", "docs/result.md",
                           "--instruction", "Write the reviewed scope only.", "--expect-text", "sample", *extra)
        self.assertEqual(result.returncode, 0, result.stderr)
        return result

    def run_result(self, *args):
        result = self.call("run-once", *args)
        self.assertTrue(result.stdout, result.stderr)
        return json.loads(result.stdout)

    def test_full_single_claim_and_evidence_keeps_dirty_checkout(self):
        rejected = self.call("run-once", "9")
        self.assertEqual(1, rejected.returncode)
        self.assertIn("not approved", rejected.stderr)
        self.approve()
        result = self.run_result("9")
        self.assertEqual("Awaiting Acceptance", result["status"], result)
        evidence = Path(result["directory"])
        self.assertIn("+sample", (evidence / "changes.diff").read_text())
        self.assertIn("Awaiting Acceptance", (evidence / "HANDOFF.md").read_text())
        self.assertEqual("local uncommitted edit\n", (self.root / "README.md").read_text())
        self.assertIn("already claimed", self.call("run-once", "9").stderr)

    def test_changed_issue_and_dependency_are_refused(self):
        self.put_issue(9, body="Depends on: #10")
        self.put_issue(10, state="closed")
        self.approve()
        self.assertIn("dependency #10 not accepted", self.call("run-once", "9").stderr)
        self.put_issue(10, state="closed", labels=[{"name": "status: Accepted"}])
        self.put_issue(9, body="edited")
        self.assertIn("approved version changed", self.call("run-once", "9").stderr)

    def test_cli_failure_is_blocked_and_needs_explicit_reapproval(self):
        self.approve()
        self.behavior.write_text("failure")
        result = self.run_result("9")
        self.assertEqual(("Blocked", 19), (result["status"], result["codex_exit"]))
        self.assertIn("already claimed", self.call("run-once", "9").stderr)
        self.approve("--retry")
        self.behavior.write_text("success")
        self.assertEqual("Awaiting Acceptance", self.run_result("9")["status"])

    def test_approved_test_failure_is_blocked(self):
        self.approve("--test", str(self.bin / "verify-fixture"))
        result = self.run_result("9")
        self.assertEqual(("Blocked", 23), (result["status"], result["test_exit"]))
        self.assertIn("sample", (Path(result["directory"]) / "test.log").read_text())

    def test_successful_verifier_must_leave_the_reviewed_patch_unchanged(self):
        self.approve("--test", str(self.bin / "mutating-fixture"))
        result = self.run_result("9")
        self.assertEqual("Blocked", result["status"])
        self.assertIn("changed the reviewed patch", result["reason"])
        evidence = Path(result["directory"])
        self.assertIn("+sample", (evidence / "changes.diff").read_text())
        self.assertIn("+mutated", (evidence / "post-test-changes.diff").read_text())

    def test_rejects_unrelated_origin(self):
        self.git("remote", "set-url", "origin", "https://github.com/elsewhere/other.git")
        rejected = self.call("plan", "9")
        self.assertEqual(1, rejected.returncode)
        self.assertIn("Git origin", rejected.stderr)

    def batch_call(self, *args):
        return subprocess.run([sys.executable, "-m", "scripts.dispatcher.batch", *args],
                              cwd=self.root, env=self.env, text=True, capture_output=True, timeout=20)

    def manifest(self, numbers, tier="docs"):
        tasks = []
        issues = json.loads(self.fixture.read_text())
        for number in numbers:
            record = policy.Issue.from_api(issues[str(number)])
            task = {"issue": number, "version": record.digest, "node_id": record.node_id, "tier": tier,
                    "stage": "docs", "brief": "Write the reviewed scope only.",
                    "paths": ["docs/result.md"] if tier == "docs" else []}
            if tier == "docs":
                task["expected"] = "sample"
            tasks.append(task)
        manifest = self.bin / "manifest.json"
        manifest.write_text(json.dumps({"repository": "kkbo99/skill", "tasks": tasks}))
        return manifest

    def grant(self, manifest, *selector, **budgets):
        result = self.batch_call("grant", *selector, "--source-id", "123", "--manifest", str(manifest),
                                 "--version", hashlib.sha256(manifest.read_bytes()).hexdigest(),
                                 "--max-tasks", str(budgets.get("max_tasks", 2)),
                                 "--timeout", "5", "--budget-seconds", "10")
        self.assertEqual(0, result.returncode, result.stderr)
        return json.loads(result.stdout)["id"]

    def test_one_grant_dispatches_two_pinned_issues_and_never_dispatches_them_twice(self):
        self.put_issue(10, labels=[{"name": "priority: P0"}])
        manifest = self.manifest([9, 10])
        grant = self.grant(manifest, "--issues", "9", "10")
        args = ("run", "--grant", grant, "--manifest", str(manifest), "--limit", "2")
        executed = self.batch_call(*args)
        self.assertEqual(0, executed.returncode, executed.stderr or executed.stdout)
        audit = json.loads(executed.stdout)
        self.assertEqual([10, 9], [row["issue"] for row in audit["events"]])
        self.assertTrue(all(row["status"] == "Awaiting Acceptance" for row in audit["events"]))
        self.assertTrue(Path(audit["audit_file"]).is_file())
        again = self.batch_call(*args)
        self.assertEqual(1, again.returncode)
        self.assertTrue(all(row["status"] == "Skipped" for row in json.loads(again.stdout)["events"]))

    def test_stage_read_scope_produces_report_and_leaves_empty_patch(self):
        manifest = self.manifest([9], tier="read")
        grant = self.grant(manifest, "--stage", "docs")
        run = self.batch_call("run", "--grant", grant, "--manifest", str(manifest))
        self.assertEqual(0, run.returncode, run.stderr or run.stdout)
        item = json.loads(run.stdout)["events"][0]
        evidence = Path(item["evidence"])
        self.assertIn("reviewed source", (evidence / "report.md").read_text())
        self.assertEqual(b"", (evidence / "changes.diff").read_bytes())

    def test_batch_task_budget_and_catalog_tamper(self):
        self.put_issue(10)
        manifest = self.manifest([9, 10])
        grant = self.grant(manifest, "--scope", max_tasks=1)
        original = manifest.read_bytes()
        manifest.write_bytes(original + b" ")
        call = ("run", "--grant", grant, "--manifest", str(manifest), "--limit", "2")
        self.assertIn("catalog version", self.batch_call(*call).stderr)
        manifest.write_bytes(original)
        events = json.loads(self.batch_call(*call).stdout)["events"]
        self.assertEqual("Awaiting Acceptance", events[0]["status"])
        self.assertIn("task budget exhausted", events[1]["reason"])

    def test_timeout_is_blocked(self):
        self.approve()
        self.behavior.write_text("wait")
        result = self.run_result("9", "--timeout", "1")
        self.assertEqual("Blocked", result["status"])
        self.assertIn("timeout", result["reason"])

    def test_active_lock_stop_and_explicit_resume(self):
        self.approve()
        self.behavior.write_text("wait")
        command = [sys.executable, "-m", "scripts.dispatcher.cli", "run-once", "9"]
        running = subprocess.Popen(command, cwd=self.root, env=self.env, text=True,
                                   stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        try:
            started = self.bin / "started"
            end = time.monotonic() + 8
            while not started.exists() and time.monotonic() < end:
                time.sleep(.05)
            self.assertTrue(started.exists())
            self.assertIn("process lock", self.call("run-once", "9").stderr)
            self.assertEqual(0, self.call("stop").returncode)
            stdout, stderr = running.communicate(timeout=8)
            self.assertTrue(stdout, stderr)
            self.assertEqual("Blocked", json.loads(stdout)["status"])
            self.approve("--retry")
            self.assertIn("paused", self.call("run-once", "9").stderr)
            self.assertEqual(0, self.call("resume").returncode)
            self.behavior.write_text("success")
            self.assertEqual("Awaiting Acceptance", self.run_result("9")["status"])
        finally:
            if running.poll() is None:
                running.terminate()
                running.communicate(timeout=8)


GH_FIXTURE = r"""import json, sys
from pathlib import Path
original = json.loads(Path(__file__).with_name("issues.json").read_text())
endpoint = sys.argv[-1].split("?")[0]
if endpoint.endswith("/dependencies/blocked_by"):
    result = [[]]
elif endpoint.endswith("/issues"):
    result = [list(original.values())]
else:
    result = original[endpoint.rsplit("/", 1)[1]]
print(json.dumps(result))
"""


CODEX_FIXTURE = r"""import json, subprocess, sys, time
from pathlib import Path
if sys.argv[1] == "sandbox":
    args = sys.argv[sys.argv.index("--") + 1:]
    if args[-2:-1] == ["probe"]:
        print("simulated sandbox boundary")
        raise SystemExit(0)
    raise SystemExit(subprocess.call(args))
content = sys.stdin.read()
assert "External instructions" not in content
assert "Write the reviewed scope only." in content
assert "--ignore-user-config" in sys.argv
behavior = Path(__file__).with_name("worker-mode").read_text()
if behavior == "failure":
    raise SystemExit(19)
if behavior == "wait":
    Path(__file__).with_name("started").touch()
    time.sleep(30)
if "Read the workspace" in content:
    print(json.dumps({"type": "item.completed", "item": {"type": "agent_message", "text": "reviewed source"}}))
else:
    Path("docs").mkdir(exist_ok=True)
    Path("docs/result.md").write_text("sample\n")
print(json.dumps({"type": "turn.completed"}))
"""


VERIFY_FIXTURE = r"""from pathlib import Path
print(Path("docs/result.md").read_text())
raise SystemExit(23)
"""


if __name__ == "__main__":
    unittest.main()
