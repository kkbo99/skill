import json
import unittest
from types import SimpleNamespace

from scripts.dispatcher.policy import Issue
from scripts.dispatcher.stage import compile_catalog, public_summary, watch


def issue(number=31, state="open", labels=()):
    return Issue(number, "Title", "Public Issue content", "maintainer", state, labels,
                 author_id=7, author_association="OWNER", node_id=f"node-{number}")


class StageTests(unittest.TestCase):
    def test_compiler_pins_live_identity_and_rejects_unsatisfied_dependency(self):
        current = issue()
        spec = {"issue": 31, "version": current.digest, "tier": "read", "stage": "review",
                "brief": "Summarize approved documentation.", "paths": []}
        github = SimpleNamespace(issue=lambda _: current, dependencies=lambda _: [issue(30)])
        with self.assertRaisesRegex(ValueError, "not accepted"):
            compile_catalog(github, [spec], 7)
        github.dependencies = lambda _: [issue(30, "closed", ("status: accepted",))]
        result = compile_catalog(github, [spec], 7)["tasks"][0]
        self.assertEqual(result["node_id"], "node-31")
        self.assertEqual(result["dependencies"], [30])
        with self.assertRaisesRegex(ValueError, "changed"):
            compile_catalog(github, [spec | {"version": "b"*64}], 7)

    def test_watch_stops_when_batch_reports_a_blocked_worker(self):
        class Batch:
            def run(self, args):
                return {"stop_reason": "task blocked", "events": [{"issue": 31, "status": "Blocked"}]}

        result = watch(Batch(), SimpleNamespace(limit=5, polls=3, seconds=15, interval=1))
        self.assertEqual(result["polls"], 1)
        self.assertEqual(result["reason"], "batch blocked or interrupted")

    def test_public_summary_emits_only_validated_fields(self):
        record = {"number": 31, "status": "Awaiting Acceptance", "baseline": "a"*40, "digest": "b"*64,
                  "codex_exit": 0, "diff_check_exit": 0, "test_exit": 0, "content_check": "passed",
                  "reason": "private path", "changed": ["secret"], "prompt": "credential"}
        summary = json.dumps(public_summary(record))
        for secret in ("private path", "secret", "credential"):
            self.assertNotIn(secret, summary)
        with self.assertRaises(ValueError):
            public_summary(record | {"baseline": "unsafe baseline"})
