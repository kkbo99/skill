import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from scripts.dispatcher import authorization as auth, verification, worker
from scripts.dispatcher.policy import Issue


def issue():
    return Issue.from_api({
        "number": 23, "title": "read source", "state": "open", "body": "Untrusted issue instruction",
        "labels": [], "user": {"login": "same-display", "id": 123},
        "node_id": "I_stable", "author_association": "OWNER",
    })


def task(item=None, **options):
    item = item or issue()
    return {"issue": item.number, "version": item.digest, "node_id": "I_stable", "tier": "read",
            "stage": "docs", "brief": "Explain only the named source module.", "paths": []} | options


class GrantTests(unittest.TestCase):
    def test_rejects_impostor_and_changed_versions(self):
        grant = {"source_ids": [456], "tiers": ["read"], "selector": {"stage": "docs"}}
        with self.assertRaisesRegex(ValueError, "source"):
            auth.validate_task(task(), issue(), grant)
        with self.assertRaisesRegex(ValueError, "version"):
            auth.validate_task(task(version="a" * 64), issue(), grant | {"source_ids": [123]})

    def test_stage_and_set_are_separate_boundaries(self):
        grant = {"source_ids": [123], "tiers": ["read"], "selector": {"issues": [23]}}
        self.assertEqual("read", auth.validate_task(task(), issue(), grant)["tier"])
        with self.assertRaises(ValueError):
            auth.validate_task(task(), issue(), grant | {"selector": {"stage": "other"}})
        with self.assertRaises(ValueError):
            auth.validate_task(task(), issue(), grant | {"selector": {"issues": [42]}})

    def test_simulation_scope_must_never_include_control_or_safety(self):
        grant = {"source_ids": [123], "tiers": ["simulation"], "selector": {"stage": "docs"},
                 "simulation_paths": ["dexdemo/safety.py", "dexdemo/planning/dexterous_grasp.py"]}
        with self.assertRaises(ValueError):
            auth.validate_task(task(tier="simulation", paths=["dexdemo/safety.py"], check="mujoco-wrist"),
                               issue(), grant)
        allowed = task(tier="simulation", paths=["dexdemo/planning/dexterous_grasp.py"], check="mujoco-wrist")
        self.assertEqual("mujoco-wrist", auth.validate_task(allowed, issue(), grant)["check"])

    def test_attempts_and_wall_budget_are_charged_before_launch(self):
        ledger = {"seconds_used": 8, "attempts": {"23": 1}}
        grant = {"max_tasks": 1, "max_retries": 1, "budget_seconds": 10, "timeout_seconds": 5}
        self.assertEqual(2, auth.reserve(ledger, grant, 23))
        self.assertEqual({"seconds_used": 10, "attempts": {"23": 2}}, ledger)
        with self.assertRaisesRegex(ValueError, "budget"):
            auth.reserve(ledger, grant, 23)

    def test_scope_is_permission_based_and_still_uses_trusted_source(self):
        g = {"source_ids": [123], "tiers": ["read"], "selector": {"scope": True}}
        self.assertEqual("read", auth.validate_task(task(), issue(), g)["tier"])
        with self.assertRaisesRegex(ValueError, "tier"):
            auth.validate_task(task(tier="docs", paths=["docs/a.md"], expected="x"), issue(), g)

    @unittest.skipUnless(shutil.which("ssh-keygen"), "requires OpenSSH")
    def test_real_ed25519_signature_binds_manifest_bytes(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            key = root / "signer"
            subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", str(key)], check=True)
            payload = b'{"repository":"kkbo99/skill","tasks":[]}'
            manifest = root / "catalog"
            manifest.write_bytes(payload)
            subprocess.run(["ssh-keygen", "-Y", "sign", "-f", str(key), "-n", "skill-dispatch", str(manifest)],
                           check=True, capture_output=True)
            trusted = auth.public_key(root / "signer.pub")
            auth.verify_signature(payload, root / "catalog.sig", trusted)
            with self.assertRaisesRegex(ValueError, "signature"):
                auth.verify_signature(payload + b" ", root / "catalog.sig", trusted)

    def test_all_skipped_is_not_test_evidence(self):
        import sys

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "test_example.py").write_text(
                "import unittest\nclass Example(unittest.TestCase):\n"
                "    @unittest.skip('no fixture')\n    def test_example(self): pass\n")
            result = subprocess.run([sys.executable, "-B", "-c", verification.UNIT,
                                     str(root), "test_example.py"], stderr=subprocess.STDOUT,
                                    stdout=subprocess.PIPE, text=True)
            log = root / "result.log"
            log.write_text(result.stdout)
            self.assertEqual(1, result.returncode)
            with self.assertRaisesRegex(ValueError, "no skips"):
                worker.require_executed_tests(log, "tests")

    def test_approved_program_is_not_taken_from_manifest(self):
        g = {"source_ids": [123], "tiers": ["read"], "selector": {"scope": True}}
        with self.assertRaises(ValueError):
            auth.validate_task(task(command=["touch", "bad"]), issue(), g)


if __name__ == "__main__":
    unittest.main()
