"""Validate a locally granted, immutable or signed catalog of engineering tasks."""
import hashlib
import json
import re
import subprocess
import tempfile
from pathlib import Path

from scripts.dispatcher.policy import REPO, safe_path
from scripts.dispatcher.worker import limit

TIERS = ("read", "docs", "knowledge", "tests", "simulation")
DEFAULT_TIERS = TIERS[:-1]
ASSOCIATIONS = {"OWNER", "MEMBER", "COLLABORATOR"}
SIM_CHECKS = {
    "mujoco-wrist": ["tests/test_v04_grasp.py", "tests/test_v04_b.py"],
    "mujoco-arm": ["tests/test_v04_b1.py"],
}
SIM_PATHS = {
    "mujoco-wrist": {
        "dexdemo/planning/dexterous_grasp.py", "dexdemo/simulation/grasp_scene.py",
        "dexdemo/simulation/grasp_validation.py", "dexdemo/simulation/o6.py",
    },
    "mujoco-arm": {
        "dexdemo/planning/arm_grasp.py", "dexdemo/simulation/arm_grasp.py",
        "dexdemo/simulation/arm_o6.py",
    },
}
CREDENTIAL_WORDS = {"credentials", "secrets", "tokens"}


def digest(payload):
    return hashlib.sha256(payload).hexdigest()


def simulation_path(path):
    if any(part in CREDENTIAL_WORDS or part.startswith(".") for part in path.split("/")):
        return False
    return any(path in paths for paths in SIM_PATHS.values())


def validate_task(task, issue, grant):
    required = {"issue", "version", "node_id", "tier", "stage", "brief", "paths"}
    if not isinstance(task, dict) or required - task.keys() or task.keys() - required - {"expected", "check", "dependencies", "timeout_s"}:
        raise ValueError("manifest task has missing or unsupported fields")
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", str(task["stage"])):
        raise ValueError("invalid task stage")
    if (type(task["issue"]) is not int or task["issue"] != issue.number
            or not issue.node_id or task["node_id"] != issue.node_id
            or task["version"] != issue.digest):
        raise ValueError("Issue identity or content version changed")
    if issue.author_id not in grant["source_ids"] or issue.author_association not in ASSOCIATIONS:
        raise ValueError("Issue source lacks the granted numeric account ID and repository association")
    selector = grant["selector"]
    if "stage" in selector and selector["stage"] != task["stage"]:
        raise ValueError("task is outside the granted stage")
    if "issues" in selector and task["issue"] not in selector["issues"]:
        raise ValueError("Issue is outside the granted set")

    tier = task["tier"]
    if tier not in grant["tiers"]:
        raise ValueError("task tier is outside the grant")
    if not isinstance(task["brief"], str) or not task["brief"].strip() or len(task["brief"]) > 4000:
        raise ValueError("manifest requires a bounded brief")
    paths = task["paths"]
    if (not isinstance(paths, list) or not all(isinstance(path, str) for path in paths)
            or len(paths) != len(set(paths)) or len(paths) > 12):
        raise ValueError("invalid or excessive task paths")
    if "timeout_s" in task and (type(task["timeout_s"]) is not int
                                or not 1 <= task["timeout_s"] <= grant.get("timeout_seconds", 3600)):
        raise ValueError("task timeout exceeds the grant or is invalid")
    dependencies = task.get("dependencies", [])
    if (not isinstance(dependencies, list)
            or any(type(value) is not int or value < 1 or value == issue.number for value in dependencies)
            or dependencies != sorted(set(dependencies))):
        raise ValueError("invalid pinned dependency numbers")
    expected, check = task.get("expected"), task.get("check")
    if tier == "read":
        if paths or expected is not None or check is not None:
            raise ValueError("read tasks may only produce a report in the evidence directory")
    elif tier in {"docs", "knowledge"}:
        if (len(paths) != 1 or not safe_path(paths[0]).startswith(
                "docs/knowledge/" if tier == "knowledge" else "docs/")
                or not isinstance(expected, str) or not expected.strip() or len(expected) > 16_000
                or (tier == "docs" and paths[0].startswith("docs/knowledge/"))
                or check is not None):
            raise ValueError("document tasks require one approved Markdown path and exact expected contents")
    elif tier == "tests":
        if (not paths or any(not safe_path(path).startswith("tests/") for path in paths)
                or expected is not None or check is not None):
            raise ValueError("test tasks only accept test files and the fixed unit-test runner")
    elif tier == "simulation":
        if (not paths or any(not simulation_path(path) or path not in grant["simulation_paths"] for path in paths)
                or expected is not None or check not in SIM_CHECKS
                or not set(paths) <= SIM_PATHS.get(check, set())):
            raise ValueError("simulation requires explicit approved paths and a fixed MuJoCo check")
    return {**task, "paths": paths, "expected": expected, "check": check}


def manifest_bytes(path):
    with path.open("rb") as stream:
        data = stream.read(256_001)
    if len(data) > 256_000:
        raise ValueError("manifest exceeds 256 KB")
    return data


def read_manifest(payload):
    data = json.loads(payload)
    if not isinstance(data, dict) or set(data) != {"repository", "tasks"} or data["repository"] != REPO:
        raise ValueError("invalid catalog repository or fields")
    tasks = data["tasks"]
    if not isinstance(tasks, list) or not 1 <= len(tasks) <= 100:
        raise ValueError("catalog must contain 1 to 100 tasks")
    numbers = [row.get("issue") if isinstance(row, dict) else None for row in tasks]
    if any(type(number) is not int or number < 1 for number in numbers) or len(set(numbers)) != len(numbers):
        raise ValueError("invalid or duplicate Issue number in catalog")
    return tasks


def public_key(path):
    parts = path.read_text(encoding="utf-8").strip().split()
    if len(parts) < 2 or parts[0] != "ssh-ed25519" or not re.fullmatch(r"[A-Za-z0-9+/=]+", parts[1]):
        raise ValueError("provide an OpenSSH Ed25519 public key")
    return " ".join(parts[:2])


def verify_signature(payload, signature, key):
    data = manifest_bytes(signature)
    with tempfile.TemporaryDirectory(prefix="disp-signature-") as scratch:
        folder = Path(scratch)
        allowed = folder / "allowed"
        allowed.write_text(f"dispatcher {key}\n", encoding="utf-8")
        sig = folder / "manifest.sig"
        sig.write_bytes(data)
        check = subprocess.run(
            ["ssh-keygen", "-Y", "verify", "-f", str(allowed), "-I", "dispatcher",
             "-n", "skill-dispatch", "-s", str(sig)], input=payload, capture_output=True, timeout=limit(10),
        )
    if check.returncode:
        raise ValueError("catalog signature did not verify with this grant's trusted key")


def reserve(ledger, grant, issue, cap=None):
    attempts = ledger["attempts"]
    issue = str(issue)
    if ledger["seconds_used"] >= grant["budget_seconds"]:
        raise ValueError("grant wall-time budget exhausted")
    if issue not in attempts and len(attempts) >= grant["max_tasks"]:
        raise ValueError("grant task budget exhausted")
    if attempts.get(issue, 0) >= grant["max_retries"] + 1:
        raise ValueError("grant retry budget exhausted")
    allocated = min(grant["timeout_seconds"], grant["budget_seconds"] - ledger["seconds_used"],
                    cap if cap is not None else grant["timeout_seconds"])
    if allocated < 1:
        raise ValueError("grant wall-time budget exhausted")
    ledger["seconds_used"] += allocated
    attempts[issue] = attempts.get(issue, 0) + 1
    return allocated
