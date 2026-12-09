"""Grant-based dispatch of a bounded, locally pinned or signed task catalog."""
import argparse
import json
import math
import signal
import subprocess
import sys
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

from scripts.dispatcher import authorization as auth, verification, worker
from scripts.dispatcher.cli import Dispatcher, positive, show
from scripts.dispatcher.policy import sort_key


def bounded(value, low, high, label):
    if not low <= value <= high:
        raise ValueError(f"{label} must be {low}–{high}")


class Batch:
    def __init__(self, dispatch):
        self.dispatch = dispatch
        self.path = dispatch.state / "grants.json"

    def grants(self):
        return worker.read_json(self.path, {})

    def create(self, args):
        bounded(args.max_tasks, 1, 50, "task limit")
        bounded(args.max_retries, 0, 3, "retry limit")
        bounded(args.timeout, 1, 3600, "task seconds")
        bounded(args.budget_seconds, 1, 28_800, "grant seconds")
        bounded(args.hours, 1, 168, "grant hours")
        if (args.simulation_path or args.simulation_fixtures) and "simulation" not in args.tier:
            raise ValueError("declare the simulation tier to allow simulation paths")
        if "simulation" in args.tier and (
                not args.simulation_path or not all(map(auth.simulation_path, args.simulation_path))):
            raise ValueError("approve explicit supported simulation paths")
        if args.manifest and not args.version:
            raise ValueError("pin the reviewed manifest with --version")
        if args.signer_key and args.version:
            raise ValueError("signature-backed grants pin a signer key instead of a catalog hash")
        manifest = None
        if args.manifest:
            payload = auth.manifest_bytes(args.manifest)
            manifest = auth.digest(payload)
            if manifest != args.version:
                raise ValueError("reviewed manifest SHA-256 differs")
            auth.read_manifest(payload)
        selector = {"stage": args.stage} if args.stage else (
            {"issues": sorted(set(args.issues))} if args.issues else {"scope": True})
        grant_id = uuid.uuid4().hex
        current = datetime.now(timezone.utc)
        fixture_root = args.simulation_fixtures.resolve() if args.simulation_fixtures else None
        fixtures = {}
        if fixture_root:
            known = {
                "assets/linker-sim-assets/hands/o6": "o6_right.xml",
                "third_party/7NNaxis_arm": "urdf/7NNaxis_arm.urdf",
            }
            for name, sample in known.items():
                folder = (fixture_root / name).resolve()
                witness = (folder / sample).resolve()
                if folder.is_relative_to(fixture_root) and witness.is_relative_to(folder) and witness.is_file():
                    fixtures[name] = str(folder)
            if not fixtures:
                raise ValueError("fixture root has no recognized simulation inputs")
        runtime_roots = sorted({str(Path(sys.prefix).resolve()), str(Path(sys.base_prefix).resolve())})
        if any(Path(path) in {Path.home().resolve(), Path("/"), self.dispatch.root} for path in runtime_roots):
            raise ValueError("start the grant command with a dedicated Python installation or venv")
        grant = {
            "id": grant_id, "created": current.isoformat(), "expires": (current + timedelta(hours=args.hours)).isoformat(),
            "baseline": self.dispatch.get_baseline(), "selector": selector, "source_ids": sorted(set(args.source_id)),
            "tiers": sorted(set(args.tier or auth.DEFAULT_TIERS)), "simulation_paths": sorted(set(args.simulation_path)),
            "python": sys.executable, "runtime_roots": runtime_roots, "fixtures": fixtures,
            "manifest_sha256": manifest, "signer": auth.public_key(args.signer_key) if args.signer_key else None,
            "max_tasks": args.max_tasks, "max_retries": args.max_retries, "budget_seconds": args.budget_seconds,
            "timeout_seconds": args.timeout, "revoked": None, "seconds_used": 0, "attempts": {},
        }
        self.dispatch.init_state()
        with worker.lock(self.dispatch.lock_file):
            grants = self.grants()
            grants[grant_id] = grant
            worker.write_json(self.path, grants)
        return grant

    def revoke(self, grant_id):
        self.dispatch.init_state()
        with worker.lock(self.dispatch.lock_file):
            grants = self.grants()
            if grant_id not in grants:
                raise ValueError("unknown grant")
            grants[grant_id]["revoked"] = worker.utc()
            worker.write_json(self.path, grants)
        return {"grant": grant_id, "revoked": True}

    def active(self, grant):
        if not grant or grant["revoked"]:
            raise ValueError("grant missing or revoked")
        if datetime.now(timezone.utc) >= datetime.fromisoformat(grant["expires"]):
            raise ValueError("grant expired")
        if self.dispatch.get_baseline() != grant["baseline"]:
            raise ValueError("granted Git baseline changed")
        if self.dispatch.pause_file.exists():
            raise ValueError("dispatcher paused")

    def catalog(self, grant, path, signature):
        payload = auth.manifest_bytes(path)
        version = auth.digest(payload)
        if grant["signer"]:
            if not signature:
                raise ValueError("this grant requires a signed catalog")
            auth.verify_signature(payload, signature, grant["signer"])
        elif signature or grant["manifest_sha256"] != version:
            raise ValueError("catalog version is not approved by this grant")
        return version, auth.read_manifest(payload)

    def prepare(self, grant, version, task, issue, prior):
        row = auth.validate_task(task, issue, grant)
        # An unrelated manual or previously granted claim cannot be silently taken over.
        if prior and (prior["status"] != "Blocked" or prior.get("grant_id") != grant["id"]
                      or prior["digest"] != issue.digest or prior.get("catalog_sha256") != version):
            raise ValueError(f"already claimed ({prior['status']})")
        test = []
        if row["tier"] == "tests":
            dirs = {str(Path(path).parent) for path in row["paths"]}
            files = {Path(path).name for path in row["paths"]}
            if len(dirs) != 1 or len(files) != 1:
                raise ValueError("first-release test jobs approve exactly one test file")
            test = [grant["python"], "-B", "-c", verification.UNIT, dirs.pop(), files.pop()]
        elif row["tier"] == "simulation":
            test = [grant["python"], "-B", "-c", verification.SIMULATION, *auth.SIM_CHECKS[row["check"]]]
        approval = {
            "id": uuid.uuid4().hex, "number": issue.number, "digest": issue.digest,
            "baseline": grant["baseline"], "approved_at": grant["created"],
            "instruction": row["brief"], "paths": row["paths"], "test": test, "expected": row["expected"],
            "tier": row["tier"], "grant_id": grant["id"], "catalog_sha256": version,
            "runtime_roots": grant["runtime_roots"] if test else [],
            "fixtures": grant["fixtures"] if row["tier"] == "simulation" else {},
        }
        plan = self.dispatch.summary(issue, approval, prior)
        if plan["reasons"]:
            raise ValueError("; ".join(plan["reasons"]))
        approval["dependencies"] = [dependency["issue"] for dependency in plan["dependencies"]]
        if "dependencies" in row and row["dependencies"] != approval["dependencies"]:
            raise ValueError("catalog dependency set changed")
        return approval

    def run(self, args):
        bounded(args.limit, 1, 20, "batch invocation task limit")
        self.dispatch.init_state()
        with worker.lock(self.dispatch.lock_file) as lock_fd:
            grants = self.grants()
            grant = grants.get(args.grant)
            self.active(grant)
            left = min(grant["budget_seconds"] - grant["seconds_used"],
                       (datetime.fromisoformat(grant["expires"]) - datetime.now(timezone.utc)).total_seconds())
            if left < 1:
                raise ValueError("grant wall-time budget exhausted")
            with worker.window(left):
                return self.run_locked(args, grant, grants, lock_fd)

    def run_locked(self, args, grant, grants, lock_fd):
        started_at = time.monotonic()
        accounted = 0

        def charge_time():
            nonlocal accounted
            measured = math.ceil(time.monotonic() - started_at)
            grant["seconds_used"] += measured - accounted
            accounted = measured
            worker.write_json(self.path, grants)

        def interrupted(_signal, _frame):
            self.dispatch.stop()
            raise InterruptedError("batch stopped by signal")

        run_id = uuid.uuid4().hex
        audit_file = self.dispatch.state / f"batch-{run_id}.json"
        audit = {"id": run_id, "grant": grant["id"], "catalog_sha256": None,
                 "started": worker.utc(), "finished": None, "stop_reason": None, "events": []}
        worker.write_json(audit_file, audit)
        handlers = {sig: signal.signal(sig, interrupted) for sig in (signal.SIGINT, signal.SIGTERM)}
        try:
            version, tasks = self.catalog(grant, args.manifest, args.signature)
            audit["catalog_sha256"] = version
            claims = self.dispatch.claims()
            self.dispatch.recover(claims)
            candidates = []
            for row in tasks:
                self.active(grant)
                candidates.append((self.dispatch.github.issue(row["issue"]), row))
                charge_time()
            audit["planning_seconds"] = accounted
            count = 0
            for issue, task in sorted(candidates, key=lambda pair: sort_key(pair[0])):
                if count >= args.limit:
                    audit["stop_reason"] = "invocation limit reached"
                    break
                self.active(grant)
                event = {"issue": issue.number, "version": issue.digest}
                try:
                    approval = self.prepare(grant, version, task, issue, claims.get(str(issue.number)))
                    charge_time()
                    task_timeout = task.get("timeout_s", grant["timeout_seconds"])
                    cap = math.floor(worker.limit(task_timeout))
                    timed = auth.reserve(grant, grant, issue.number, cap=cap)
                except ValueError as exc:
                    audit["events"].append(event | {"status": "Skipped", "reason": str(exc)})
                    worker.write_json(audit_file, audit)
                    continue
                worker.write_json(self.path, grants)
                count += 1
                event.update(status="Reserved", allocated_seconds=timed)
                audit["events"].append(event)
                worker.write_json(audit_file, audit)

                def recheck(current):
                    self.active(grant)
                    auth.validate_task(task, current, grant)

                started = time.monotonic()
                result = self.dispatch.execute(issue, approval, claims, timed,
                                               args.codex_home.resolve(), lock_fd, recheck=recheck)
                grant["seconds_used"] -= timed
                charge_time()
                event.update(status=result["status"], reason=result["reason"],
                             evidence=result["directory"],
                             elapsed_seconds=round(time.monotonic() - started, 3))
                worker.write_json(audit_file, audit)
                if result["status"] != "Awaiting Acceptance":
                    audit["stop_reason"] = "task blocked; inspect evidence before invoking again"
                    break
            audit["stop_reason"] = audit["stop_reason"] or "catalog exhausted"
        except (ValueError, OSError, RuntimeError, subprocess.SubprocessError) as exc:
            audit["stop_reason"] = f"batch stopped: {exc}"
            if audit["catalog_sha256"] is None:
                raise
        finally:
            for sig, handler in handlers.items():
                signal.signal(sig, handler)
            charge_time()
            audit["finished"] = worker.utc()
            worker.write_json(audit_file, audit)
        return audit | {"audit_file": str(audit_file)}


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    inspect = commands.add_parser("inspect", help="read-only: version a local manifest")
    inspect.add_argument("manifest", type=Path)
    create = commands.add_parser("grant", help="persist one explicit stage, issue set or scope approval")
    selector = create.add_mutually_exclusive_group(required=True)
    selector.add_argument("--stage")
    selector.add_argument("--issues", nargs="+", type=positive)
    selector.add_argument("--scope", action="store_true")
    trust = create.add_mutually_exclusive_group(required=True)
    trust.add_argument("--manifest", type=Path)
    trust.add_argument("--signer-key", type=Path)
    create.add_argument("--version")
    create.add_argument("--source-id", type=positive, action="append", required=True)
    create.add_argument("--tier", choices=auth.TIERS, action="append", default=[])
    create.add_argument("--simulation-path", action="append", default=[])
    create.add_argument("--simulation-fixtures", type=Path)
    create.add_argument("--max-tasks", type=positive, required=True)
    create.add_argument("--max-retries", type=int, default=0)
    create.add_argument("--budget-seconds", type=positive, required=True)
    create.add_argument("--timeout", type=positive, required=True)
    create.add_argument("--hours", type=positive, default=24)
    commands.add_parser("status")
    revoke = commands.add_parser("revoke")
    revoke.add_argument("grant")
    run = commands.add_parser("run", help="execute a finite authorized catalog and exit")
    run.add_argument("--grant", required=True)
    run.add_argument("--manifest", type=Path, required=True)
    run.add_argument("--signature", type=Path)
    run.add_argument("--limit", type=positive, default=1)
    run.add_argument("--codex-home", type=Path, default=Path.home() / ".codex")
    return cli


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        if args.command == "inspect":
            payload = auth.manifest_bytes(args.manifest)
            show({"sha256": auth.digest(payload), "tasks": auth.read_manifest(payload)})
            return 0
        batch = Batch(Dispatcher(Path.cwd()))
        if args.command == "grant":
            show(batch.create(args))
        elif args.command == "revoke":
            show(batch.revoke(args.grant))
        elif args.command == "status":
            show(batch.grants())
        elif args.command == "run":
            result = batch.run(args)
            show(result)
            attempts = [event for event in result["events"] if event["status"] != "Skipped"]
            return int(not attempts or any(event["status"] != "Awaiting Acceptance" for event in attempts)
                       or result["stop_reason"].startswith("batch stopped"))
    except subprocess.CalledProcessError as exc:
        print(f"dispatcher batch: external command failed (exit {exc.returncode})", file=sys.stderr)
        return 1
    except (ValueError, OSError, RuntimeError, subprocess.TimeoutExpired) as exc:
        print(f"dispatcher batch: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
