"""Compile reviewed tasks, run bounded foreground polling, and summarize evidence."""
import argparse
import json
import re
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

from scripts.dispatcher import authorization as auth, worker
from scripts.dispatcher.batch import Batch, bounded
from scripts.dispatcher.cli import Dispatcher, Github, positive, show
from scripts.dispatcher.policy import REPO, reasons


def compile_catalog(github, specs, author_id):
    """Fetch identity only; task instructions and paths come from the reviewed input."""
    auth.read_manifest(json.dumps({"repository": REPO, "tasks": specs}))
    tasks = []
    for spec in specs:
        if {"dependencies", "node_id"} & spec.keys():
            raise ValueError("compiler supplies dependency and node bindings")
        issue = github.issue(spec["issue"])
        dependencies = github.dependencies(issue)
        task = spec | {"node_id": issue.node_id, "dependencies": sorted(dep.number for dep in dependencies)}
        policy = {"source_ids": [author_id], "selector": {"stage": spec.get("stage")},
                  "tiers": auth.TIERS, "simulation_paths": spec.get("paths", [])}
        auth.validate_task(task, issue, policy)
        blocked = reasons(issue, {"digest": task["version"]}, dependencies, None)
        if blocked:
            raise ValueError(f"#{issue.number}: {'; '.join(blocked)}")
        tasks.append(task)
    return {"repository": REPO, "tasks": tasks}


def public_summary(record):
    """Construct a summary from constrained data, without copying private text."""
    if type(record.get("number")) is not int or record["number"] < 1:
        raise ValueError("invalid Issue number")
    if record.get("status") not in ("Awaiting Acceptance", "Blocked"):
        raise ValueError("expected a terminal run")
    summary = {"issue": record["number"], "status": record["status"]}
    for name, pattern in (("baseline", r"[0-9a-f]{40}"), ("digest", r"[0-9a-f]{64}")):
        if not isinstance(record.get(name), str) or not re.fullmatch(pattern, record[name]):
            raise ValueError(f"invalid {name}")
        summary[name] = record[name]
    for name in ("codex_exit", "test_exit", "diff_check_exit"):
        if name in record:
            if type(record[name]) is not int or not -255 <= record[name] <= 255:
                raise ValueError(f"invalid {name}")
            summary[name] = record[name]
    if summary["status"] == "Awaiting Acceptance" and (
            summary.get("codex_exit") != 0 or summary.get("diff_check_exit") != 0
            or summary.get("test_exit", 0) != 0):
        raise ValueError("successful status needs successful verification exits")
    if record.get("content_check") == "passed":
        summary["content_check"] = "passed"
    return summary


def watch(batch, args, save=lambda result: None, stopped=lambda: False):
    """Use the existing grant/lock per batch; stop at the first abnormal batch."""
    bounded(args.limit, 1, 5, "watch task limit")
    bounded(args.polls, 1, 120, "watch poll limit")
    bounded(args.seconds, 1, 28_800, "watch wall seconds")
    bounded(args.interval, 1, 300, "watch interval")
    state = {"polls": 0, "attempts": 0, "reason": "running"}
    try:
        with worker.window(args.seconds):
            for index in range(args.polls):
                if stopped():
                    state["reason"] = "paused or stopped"
                    break
                result = batch.run(SimpleNamespace(**(vars(args) | {"limit": args.limit - state["attempts"]})))
                events = [event for event in result["events"] if event["status"] != "Skipped"]
                state.update(polls=index+1, attempts=state["attempts"]+len(events))
                if (any(event["status"] != "Awaiting Acceptance" for event in events)
                        or result["stop_reason"].startswith("batch stopped")):
                    state["reason"] = "batch blocked or interrupted"
                    break
                if state["attempts"] == args.limit:
                    state["reason"] = "task limit reached"
                    break
                save(state)
                if state["polls"] < args.polls:
                    wake = time.monotonic() + worker.limit(args.interval)
                    while not stopped() and (remaining := wake - time.monotonic()) > 0:
                        time.sleep(min(1., remaining))
            if state["reason"] == "running":
                state["reason"] = "poll limit reached"
    except TimeoutError:
        state["reason"] = "wall budget elapsed"
    except (ValueError, OSError, RuntimeError, subprocess.SubprocessError):
        state["reason"] = "batch preflight or execution failed"
        raise
    finally:
        save(state)
    return state


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    compiler = commands.add_parser("compile")
    compiler.add_argument("spec", type=Path)
    compiler.add_argument("--source-id", type=positive, required=True)
    review = commands.add_parser("summary")
    review.add_argument("record", type=Path)
    start = commands.add_parser("start", help="foreground only; requires an existing grant")
    start.add_argument("--grant", required=True)
    start.add_argument("--manifest", type=Path, required=True)
    start.add_argument("--signature", type=Path)
    start.add_argument("--codex-home", type=Path, default=Path.home() / ".codex")
    start.add_argument("--limit", type=positive, default=5)
    start.add_argument("--polls", type=positive, required=True)
    start.add_argument("--seconds", type=positive, required=True)
    start.add_argument("--interval", type=positive, default=10)
    for name in ("pause", "stop", "resume", "status"):
        commands.add_parser(name)
    args = parser.parse_args(argv)
    try:
        if args.command == "compile":
            show(compile_catalog(Github(), json.loads(auth.manifest_bytes(args.spec)), args.source_id))
        elif args.command == "summary":
            show(public_summary(json.loads(auth.manifest_bytes(args.record))))
        else:
            dispatch = Dispatcher(Path.cwd())
            path = dispatch.state / "watch-status.json"
            if args.command == "start":
                dispatch.init_state()
                interrupted = False

                def stop_watch(_signum, _frame):
                    nonlocal interrupted
                    interrupted = True

                signals = (signal.SIGINT, signal.SIGTERM)
                previous = {sig: signal.signal(sig, stop_watch) for sig in signals}
                try:
                    with worker.lock(dispatch.state / "watch.lock"):
                        result = watch(Batch(dispatch), args, lambda value: worker.write_json(path, value),
                                       lambda: interrupted or dispatch.pause_file.exists())
                    show(result)
                    return int(result["reason"] in {"batch blocked or interrupted", "paused or stopped"})
                finally:
                    for sig, handler in previous.items():
                        signal.signal(sig, handler)
            elif args.command == "status":
                show({"watch": worker.read_json(path), "paused": dispatch.pause_file.exists()})
            else:
                show(dispatch.resume() if args.command == "resume" else dispatch.stop())
    except (ValueError, OSError, RuntimeError, subprocess.SubprocessError) as exc:
        print(f"dispatcher stage: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
