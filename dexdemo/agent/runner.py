"""Run a task through OpenRUA: its agent registry, session journal and execution owner."""
from __future__ import annotations

import asyncio
import json
import os
import time
import uuid
from pathlib import Path

from openrua import agents
from openrua.sessions.core import Session, initial_state
from openrua.sessions.execution import Execution, StdioTransport
from openrua.sessions.store import SQLiteStore

from dexdemo.control import Client

MANIFEST = Path(__file__).with_name("dexhand-gpt.yaml")


def agent_settings() -> tuple[str, dict]:
    agent = agents.get(str(MANIFEST))
    options = dict(agent.default_options)
    effort = os.environ.get("DEXDEMO_EFFORT")
    if effort is not None:
        options["effort"] = None if effort in ("", "none") else effort
    return os.environ.get("DEXDEMO_MODEL") or agent.default_model, options


def turn_outcome(task_id, status, operations, verdict):
    current = bool(verdict.get("ok") and verdict.get("task_id") == task_id)
    evidence = verdict.get("evidence_ids", []) if current else []
    failed = [op for op in operations if op["task_id"] == task_id and op["evidence_ids"]
              and op["status"] in ("failed", "rejected", "aborted", "cancelled")]
    failure_ids = [ev for op in failed for ev in op["evidence_ids"]]
    reason = verdict.get("reason_code") if current else None
    if current:
        failure_ids.extend(verdict.get("failure_evidence_ids", []))
    failure_ids = list(dict.fromkeys(failure_ids))
    if verdict.get("safety_stop"):
        task_status = "aborted"
    elif status != "completed":
        task_status = "failed"
    elif current and evidence and verdict.get("task_verified"):
        task_status = "verified"
    elif failure_ids:
        task_status = "failed"
    else:
        task_status = "unverified"
    if task_status in ("aborted", "failed"):
        reason = reason or (failed[-1]["reason_code"] if failed else None) or verdict.get("safety_stop") or status
        evidence = list(dict.fromkeys([*evidence, *failure_ids]))
    return {"task_status": task_status, "task_verified": task_status == "verified",
            "reason_code": reason if task_status in ("aborted", "failed") else None,
            "failure_evidence_ids": failure_ids, "evidence_ids": evidence,
            "safety_stop": verdict.get("safety_stop"),
            "placement_verified": verdict.get("placement") if task_status == "verified" else None,
            "grasp_attempts": verdict.get("grasp_attempts") if current else None,
            **({key: verdict[key] for key in ("goals", "progress", "evidence_level", "record")
                if key in verdict} if current else {})}


async def run_task(tasks: list[str], socket_path: str, log_dir: str | Path, show=print, timeout_s: float = 1800,
                   *, verdict_tool: str | list[str | None] | None = None,
                   verdict_args: dict | list[dict | None] | None = None) -> dict:
    """Run the messages in order in one conversation. The verdict comes from control, not from the model."""
    robot = Client(socket_path)
    if not tasks:
        raise ValueError("at least one task is required")
    verifiers = verdict_tool if isinstance(verdict_tool, list) else [verdict_tool] * len(tasks)
    constraints = verdict_args if isinstance(verdict_args, list) else [verdict_args] * len(tasks)
    if len(verifiers) != len(tasks) or len(constraints) != len(tasks):
        raise ValueError("verdict_tool and verdict_args must have one entry per task")
    if any(c is not None and not isinstance(c, dict) for c in constraints):
        raise ValueError("verdict_args entries must be dictionaries or None")
    mode = robot.call("_mode")
    if not mode.get("ok"):
        raise RuntimeError(mode.get("reason", "unable to read Control mode"))
    model, options = agent_settings()
    run_dir = Path(log_dir) / f"agent-{mode['mode']}-{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:4]}"
    run_dir.mkdir(parents=True)
    store = SQLiteStore(run_dir / "session.db", initial_state())
    session = Session(store)
    conversation = agents.get(str(MANIFEST)).conversation("", model, "", options=options)
    execution = Execution(session, conversation, lambda: StdioTransport.start(conversation.argv, run_dir / "worker.stderr.log"),
                          run_dir / "owner.lock")

    async def halt():
        await asyncio.to_thread(robot.call, "safe_stop", {"reason": "user interrupt"})
    execution.on_interrupt = halt
    cursor, calls, status = 0, 0, "unknown"
    turns = []
    owns_task = False
    journal = (run_dir / "events.jsonl").open("w", encoding="utf-8", buffering=1)
    os.environ["DEXDEMO_SOCKET"] = socket_path
    try:
        await execution.start()
        started = time.monotonic()
        for i, text in enumerate(tasks):
            owns_task = False
            status = "unknown"
            goal = verifiers[i]
            if constraints[i] is not None:
                goal = {"name": goal or "verify_placement", "arguments": constraints[i]}
            begun = robot.call("_begin_task", {"verdict_tool": goal} if goal else {})
            if not begun.get("ok") or not begun.get("task_id"):
                raise RuntimeError(begun.get("reason", "Control did not begin the task"))
            owns_task = True
            task_id = begun["task_id"]
            final, turn_calls, operations = "", 0, []
            message = await execution.command("enqueue", client_id="cli", request_id=str(i), text=text)
            while True:
                for e in store.events(cursor):
                    cursor = e["seq"]
                    if e["kind"] != "agent_event":
                        continue
                    kind, data = e["data"]["kind"], e["data"]["data"]
                    turn_id = e["data"].get("turn_id")
                    current = turn_id == message["id"]
                    journal.write(json.dumps({"at": e["at"], "kind": kind, **data, "turn_id": turn_id,
                                              "task_id": task_id if current else None}, ensure_ascii=False) + "\n")
                    if not current:
                        continue
                    if kind == "text":
                        final = data["text"]
                        label = "scripted" if os.environ.get("DEXDEMO_LLM_LABEL") == "scripted-not-gpt" else "GPT"
                        show(f"[{label}] {final}")
                    elif kind == "tool_started":
                        turn_calls += 1
                        calls += 1
                        show(f"[tool] {data['name']} {data['arguments']}")
                    elif kind == "tool_finished":
                        r = data["result"]
                        operations.append({"name": data["name"], **{key: r.get(key) for key in
                                           ("task_id", "operation_id", "status", "verified", "reason_code", "evidence_ids")}})
                        show(f"       -> {r.get('status')} {r.get('reason') or ''}")
                    elif kind == "turn_finished" and data.get("error"):
                        show(f"[error] {data['error']}")
                state = store.snapshot()["state"]
                status = next(m["status"] for m in state["messages"] if m["id"] == message["id"])
                if status in ("completed", "failed", "interrupted", "unknown") and not store.events(cursor, 1):
                    break
                if not execution.usable:     # the worker died before or between turns
                    status = "disconnected"
                    show(f"[error] agent worker ended: {state['pause_reason']}; see {run_dir}/worker.stderr.log")
                    break
                if time.monotonic() - started > timeout_s:
                    status = "timeout"
                    break
                await asyncio.sleep(0.05)
            if status != "completed":
                await asyncio.to_thread(robot.call, "safe_stop", {"reason": f"agent ended: {status}"})
                owns_task = False
            verdict = robot.call("_verdict")
            outcome = turn_outcome(task_id, status, operations, verdict)
            turns.append({"turn_id": message["id"], "task_id": task_id, "task": text, "goal": goal,
                          "agent_status": status, "agent_report": final, "tool_calls": turn_calls,
                          "operations": operations, **outcome})
            with (run_dir / "turns.jsonl").open("a", encoding="utf-8") as outcomes:
                outcomes.write(json.dumps(turns[-1], ensure_ascii=False) + "\n")
            if status != "completed" or outcome["safety_stop"]:
                break
    finally:
        if owns_task and status != "completed":        # nobody is supervising the robot any more
            await asyncio.to_thread(robot.call, "safe_stop", {"reason": f"agent ended: {status}"})
        await execution.close()
        journal.close()
        store.close()
    last = turns[-1]
    result = {"mode": mode["mode"], "model": model, "llm_endpoint": os.environ.get("DEXDEMO_LLM_LABEL", "openai"),
              "all_tasks_verified": len(turns) == len(tasks) and all(t["task_verified"] for t in turns),
              "tasks": tasks, "turns": turns, "agent_status": status, "tool_calls": calls,
              "placement_verified": last["placement_verified"], "safety_stop": last["safety_stop"],
              "grasp_attempts": last["grasp_attempts"], "agent_report": last["agent_report"], "log": str(run_dir)}
    (run_dir / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    return result
