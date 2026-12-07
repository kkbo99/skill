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


async def run_task(tasks: list[str], socket_path: str, log_dir: str | Path, show=print, timeout_s: float = 1800) -> dict:
    """Run the messages in order in one conversation. The verdict comes from control, not from the model."""
    robot = Client(socket_path)
    begun = robot.call("_begin_task")
    if not begun["ok"]:
        raise RuntimeError(begun["reason"])
    model, options = agent_settings()
    run_dir = Path(log_dir) / f"agent-{begun['mode']}-{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:4]}"
    run_dir.mkdir(parents=True)
    store = SQLiteStore(run_dir / "session.db", initial_state())
    session = Session(store)
    conversation = agents.get(str(MANIFEST)).conversation("", model, "", options=options)
    execution = Execution(session, conversation, lambda: StdioTransport.start(conversation.argv, run_dir / "worker.stderr.log"),
                          run_dir / "owner.lock")

    async def halt():
        await asyncio.to_thread(robot.call, "safe_stop", {"reason": "user interrupt"})
    execution.on_interrupt = halt
    final, cursor, calls, status = "", 0, 0, "unknown"
    journal = (run_dir / "events.jsonl").open("w", encoding="utf-8")
    os.environ["DEXDEMO_SOCKET"] = socket_path
    await execution.start()
    try:
        started = time.monotonic()
        for i, text in enumerate(tasks):
            message = await execution.command("enqueue", client_id="cli", request_id=str(i), text=text)
            while True:
                for e in store.events(cursor):
                    cursor = e["seq"]
                    if e["kind"] != "agent_event":
                        continue
                    kind, data = e["data"]["kind"], e["data"]["data"]
                    journal.write(json.dumps({"at": e["at"], "kind": kind, **data}, ensure_ascii=False) + "\n")
                    if kind == "text":
                        final = data["text"]
                        label = "scripted" if os.environ.get("DEXDEMO_LLM_LABEL") == "scripted-not-gpt" else "GPT"
                        show(f"[{label}] {final}")
                    elif kind == "tool_started":
                        calls += 1
                        show(f"[tool] {data['name']} {data['arguments']}")
                    elif kind == "tool_finished":
                        r = data["result"]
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
                break
    finally:
        if status != "completed":        # nobody is supervising the robot any more
            await asyncio.to_thread(robot.call, "safe_stop", {"reason": f"agent ended: {status}"})
        await execution.close()
        journal.close()
        store.close()
    verdict = robot.call("_verdict")
    result = {"mode": verdict.get("mode"), "model": model, "llm_endpoint": os.environ.get("DEXDEMO_LLM_LABEL", "openai"),
              "tasks": tasks, "agent_status": status, "tool_calls": calls,
              "placement_verified": verdict.get("placement"), "safety_stop": verdict.get("safety_stop"),
              "grasp_attempts": verdict.get("grasp_attempts"), "agent_report": final, "log": str(run_dir)}
    (run_dir / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    return result
