"""python -m dexdemo <command>"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import signal
import sys
import tempfile
import threading
from pathlib import Path

from dexdemo.config import Config

DEFAULT_TASK = "拿起镊子，夹取桌面上的纽扣电池，并将它放到右侧容器。"


def check_api() -> int:
    """Real requests: list models, text, image input, and a tool round trip."""
    from dexdemo.agent.runner import agent_settings
    if not os.environ.get("OPENAI_API_KEY"):
        print("BLOCKED: OPENAI_API_KEY is not set")
        return 2
    from openai import OpenAI
    import base64
    import cv2
    import numpy as np
    api, (model, options) = OpenAI(timeout=60), agent_settings()
    extra = {"reasoning": {"effort": options["effort"]}} if options.get("effort") else {}
    failed = False

    def step(name, fn):
        nonlocal failed
        try:
            print(f"PASS {name}: {fn()}")
        except Exception as exc:
            failed = True
            print(f"FAIL {name}: {type(exc).__name__}: {str(exc)[:300]}")

    def listed():
        ids = sorted(m.id for m in api.models.list())
        assert model in ids, f"{model} is not offered to this key; GPT models offered: {[i for i in ids if i.startswith('gpt')]}"
        return model

    def vision():
        img = np.full((200, 200, 3), 255, np.uint8)
        cv2.circle(img, (100, 100), 60, (0, 0, 220), -1)
        url = "data:image/png;base64," + base64.b64encode(cv2.imencode(".png", img)[1].tobytes()).decode()
        r = api.responses.create(model=model, store=False, **extra, input=[{"role": "user", "content": [
            {"type": "input_text", "text": "Name the colour and the shape. Two words."}, {"type": "input_image", "image_url": url, "detail": "low"}]}])
        assert "red" in r.output_text.lower() and "circ" in r.output_text.lower(), r.output_text
        return r.output_text

    def tool():
        tools = [{"type": "function", "name": "read_sensor", "strict": True, "description": "Read the sensor value",
                  "parameters": {"type": "object", "properties": {}, "required": [], "additionalProperties": False}}]
        history = [{"role": "user", "content": "Read the sensor and tell me its value."}]
        include = {"include": ["reasoning.encrypted_content"]} if extra else {}
        r = api.responses.create(model=model, store=False, tools=tools, input=history, **extra, **include)
        call = next(i for i in r.output if i.type == "function_call")
        history += [i.model_dump(exclude_none=True) for i in r.output]
        history.append({"type": "function_call_output", "call_id": call.call_id, "output": "7351"})
        r = api.responses.create(model=model, store=False, tools=tools, input=history, **extra, **include)
        assert "7351" in r.output_text.replace(",", ""), r.output_text
        return r.output_text
    step("model access", listed)
    step("image input", vision)
    step("tool call and follow-up", tool)
    return int(failed)


def main() -> int:
    p = argparse.ArgumentParser(prog="dexdemo")
    p.add_argument("--config", help="configuration directory (default: $DEXDEMO_CONFIG or config/mock)")
    p.add_argument("--log-dir", default=os.environ.get("DEXDEMO_LOGS", "logs"))
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("serve", help="control process")
    run = sub.add_parser("run", help="agent process: run tasks through GPT")
    demo = sub.add_parser("mock-demo", help="control and agent together, mock robot only")
    demo.add_argument("--scripted", action="store_true", help="offline scripted stand-in instead of GPT")
    demo.add_argument("--faults", type=json.loads, default={}, help='e.g. \'{"grasp_slips": 1}\'')
    for s in (run, demo):
        s.add_argument("task", nargs="*", default=[DEFAULT_TASK])
    sub.add_parser("check-api")
    sub.add_parser("mcp", help="MCP stdio server, mock only")
    ros = sub.add_parser("check-ros2", help="read-only diagnostics")
    ros.add_argument("--seconds", type=float, default=3.0)
    op = sub.add_parser("operator", help="human-only calibration and authorisation")
    op.add_argument("--operator")
    acts = op.add_subparsers(dest="action", required=True)
    for name in ("status", "revoke", "read", "hold"):
        acts.add_parser(name)
    x = acts.add_parser("accept"); x.add_argument("level", type=int); x.add_argument("note")
    x = acts.add_parser("authorize"); x.add_argument("level", type=int); x.add_argument("--minutes", type=float, default=10)
    x = acts.add_parser("record-pose"); x.add_argument("name")
    x = acts.add_parser("joint"); x.add_argument("name"); x.add_argument("delta", type=float)
    x = acts.add_parser("cycle"); x.add_argument("count", type=int)
    x = acts.add_parser("skill"); x.add_argument("name"); x.add_argument("args", nargs="*")
    x = acts.add_parser("pick"); x.add_argument("name"); x.add_argument("--align-only", action="store_true")
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    from dexdemo.control import Control, default_socket

    if a.command == "check-api":
        return check_api()
    if a.command == "mcp":
        from dexdemo.agent.mcp import main as mcp
        mcp(default_socket())
        return 0
    if a.command == "run":
        if not os.environ.get("OPENAI_API_KEY"):
            sys.exit("OPENAI_API_KEY is not set.")
        from dexdemo.agent.runner import run_task
        r = asyncio.run(run_task(a.task, default_socket(), a.log_dir))
        print(json.dumps(r, ensure_ascii=False, indent=1))
        return 0 if r["placement_verified"] and not r["safety_stop"] else 1
    config = Config.load(a.config)
    if a.command == "check-ros2":
        from dexdemo.ros2_check import main as check
        check(config, a.seconds)
        return 0
    if a.command == "operator":
        from dexdemo.operator import main as operator
        operator(config, a)
        return 0
    if a.command == "serve":
        control = Control(config, log_dir=a.log_dir)
        control.start()
        server = control.serve(default_socket())
        logging.info("control ready: mode=%s socket=%s", config.mode, default_socket())
        done = threading.Event()
        for s in (signal.SIGINT, signal.SIGTERM):
            signal.signal(s, lambda *_: done.set())
        done.wait()
        server.shutdown()
        control.close()
        return 0
    # mock-demo
    if config.mode != "mock":
        sys.exit("mock-demo refuses a real configuration")
    if a.scripted:
        from dexdemo.testing import scripted_llm
        _, os.environ["OPENAI_BASE_URL"] = scripted_llm.start()
        os.environ["OPENAI_API_KEY"], os.environ["DEXDEMO_LLM_LABEL"] = "offline", "scripted-not-gpt"
        os.environ["DEXDEMO_MODEL"] = "scripted-not-gpt"
        print("NOTE: scripted stand-in, not GPT.")
    elif not os.environ.get("OPENAI_API_KEY"):
        sys.exit("OPENAI_API_KEY is not set. Set it, or use --scripted for the offline stand-in.")
    from dexdemo.agent.runner import run_task
    control = Control(config, faults=a.faults, log_dir=a.log_dir)
    control.start()
    sock = str(Path(tempfile.mkdtemp(prefix="dexdemo-", dir="/tmp")) / "control.sock")
    server = control.serve(sock)
    try:
        r = asyncio.run(run_task(a.task, sock, a.log_dir))
    finally:
        server.shutdown()
        control.close()
    print(json.dumps(r, ensure_ascii=False, indent=1))
    return 0 if r["placement_verified"] and not r["safety_stop"] else 1


if __name__ == "__main__":
    sys.exit(main())
