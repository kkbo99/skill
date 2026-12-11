"""A SCRIPTED STAND-IN for the OpenAI Responses endpoint. It is not GPT and proves nothing about GPT.
It exists so the client, worker, OpenRUA session and skills can be tested offline. It picks the next
call from the last tool result, including one kind of recovery."""
from __future__ import annotations

import json
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

NEXT = {"get_robot_status": "inspect_workspace", "inspect_workspace": "locate_target", "locate_target": "prepare_tweezer",
        "prepare_tweezer": "approach_target", "approach_target": "fine_align", "fine_align": "grasp_target",
        "grasp_target": "lift_target", "lift_target": "verify_grasp", "verify_grasp": "place_target",
        "place_target": "verify_placement"}
ARGS = {"acquire_tool": {"tool_id": "tweezers_01", "required_functions": ["stable_hold"]},
        "locate_target": {"label": "red", "object_id": None}, "place_target": {"container": "container_right"},
        "verify_placement": {"label": "red", "container": "container_right"}}


def decide(items: list[dict]) -> tuple[str | None, str]:
    """(next tool or None, closing text)"""
    start = max(i for i, x in enumerate(items) if x.get("role") == "user")
    calls = {x["call_id"]: x["name"] for x in items if x.get("type") == "function_call"}
    outputs = [x for x in items[start:] if x.get("type") == "function_call_output"]
    if not outputs:
        return "get_robot_status", ""
    last = outputs[-1]
    text = last["output"] if isinstance(last["output"], str) else last["output"][0]["text"]
    name, r = calls[last["call_id"]], json.loads(text)
    if r["ok"]:
        if name == "locate_target":
            return ("verify_tool_grasp" if r["data"].get("tool_held") else "acquire_tool"), ""
        if name == "acquire_tool":
            return "verify_tool_grasp", ""
        if name == "verify_tool_grasp":
            return "estimate_tool_tcp", ""
        if name == "estimate_tool_tcp":
            return "prepare_tweezer", ""
        return (NEXT[name], "") if name in NEXT else (None, "scripted: placement verified")
    if r.get("retryable") and name in ("verify_grasp", "grasp_target", "fine_align", "acquire_tool"):
        return "inspect_workspace", ""
    return None, f"scripted: stopped after {name}: {r.get('reason')}"


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.requests.append(body)
        if self.server.choose:
            tool, args, text = self.server.choose(body["input"])
        else:
            tool, text = decide(body["input"])
            args = dict(ARGS.get(tool, {}))
            task = next(x["content"] for x in reversed(body["input"]) if x.get("role") == "user")
            if "label" in args and ("电池" in task or "battery" in task.lower()):
                args["label"] = "battery"
            if "container" in args and ("左" in task or "left" in task.lower()):
                args["container"] = "container_left"
        uid = uuid.uuid4().hex
        item = ({"type": "function_call", "id": f"fc_{uid}", "call_id": f"call_{uid}", "name": tool,
                 "arguments": json.dumps(args), "status": "completed"} if tool else
                {"type": "message", "id": f"msg_{uid}", "role": "assistant", "status": "completed",
                 "content": [{"type": "output_text", "text": text, "annotations": []}]})
        reply = json.dumps({"id": f"resp_{uid}", "object": "response", "created_at": 0, "status": "completed",
                            "model": "scripted-not-gpt", "output": [item], "parallel_tool_calls": False,
                            "tool_choice": "auto", "tools": []}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(reply)))
        self.end_headers()
        self.wfile.write(reply)


def start(choose=None) -> tuple[ThreadingHTTPServer, str]:
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.choose = choose
    server.requests = []
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_port}/v1"
