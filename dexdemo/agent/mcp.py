"""The same skill list as an MCP stdio server, so an MCP client (e.g. Codex CLI) can drive the MOCK."""
from __future__ import annotations

import json
import sys

from dexdemo.control import Client
from dexdemo.skills import tool_schemas


def main(socket_path: str) -> None:
    robot = Client(socket_path)
    mode = robot.call("_mode")
    if not mode.get("ok") or mode.get("mode") != "mock":      # MCP clients usually also have a shell: never real motion
        sys.exit(f"the MCP entry serves the mock robot only: {mode}")
    begun = robot.call("_begin_task")
    if not begun.get("ok"):
        sys.exit(f"unable to start mock task: {begun}")
    names = {t["name"] for t in tool_schemas()}
    for line in sys.stdin:
        request = json.loads(line)
        if "id" not in request:
            continue
        method, params, reply = request["method"], request.get("params") or {}, {}
        if method == "initialize":
            reply = {"protocolVersion": params.get("protocolVersion", "2025-06-18"), "capabilities": {"tools": {}},
                     "serverInfo": {"name": "dexdemo", "version": "0.2.0"}}
        elif method == "tools/list":
            reply = {"tools": [{"name": t["name"], "description": t["description"], "inputSchema": t["parameters"]} for t in tool_schemas()]}
        elif method == "tools/call":
            result = robot.call(params["name"], params.get("arguments")) if params["name"] in names else {"ok": False, "reason": "unknown tool"}
            image = result.pop("image_jpeg", None)
            content = [{"type": "text", "text": json.dumps(result, ensure_ascii=False, default=str)}]
            if image:
                content.append({"type": "image", "data": image, "mimeType": "image/jpeg"})
            reply = {"content": content, "isError": not result.get("ok")}
        print(json.dumps({"jsonrpc": "2.0", "id": request["id"], "result": reply}), flush=True)
