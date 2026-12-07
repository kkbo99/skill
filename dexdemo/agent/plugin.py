"""OpenRUA hooks for the dexhand-gpt agent (loaded by openrua.agents through dexhand-gpt.yaml)."""
from __future__ import annotations

import sys

from openrua.agents.base import Agent
from openrua.agents.conversation import Conversation, ConversationProtocol, Event, Update


class WorkerProtocol(ConversationProtocol):
    """JSON lines to and from dexdemo.agent.worker."""

    def __init__(self):
        self._ready, self._active = False, None

    @property
    def can_submit(self) -> bool:
        return self._ready and self._active is None

    def begin(self) -> Update:
        return Update(outbound=[{"type": "hello"}])

    def submit(self, turn_id: str, text: str) -> Update:
        self._active = turn_id
        return Update(outbound=[{"type": "submit", "turn_id": turn_id, "text": text}])

    def interrupt(self, turn_id: str) -> Update:
        return Update(outbound=[{"type": "interrupt", "turn_id": turn_id}])

    def respond(self, request_id, answers) -> Update:
        raise ValueError("this agent asks no questions")

    def receive(self, frame: dict) -> Update:
        kind, turn = frame.get("type"), frame.get("turn_id")
        data = {k: v for k, v in frame.items() if k not in ("type", "turn_id")}
        if kind == "ready":
            self._ready = True
        elif kind == "turn_finished":
            self._active = None
        return Update(events=[Event(kind, turn, data)])


def worker_argv(model: str, options: dict | None) -> list[str]:
    options = options or {}
    argv = ["-m", "dexdemo.agent.worker", "--model", model, "--max-steps", str(options.get("max_steps", 60))]
    return argv + (["--effort", str(options["effort"])] if options.get("effort") else [])


class HOOKS(Agent):
    def launch_argv(self, sandbox, prompt, model, max_turns, proxy, options=None, session_id=None,
                    resume=False, token_file=None, **_):
        env = ["-e", f"HTTPS_PROXY={proxy}"] if proxy else []
        return [*self.exec_argv(sandbox, env, token_file), "python3",
                *worker_argv(model, {**(options or {}), "max_steps": max_turns}), "--task", prompt]

    def conversation(self, sandbox, model, proxy, options=None, session_id=None, **_):
        """An empty sandbox name means: run the worker in this container."""
        prefix = [*self.exec_argv(sandbox, stdin=True), "python3"] if sandbox else [sys.executable]
        return Conversation([*prefix, *worker_argv(model, options)], WorkerProtocol())
