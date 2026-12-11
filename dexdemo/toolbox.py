"""Operator-local Worker A tools. Run python -m dexdemo.toolbox --help."""
import argparse
from importlib import import_module
from inspect import Parameter, getdoc, signature
import json
from pathlib import Path
import sys

from .core.contracts import SkillSpec
from .core.operation_store import digest
from .core.registry import Registry
from .core.runtime import Runtime
from .core.world_state import TaskContext, WorldState


MODULES = (
    "dexdemo.planning.wa37_grasp",
    "dexdemo.planning.wa37_motion",
    "dexdemo.adapters.wa37_runtime",
)
# Explicit local allowlist. Never inherit Control commands from tool providers.
OPERATIONS = frozenset({
    "generate_grasps", "retrieve_grasps", "validate_grasp",
    "pick_place", "solve_ik", "plan_motion", "check_collision", "validate_motion",
    "plan_articulation", "plan_coverage", "read_robot_state", "read_tactile",
})


def failure(reason):
    return dict(ok=False, status="rejected", reason=reason, reason_code=reason, retryable=False)


class LocalTool:
    def __init__(self, function, *, moves=False):
        self.function = function
        self.moves = moves
        self.signature = signature(function)

    def describe(self):
        params = {key: {} for key, arg in self.signature.parameters.items()
                  if arg.kind in (Parameter.KEYWORD_ONLY, Parameter.POSITIONAL_OR_KEYWORD)}
        return SkillSpec(getdoc(self.function) or self.function.__name__, params, "operator local",
                         "candidate or observation", "validated tool output", (), 0, False, self.moves)

    def accepts(self, args):
        if not isinstance(args, dict):
            return False
        try:
            self.signature.bind(**args)
            json.dumps(args, allow_nan=False)
        except (ValueError, TypeError, RecursionError):
            return False
        return True


class Toolbox:
    """Use the project's Runtime journal and Registry without constructing a robot driver."""

    mode = "offline"
    operations = OPERATIONS
    moving_operations = frozenset()

    def __init__(self, journal=":memory:", providers=None):
        self.config = self
        self.task = TaskContext()
        self.world = WorldState()
        self.registry = Registry({})
        if providers is None:
            providers = (import_module(module).TOOLS for module in MODULES)
        for functions in providers:
            for name, function in functions.items():
                if name in self.operations:
                    self.registry.register(name, LocalTool(function, moves=name in self.moving_operations))
        self._runtime = Runtime(self, self.registry, journal)

    def digest(self):
        return digest({"mode": self.mode, "tools": sorted(self.registry.specs)})

    def is_verified(self, name):
        # Runtime's verified flag denotes Control verification of task completion.
        return False

    def dispatch(self, req, spec, plugin):
        try:
            result = plugin.function(**req.args)
            if not isinstance(result, dict) or type(result.get("ok")) is not bool:
                return failure("invalid_tool_result")
            json.dumps(result, allow_nan=False)
        except (ImportError, FileNotFoundError) as exc:
            return {**failure("dependency_unavailable"), "data": {"type": type(exc).__name__}}
        except Exception as exc:
            return {**failure("tool_error"), "data": {"type": type(exc).__name__}}
        reason = result.get("reason_code") or result.get("reason")
        if not result["ok"] and not isinstance(reason, str):
            return failure("invalid_tool_result")
        return dict(ok=result["ok"], status="succeeded" if result["ok"] else "failed",
                    reason=None if result["ok"] else reason, retryable=False, data=result)

    def call(self, name, args, request_id=None):
        if name not in self.registry.plugins:
            return failure("unknown_tool")
        if not self.registry.valid(name, args):
            return failure("invalid_arguments")
        return self._runtime.run(name, args, source="operator", request_id=request_id)

    def close(self):
        self._runtime.store.close()


def simulation_toolbox(output):
    from .simulation.wa37_session import SimulationToolbox

    return SimulationToolbox(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", nargs="?", help="tool name, or omit to list tools")
    parser.add_argument("--input", type=Path, help="JSON keyword arguments, default reads stdin")
    parser.add_argument("--journal", default=":memory:", help="local SQLite operation journal")
    parser.add_argument("--request-id", help="idempotency key scoped to this journal")
    args = parser.parse_args()
    toolbox = Toolbox(args.journal)
    try:
        if args.name is None:
            result = {name: str(tool.signature) for name, tool in toolbox.registry.plugins.items()}
        else:
            try:
                raw = args.input.read_text(encoding="utf-8") if args.input else sys.stdin.read()
                arguments = json.loads(raw)
            except (OSError, ValueError, RecursionError):
                result = failure("invalid_json")
            else:
                result = toolbox.call(args.name, arguments, args.request_id)
        print(json.dumps(result, ensure_ascii=False, allow_nan=False))
        return 0 if result.get("ok", True) else 2
    finally:
        toolbox.close()


if __name__ == "__main__":
    raise SystemExit(main())
