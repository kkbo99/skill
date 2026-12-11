"""Local simulation Control service for the C1 scene and the qualified box fixture."""
from functools import partial
from hashlib import sha256
from inspect import Parameter
from pathlib import Path
import re
import tempfile
import threading
from uuid import uuid4

from dexdemo.control import Control
from dexdemo.core.operation_store import digest
from dexdemo.planning import wa37_grasp, wa37_motion
from dexdemo.toolbox import Toolbox, failure


PROFILES = {"box", "c1", "wrist", "life-mock", "life-c1"}


class PlanningTools(Toolbox):
    operations = {"generate_grasps", "retrieve_grasps", "validate_grasp", "solve_ik",
                  "plan_motion", "check_collision", "validate_motion", "plan_articulation",
                  "plan_coverage"}


class C1PlanningTools(PlanningTools):
    operations = PlanningTools.operations | {"observe_competition_target"}


def observe_competition_target():
    """Read the configured RGB-D observation and check its binding to the C1 planning request."""
    from dexdemo.perception.competition_observations import observe_competition_target as observe
    return observe()


def tool_schema(name, tool, choices=None):
    required = []
    properties = {}
    for key, parameter in tool.signature.parameters.items():
        if parameter.default is Parameter.empty:
            required.append(key)
        rule = {}
        if key in {"grasp_id", "execution_id", "plan_id", "instance", "receiver", "object_id",
                   "phase", "region", "action", "robot_version", "physical_profile",
                   "validation_scope", "min_level", "backend"}:
            rule["type"] = "string"
        if key in {"templates", "candidates", "allowed_contact_pairs"}:
            rule["type"] = "array"
        if key in {"seed", "top_k"}:
            rule["type"] = "integer"
        if key == "allow_prior":
            rule["type"] = "boolean"
        if choices and key in choices:
            rule = {"type": "string", "enum": choices[key]}
        properties[key] = rule
    return {"type": "function", "function": {
        "name": name, "description": tool.describe().description,
        "parameters": {"type": "object", "properties": properties, "required": required,
                       "additionalProperties": False}}}


class _CompetitionSession:

    def __init__(self, output, profile="c1", faults=()):
        if profile not in PROFILES:
            raise ValueError("unknown simulation profile")
        self.profile = profile
        self.output = Path(output)
        life = profile in ("life-mock", "life-c1")
        if life:
            if profile == "life-mock":
                from dexdemo.life_mock import LifeMock
                self.sim = LifeMock(self.output, faults)
            else:
                from dexdemo.simulation.life_c1 import LifeC1
                self.sim = LifeC1(self.output)
            self.verifiers = {"VerifyMission"}
            self.default_goal = "VerifyMission"
        elif profile == "c1":
            from dexdemo.simulation.competition_c1 import C1ControlSession
            self.sim = C1ControlSession(self.output)
            self.verifiers = {"OpenLid", "PickObject", "PlaceObject", "WipeSurface",
                              "observe_competition_target"}
            self.default_goal = "PlaceObject"
        elif profile == "wrist":
            from dexdemo.simulation.competition_wrist import CartonWristSession
            self.sim = CartonWristSession(self.output)
            self.verifiers = {"verify_carton_wrist"}
            self.default_goal = "verify_carton_wrist"
        else:
            from dexdemo.simulation.competition_box import BoxSession
            self.sim = BoxSession(self.output)
            self.verifiers = {"verify_box_transfer"}
            self.default_goal = "verify_box_transfer"
        planner = C1PlanningTools if profile == "c1" else PlanningTools
        self.planner = planner(self.output / "planning.sqlite", [] if life or profile == "wrist" else [
            wa37_grasp.TOOLS, wa37_motion.TOOLS,
            {"observe_competition_target": observe_competition_target}])
        self.lock = threading.RLock()
        self.task_id = None
        self.cached = {}
        self.goals = []
        self.evidence = {}
        self.attempts = 0
        self.last_failure = {}

    def close(self):
        self.sim.close()
        self.planner.close()

    def _begin(self, args):
        goals = args.get("verdict_tool", self.default_goal)
        goals = goals if isinstance(goals, list) else [goals]
        if set(args) - {"verdict_tool"} or not goals:
            return failure("InvalidTaskVerifier")
        normalized = {}
        for goal in goals:
            if isinstance(goal, str):
                goal = {"name": goal, "arguments": {}}
            if not isinstance(goal, dict) or set(goal) != {"name", "arguments"}:
                return failure("InvalidTaskVerifier")
            name, expected = goal["name"], goal["arguments"]
            if not isinstance(name, str) or name not in self.verifiers or name in normalized:
                return failure("InvalidTaskVerifier")
            tool = (self.sim.registry.plugins.get(name) or self.planner.registry.plugins[name])
            if name == "VerifyMission" and isinstance(expected, dict) and set(expected) <= {"goals"}:
                try:
                    self.sim.begin_mission(expected.get("goals"))
                except (TypeError, ValueError):
                    return failure("InvalidTaskVerifier")
                expected = {}                 # the goals are fixed by the caller, not by the agent
            if not isinstance(expected, dict) or expected.keys() - tool.signature.parameters.keys():
                return failure("InvalidTaskVerifier")
            normalized[name] = dict(expected)
        self.goals = normalized
        self.last_failure.clear()
        self.task_id = uuid4().hex
        self.sim.task.task_id = self.planner.task.task_id = self.task_id
        self.evidence.clear()
        self.cached.clear()
        self.attempts = 0
        if self.profile == "box":
            self.sim.plans.clear()
            self.sim.executions.clear()
        return dict(ok=True, mode=self.sim.mode, profile=self.profile, task_id=self.task_id)

    def _verdict(self):
        evidence = [i for goal in self.goals for i in self.evidence.get(goal, [])]
        stop = self.sim.gw.latched or (
            "SimulationStateUncertain" if self.sim.world.holding == "unknown" else None)
        if self.task_id and hasattr(self.sim, "judge"):
            # Measured now. An earlier VerifyMission says nothing about the present scene.
            judged = self.sim.judge()
            passed = judged["complete"] and not stop
            ids = [judged["evidence_id"]]
            return dict(ok=True, mode=self.sim.mode, profile=self.profile, task_id=self.task_id,
                        task_verified=passed, evidence_ids=ids if passed else [], placement=None,
                        safety_stop=stop, grasp_attempts=self.attempts, goals=judged["goals"],
                        progress=judged["progress"], evidence_level=judged["evidence_level"],
                        record=judged["record"],
                        **({} if passed else dict(reason_code=stop or "MissionIncomplete",
                                                  failure_evidence_ids=ids)))
        passed = (bool(self.goals) and all(self.evidence.get(goal) for goal in self.goals)
                  and not stop)
        placement = passed and self.profile != "wrist" and self.default_goal in self.goals
        return dict(ok=True, mode=self.sim.mode, profile=self.profile, task_id=self.task_id,
                    task_verified=bool(passed), evidence_ids=evidence,
                    placement={"verified": True} if placement else None,
                    safety_stop=stop, grasp_attempts=self.attempts,
                    **({} if passed else self.last_failure))

    def call(self, op, args=None, *, request_id=None):
        args = {} if args is None else args
        if not isinstance(args, dict):
            return failure("invalid_arguments")
        with self.lock:
            if op == "_mode":
                return dict(ok=True, mode=self.sim.mode, profile=self.profile)
            if op == "_competition_tools":
                tools = {**self.planner.registry.plugins, **self.sim.registry.plugins}
                return dict(ok=True, tools=[tool_schema(n, t, getattr(self.sim, "choices", None)) for n, t in sorted(tools.items())])
            uncertain = (self.sim.world.holding == "unknown"
                         and op not in getattr(self.sim, "recovery_operations", ()))
            if (self.sim.gw.latched or uncertain) and op != "_verdict":
                return failure("SimulationStateUncertain")
            if op == "_begin_task":
                return self._begin(args)
            if op == "_verdict":
                return self._verdict()
            if not self.task_id:
                return failure("TaskNotStarted")
            service = self.sim if op in self.sim.registry.plugins else self.planner
            if op not in service.registry.plugins:
                return failure("unknown_tool")
            if op == "plan_motion" and args.get("backend", "cpu") != "cpu":
                return failure("UnsupportedSimulationBackend")
            if op == "generate_grasps" and args.get("templates") not in [
                    [name] for name in ("v04_a", "v04_a_box", "phy01", "geometric",
                                        "geometric_side", "geometric_power", "task_conditioned")]:
                return failure("UnsupportedSimulationTemplate")
            rid = uuid4().hex if request_id is None else request_id
            if not isinstance(rid, str) or not re.fullmatch(r"[a-zA-Z0-9_-]{1,128}", rid):
                return failure("invalid_request_id")
            if not service.registry.valid(op, args):
                return failure("invalid_arguments")
            key = digest([op, args])
            if rid in self.cached:
                old, result = self.cached[rid]
                return result if key == old else failure("request_conflict")
            token = sha256((self.task_id + ":" + rid).encode()).hexdigest()
            result = service.call(op, args, token)
            result = dict(result, skill=op, task_id=self.task_id)
            self.cached[rid] = (key, result)
            if op in ("PickObject", "execute_box_transfer"):
                self.attempts += 1
            if op in self.goals:
                matches = all(args.get(k) == v and k in args for k, v in self.goals[op].items())
                if result.get("ok") and result.get("verified") and matches:
                    self.evidence[op] = result["evidence_ids"]
                else:
                    self.evidence.pop(op, None)
                    self.last_failure = {
                        "reason_code": result.get("reason_code") if matches else "GoalArgumentMismatch",
                        "failure_evidence_ids": result.get("evidence_ids", [])}
            return result


class CompetitionControl:
    """Socket-facing safety supervisor for one persistent native timeline."""

    serve = Control.serve

    def __init__(self, output, profile="c1", faults=()):
        from dexdemo.competition_stop import SimulationProcess
        if profile not in PROFILES:
            raise ValueError("unknown simulation profile")
        self.profile = profile
        Path(output).mkdir(exist_ok=True, parents=True)
        self.output = Path(tempfile.mkdtemp(prefix="competition-", dir=output))
        self.mode = "mock" if profile == "life-mock" else "simulation"
        if faults and profile != "life-mock":
            raise ValueError("fault injection is limited to the life mock")
        factory = partial(_CompetitionSession, faults=tuple(faults)) if faults else _CompetitionSession
        self.process = SimulationProcess(factory, self.output, profile)

    def close(self):
        self.process.close()

    def call(self, op, args=None, *, request_id=None):
        if op == "safe_stop":
            reason = args.get("reason") if isinstance(args, dict) else None
            latch = self.process.stop(f"safe_stop: {str(reason or 'requested')[:200]}")
            return dict(ok=True, skill=op, status="succeeded", data={"latched": latch})
        result = self.process.request(op, args, request_id)
        with self.process.state:
            if result is not None and not self.process.reason:
                if op == "_competition_tools" and result.get("ok"):
                    result["tools"].append({"type": "function", "function": {
                        "name": "safe_stop", "description": "Stop the simulation immediately.",
                        "parameters": {"type": "object", "properties": {"reason": {"type": "string"}},
                                       "required": ["reason"], "additionalProperties": False}}})
                return result
            if op == "_mode":
                return dict(ok=True, mode=self.mode, profile=self.profile)
            if op == "_verdict":
                return dict(ok=True, mode=self.mode, profile=self.profile, task_id=self.process.task_id,
                            task_verified=False, evidence_ids=[], placement=None,
                            safety_stop=self.process.reason, reason_code="SimulationStateUncertain",
                            grasp_attempts=self.process.attempts)
            return {**failure("SimulationStateUncertain"), "status": "aborted",
                    "safety_stop": self.process.reason, "verified": False}
