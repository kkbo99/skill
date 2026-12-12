"""Life-task mission layer: one skill catalog and ordering rule shared by every backend."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from dexdemo.toolbox import LocalTool, Toolbox

MISSION = Path(__file__).resolve().parents[1] / "config/life/mission.json"
OPTIONAL = frozenset(json.loads(MISSION.read_text(encoding="utf-8"))["optional"])
MAX_FAILURES = 2
MOTIONS = frozenset({"OpenLid", "PickObject", "PlaceObject", "WipeSurface", "HangCloth", "MoveBase"})
REPORTS = frozenset({"CheckReach", "ObserveScene", "SkipItem", "VerifyMission"})

# Calls refused before any attempt. They are ordering mistakes and say nothing about the target.
MISORDERED = frozenset({"UnknownBin", "UnknownItem", "HandOccupied", "TaskReceiverMismatch",
                        "VerifiedPayloadRequired", "ReachCheckRequired"})


def next_action(scene):
    """Choose the next skill from the latest observation, or None once the mission was reported.

    Bins come first, then tableware, wiping and hanging. A target that failed MAX_FAILURES times is
    skipped so that the remaining work continues. Reaching is checked before an item is picked or
    placed, and the base moves first when the item is out of reach.
    """
    if scene["reported"]:
        return None
    holding = scene["holding"]
    if holding == "unknown":
        # A fresh observation either resolves the hand or leaves nothing safe to do.
        return None if scene["observed"] else ("ObserveScene", {})
    spent = {key for key, count in scene["failures"].items() if count >= MAX_FAILURES}
    cloth = scene["cloth"]

    def within_reach(name, action):
        state = scene["reach"].get(name)
        return (action if state == "ready" else
                ("MoveBase" if state == "move" else "CheckReach", {"instance": name}))

    if holding not in ("nothing", cloth["id"]):
        if holding in spent:
            return "VerifyMission", {}
        return within_reach(holding, ("PlaceObject", {
            "instance": holding, "receiver": scene["items"][holding]["goal"]}))
    wipe = "table_clean" in scene["goals"] and not scene["clean"] and "WipeSurface" not in spent
    hang = "cloth_hung" in scene["goals"] and not cloth["hung"]
    if holding == cloth["id"]:
        if wipe:
            return "WipeSurface", {}
        # Hanging is also the only way to put the cloth down.
        return ("VerifyMission", {}) if "HangCloth" in spent else ("HangCloth", {})
    todo = [(name, item) for name, item in scene["items"].items()
            if name in scene["goals"] and item["at"] != item["goal"] and name not in scene["skipped"]]
    for name, item in sorted(todo, key=lambda row: row[1]["goal"] not in scene["lids"]):
        goal = item["goal"]
        if name in spent or goal in spent:
            return "SkipItem", {"instance": name}
        if scene["lids"].get(goal) is False:
            return "OpenLid", {"receiver": goal}
        return within_reach(name, ("PickObject", {"instance": name}))
    if not (wipe or hang) or cloth["id"] in spent:
        return "VerifyMission", {}
    return within_reach(cloth["id"], ("PickObject", {"instance": cloth["id"]}))


class LifeTools(Toolbox):
    """Mission bookkeeping. A backend adds the motions and the measured state."""

    operations = moving_operations = MOTIONS
    evidence_level = None
    recovery_operations = frozenset({"ObserveScene"})

    def setup_mission(self):
        self.failures = Counter()
        self.trouble = {}
        self.skipped = []
        self.reach = {}
        self.reported = self.observed = False
        for tool in (self.CheckReach, self.ObserveScene, self.SkipItem, self.VerifyMission):
            self.registry.register(tool.__name__, LocalTool(tool))
        cloth = self.rules["cleaning_sequence"][0]["object"]
        goals = self.rules["receiver_by_instance"]
        self.begin_mission()
        self.choices = {"instance": [*goals, cloth], "receiver": sorted(set(goals.values()))}

    # A backend implements these from its own state, never from commanded actions, and also
    # snapshot(), the raw state behind a judgement.
    def measure(self):
        """Return what can be observed now. None means it cannot be told.

        at: {instance: receiver, 'hand' or 'table'}, lids, clean, cloth_hung, hand: names of what the
        robot holds or touches, why: {goal: reason it is not met}.
        """
        raise NotImplementedError

    def resolve_hand(self):
        """Re-observe an uncertain hand. Leave it unknown when the backend cannot tell."""

    def assess_reach(self, instance):
        """Return a failure reason or None, and 'ready' or 'move' for the next action on an item."""
        raise NotImplementedError

    def CheckReach(self, *, instance):
        """Decide whether the next pick or place of an item works from here or the base must move first."""
        if instance not in self.choices["instance"]:
            return dict(ok=False, reason="UnknownItem")
        reason, state = self.assess_reach(instance)
        self.reach.pop(instance, None)
        if reason is None:
            self.reach[instance] = state
        return dict(ok=reason is None, reason=reason, reach=state)

    def is_verified(self, name):
        return name in MOTIONS or name == "VerifyMission"

    def scene_report(self):
        state = self.measure()
        holding = self.world.holding
        if holding == "object":
            holding = self.world.tool_id or "unknown"
        return dict(items={name: {"at": state["at"][name], "goal": goal}
                           for name, goal in self.rules["receiver_by_instance"].items()},
                    lids=state["lids"], clean=state["clean"], holding=holding,
                    goals=list(self.goals),
                    cloth={"id": self.rules["cleaning_sequence"][0]["object"],
                           "hung": state["cloth_hung"]},
                    failures=dict(self.failures), reach=dict(self.reach), skipped=list(self.skipped),
                    observed=self.observed, reported=self.reported)

    def ObserveScene(self):
        """Report item locations and goals, lids, cleaning state, held object and past failures."""
        self.resolve_hand()
        return dict(ok=True)

    def SkipItem(self, *, instance):
        """Set aside one item that has failed, or whose bin has failed to open, so other work can go on."""
        goal = self.rules["receiver_by_instance"].get(instance)
        if goal is None:
            return dict(ok=False, reason="UnknownItem")
        if not self.failures[instance] and not self.failures[goal]:
            return dict(ok=False, reason="SkipRequiresFailure")
        if instance not in self.skipped:
            self.skipped.append(instance)
        return dict(ok=True)

    def begin_mission(self, goals=None):
        """Start a task with its own goals, by default everything not optional. Earlier failures do not carry over."""
        known = [*self.rules["receiver_by_instance"], "table_clean", "cloth_hung", "hand_empty"]
        goals = [name for name in known if name not in OPTIONAL] if goals is None else goals
        if not isinstance(goals, list) or not goals or not all(g in known for g in goals):
            raise ValueError("UnknownGoal")
        self.goals = list(dict.fromkeys([*goals, "hand_empty"]))
        self.failures.clear()
        self.trouble.clear()
        self.skipped.clear()
        self.reach.clear()
        self.reported = self.observed = False

    def judge(self):
        """Score every goal from a fresh measurement and save the state it was based on."""
        state = self.measure()
        receivers = self.rules["receiver_by_instance"]
        cloth = self.rules["cleaning_sequence"][0]["object"]
        facts = {name: state["at"][name] == goal for name, goal in receivers.items()}
        facts.update(table_clean=state["clean"], cloth_hung=state["cloth_hung"],
                     hand_empty=None if state["hand"] is None else not state["hand"])
        causes = {name: (name, goal) for name, goal in receivers.items()}
        causes.update(table_clean=("WipeSurface", cloth), cloth_hung=("HangCloth", cloth),
                      hand_empty=("HangCloth",))
        goals = {}
        for name in self.goals:
            done = facts[name]
            row = goals[name] = {"status": "unknown" if done is None else "done" if done else "not_done"}
            if not done:
                row["observed"] = state["why"].get(name)
                row["last_failure"] = next((self.trouble[c] for c in causes[name] if c in self.trouble), None)
        complete = all(row["status"] == "done" for row in goals.values())
        record = dict(task_id=self.task.task_id, mode=self.mode, evidence_level=self.evidence_level,
                      goals=goals, state=state, snapshot=self.snapshot())
        raw = json.dumps(record, allow_nan=False, ensure_ascii=False, indent=1).encode()
        digest = sha256(raw).hexdigest()
        folder = Path(self.output) / "verdicts"
        folder.mkdir(exist_ok=True)
        path = folder / f"{digest[:16]}.json"
        path.write_bytes(raw)
        return dict(goals=goals, complete=complete, evidence_level=self.evidence_level,
                    progress=f"{sum(r['status'] == 'done' for r in goals.values())}/{len(goals)}",
                    evidence_id="ev_verdict_" + digest[:16], record=f"verdicts/{path.name}", sha256=digest)

    def VerifyMission(self):
        """Check every goal of this task against the measured scene. Call this last."""
        verdict = self.judge()
        self.reported = True
        return dict(ok=verdict["complete"], reason=None if verdict["complete"] else "MissionIncomplete", **verdict)

    def dispatch_motion(self, req, spec, plugin):
        return super().dispatch(req, spec, plugin)

    def dispatch(self, req, spec, plugin):
        self.observed = req.name == "ObserveScene"
        if req.name != "VerifyMission":
            self.reported = False
        if req.name in REPORTS:
            result = Toolbox.dispatch(self, req, spec, plugin)
        else:
            result = self.dispatch_motion(req, spec, plugin)
            # Every motion invalidates earlier reach checks. A finished move is ready by construction.
            self.reach.clear()
            if req.name == "MoveBase" and result["ok"]:
                self.reach[req.args["instance"]] = "ready"
        if req.name in MOTIONS or req.name == "CheckReach":
            target = req.args.get("instance") or req.args.get("receiver") or req.name
            if result["ok"]:
                self.trouble.pop(target, None)
            elif result.get("reason") not in MISORDERED:
                trial = result.get("data", {}).get("diagnostics", {}).get("trial") or {}
                self.trouble[target] = dict(skill=req.name, reason=result.get("reason"),
                                            phase=trial.get("final_phase"),
                                            evidence_id="ev_" + self.task.operation_id)
                self.failures[target] += 1
                result["retryable"] = self.failures[target] < MAX_FAILURES
        result.setdefault("data", {})["scene"] = self.scene_report()
        return result
