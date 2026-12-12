"""State-machine backend for the life mission. It exercises the framework and proves no physics."""
import json
from pathlib import Path

from dexdemo.life import MISSION, MOTIONS, OPTIONAL, LifeTools


class LifeStop:
    def __init__(self, session):
        self.session = session
        self.latched = None

    def stop(self, reason):
        self.latched = str(reason)
        self.session.world.holding = "unknown"


class LifeMock(LifeTools):
    """State-machine world for exercising the framework. It has no geometry and proves no physics."""

    mode = "mock"
    evidence_level = "flow_only_no_physics"

    def __init__(self, output, faults=()):
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.rules = json.loads(MISSION.read_text(encoding="utf-8"))
        self.gw = LifeStop(self)
        self.faults = {}
        for fault in faults:
            self.add_fault(fault)
        goals = self.rules["receiver_by_instance"]
        self.at = dict.fromkeys(goals, "table")
        self.lids = dict.fromkeys(self.rules["bin_lid_joints"], False)
        self.clean = self.hung = False
        # Where the base must stand. It starts away from every item.
        self.base, waste = "start", self.lids
        self.stand = {name: "waste" if goal in waste else "tableware" for name, goal in goals.items()}
        super().__init__(self.output / "life.sqlite", [{n: getattr(self, n) for n in MOTIONS}])
        self.setup_mission()

    def add_fault(self, text):
        """SKILL:TARGET:COUNT[:uncertain]. TARGET is the skill name for a skill without arguments."""
        skill, target, count, *kind = text.split(":")
        if skill not in MOTIONS or int(count) < 1 or kind not in ([], ["uncertain"]):
            raise ValueError(f"invalid fault {text!r}")
        known = ({skill} if skill in ("WipeSurface", "HangCloth") else
                 set(self.rules["bin_lid_joints"]) if skill == "OpenLid" else
                 set(self.rules["receiver_by_instance"]) | ({"cloth"} if skill != "PlaceObject" else set()))
        if target not in known:
            raise ValueError(f"unknown fault target {target!r}")
        self.faults[skill, target] = [int(count), bool(kind)]

    def measure(self):
        holding = self.world.holding
        hand = None if holding == "unknown" else [self.world.tool_id] if holding == "object" else []
        return dict(at=dict(self.at), lids=dict(self.lids), clean=self.clean, cloth_hung=self.hung,
                    hand=hand, why={})

    def snapshot(self):
        return None                           # the measured state already is everything

    def resolve_hand(self):
        if self.world.holding == "unknown":
            held = [name for name, at in self.at.items() if at == "hand"]
            self.world.holding = "object" if held else "nothing"
            self.world.tool_id = held[0] if held else None

    def injected(self, skill, target):
        fault = self.faults.get((skill, target))
        if not fault or not fault[0]:
            return None
        fault[0] -= 1
        if skill == "PlaceObject":            # a failed placement drops the item on the table
            self.at[target] = "table"
            self.release()
        if fault[1]:
            self.world.holding = "unknown"
        return dict(ok=False, reason="InjectedFault")

    def take(self, instance):
        self.world.holding, self.world.tool_id = "object", instance

    def release(self):
        self.world.holding, self.world.tool_id = "nothing", None

    def assess_reach(self, instance):
        return None, "ready" if self.base == self.stand.get(instance, "cloth") else "move"

    def MoveBase(self, *, instance):
        """Drive the base to where the next pick or place of an item is within reach."""
        if self.reach.get(instance) != "move":
            return dict(ok=False, reason="ReachCheckRequired")
        if failed := self.injected("MoveBase", instance):
            return failed
        self.base = self.stand.get(instance, "cloth")
        return dict(ok=True)

    def OpenLid(self, *, receiver):
        """Open a waste bin lid with an empty hand."""
        if receiver not in self.lids:
            return dict(ok=False, reason="UnknownBin")
        if self.world.holding != "nothing":
            return dict(ok=False, reason="HandOccupied")
        if failed := self.injected("OpenLid", receiver):
            return failed
        self.lids[receiver] = True
        return dict(ok=True)

    def PickObject(self, *, instance):
        """Pick one item, or the cloth, from where it lies."""
        cloth = instance == self.rules["cleaning_sequence"][0]["object"]
        if not cloth and instance not in self.at:
            return dict(ok=False, reason="UnknownItem")
        if self.world.holding != "nothing":
            return dict(ok=False, reason="HandOccupied")
        if self.base != self.stand.get(instance, "cloth"):
            return dict(ok=False, reason="OutOfReach")
        if failed := self.injected("PickObject", instance):
            return failed
        if cloth:
            self.hung = False
        else:
            self.at[instance] = "hand"
        self.take(instance)
        return dict(ok=True)

    def PlaceObject(self, *, instance, receiver):
        """Release the held item into its assigned receiver. A bin must be open."""
        if self.rules["receiver_by_instance"].get(instance) != receiver:
            return dict(ok=False, reason="TaskReceiverMismatch")
        if self.at[instance] != "hand":
            return dict(ok=False, reason="VerifiedPayloadRequired")
        if self.lids.get(receiver) is False:
            return dict(ok=False, reason="LidOpeningRequired")
        if failed := self.injected("PlaceObject", instance):
            return failed
        self.at[instance] = receiver
        self.release()
        return dict(ok=True)

    def holds_cloth(self):
        return self.world.holding == "object" and self.world.tool_id not in self.at

    def WipeSurface(self):
        """Sweep the debris into the collector with the held cloth, once every wanted item is stored or skipped."""
        pending = [name for name, goal in self.rules["receiver_by_instance"].items()
                   if self.at[name] != goal and name not in self.skipped
                   and (name in self.goals or name not in OPTIONAL)]
        if pending:
            return dict(ok=False, reason="CleaningPrerequisitesIncomplete", pending=pending)
        if not self.holds_cloth():
            return dict(ok=False, reason="NoVerifiedClothGrasp")
        if failed := self.injected("WipeSurface", "WipeSurface"):
            return failed
        self.clean = True
        return dict(ok=True)

    def HangCloth(self):
        """Hang the held cloth on its rack."""
        if not self.holds_cloth():
            return dict(ok=False, reason="NoVerifiedClothGrasp")
        if failed := self.injected("HangCloth", "HangCloth"):
            return failed
        self.hung = True
        self.release()
        return dict(ok=True)
