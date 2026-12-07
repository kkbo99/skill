from dataclasses import asdict, dataclass, field
from time import monotonic
from uuid import uuid4


@dataclass
class TaskContext:
    task_id: str = field(default_factory=lambda: uuid4().hex)
    target: dict | None = None
    placement: dict | None = None
    attempts: int = 0
    operation_id: str | None = None


@dataclass
class WorldState:
    holding: str = "nothing"
    tip_offset: tuple | None = None
    revision: int = 0
    tool_id: str | None = None
    evidence_id: str | None = None

    def snapshot(self, state, held, max_age, latched, scene):
        fresh = state.connected and 0 <= monotonic() - state.stamp <= max_age and not latched
        tool = "unknown"
        if fresh and held is not None and self.holding != "unknown":
            tool = ("verified" if self.evidence_id else "candidate") if held else "none"
        payload = {"nothing": "none", "maybe": "maybe", "object": "verified"}
        return {"revision": self.revision, "robot": asdict(state), "fresh": bool(fresh),
                "held_tool": tool, "tool_id": self.tool_id if tool == "verified" else None,
                "evidence_id": self.evidence_id if tool == "verified" else None,
                "nominal_to_tip": self.tip_offset if held and fresh else None,
                "payload": payload.get(self.holding, "unknown") if fresh else "unknown",
                "scene_revision": scene.revision if scene else None}
