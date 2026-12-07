"""Configuration: four YAML files in one directory. null means "not configured"."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any

import yaml

FILES = ("robot", "controllers", "poses", "perception")


class NotConfigured(RuntimeError):
    pass


class Config:
    def __init__(self, directory: str | Path):
        self.dir = Path(directory)
        self.data = {n: yaml.safe_load((self.dir / f"{n}.yaml").read_text("utf-8")) or {} for n in FILES}
        self.mode = self.data["robot"].get("mode")
        if self.mode not in ("mock", "real"):
            raise NotConfigured(f"{self.dir}/robot.yaml: mode must be mock or real")

    @classmethod
    def load(cls, directory: str | None = None) -> "Config":
        default = Path(__file__).resolve().parent.parent / "config" / "mock"
        return cls(directory or os.environ.get("DEXDEMO_CONFIG") or default)

    def get(self, path: str, default: Any = None) -> Any:
        node: Any = self.data
        for key in path.split("."):
            if not isinstance(node, dict) or node.get(key) is None:
                return default
            node = node[key]
        return node

    def require(self, path: str) -> Any:
        value = self.get(path)
        if value is None or value == [] or value == {}:
            raise NotConfigured(f"{path} is not configured in {self.dir}")
        return value

    def dimensions(self) -> dict:
        """Kinematic DOF, observed joint count and independent command axes are distinct."""
        hand = self.get("robot.hand.joints")
        active = self.get("robot.hand.actuated_joints")
        return {"hand_dof": self.require("robot.hand.dof"), "arm_dof": self.get("robot.arm.dof"),
                "hand_feedback": len(hand) if hand else None, "hand_actuators": len(active) if active else None}

    def hand_actions(self) -> tuple[str, ...]:
        feedback = self.require("robot.hand.joints")
        active = self.require("robot.hand.actuated_joints")
        dof = self.require("robot.hand.dof")
        if (not isinstance(dof, int) or not 0 < dof <= len(feedback)
                or len(set(feedback)) != len(feedback) or len(set(active)) != len(active)
                or not set(active) <= set(feedback)
                or set(feedback).intersection(self.get("robot.arm.joints", []))):
            raise NotConfigured("invalid hand DOF, feedback or actuator mapping")
        return tuple(active)

    def digest(self) -> str:
        h = hashlib.sha256()
        for n in FILES:
            h.update((self.dir / f"{n}.yaml").read_bytes())
        return h.hexdigest()
