"""Control-local contracts. No robot driver or model SDK imports."""
from dataclasses import dataclass
from typing import Callable, Protocol, TypedDict


@dataclass(frozen=True)
class SkillRequest:
    name: str
    args: dict
    source: str
    request_id: str


class SkillResult(TypedDict):
    schema_version: str
    skill: str
    operation_id: str
    status: str
    mode: str
    verification_level: str
    verified: bool
    retryable: bool
    reason_code: str | None
    world_revision: int
    evidence_ids: list[str]
    data: dict


@dataclass(frozen=True)
class ValidatedPlan:
    operation_id: str
    plan_id: str


class RobotSkill(Protocol):
    def describe(self) -> "SkillSpec": ...
    def check(self, snapshot: dict, request: SkillRequest) -> None: ...
    def plan(self, observe_and_plan: Callable, request: SkillRequest) -> dict: ...
    def execute(self, execute_checked: Callable, plan: ValidatedPlan) -> dict: ...
    def verify(self, observe: Callable, result: dict) -> dict: ...


@dataclass(frozen=True)
class SkillSpec:
    """The contract of one skill. Every skill stops the same way: the gateway halts motion, holds
    position without opening the hand, and latches until an operator restarts control."""
    description: str
    params: dict
    pre: str
    post: str
    success: str
    failures: tuple[str, ...]
    max_s: float
    retry: bool
    moves: bool = False


class SkillFailure(Exception):
    def __init__(self, reason: str, **data):
        super().__init__(reason)
        self.reason, self.data = reason, data


