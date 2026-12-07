"""Hardware abstraction. Skills never talk to an adapter's motion methods directly:
every motion goes through dexdemo.safety.SafetyGateway."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Callable


@dataclass(frozen=True)
class Joint:
    position: float
    velocity: float = 0.0
    effort: float | None = None          # None: the hardware reports no effort


@dataclass(frozen=True)
class RobotState:
    stamp: float                         # time.monotonic() of the OLDEST required reading
    connected: bool
    joints: dict[str, Joint] = field(default_factory=dict)
    tcp: tuple[float, float, float] | None = None   # tweezer tip in the base frame, metres
    estop_ok: bool | None = None         # None: no e-stop feedback
    detail: str = ""


@dataclass(frozen=True)
class Trajectory:
    joints: tuple[str, ...]
    times: tuple[float, ...]             # seconds from start, strictly increasing, >0
    points: tuple[tuple[float, ...], ...]


class AdapterError(RuntimeError):
    pass


class BaseRobotAdapter(ABC):
    mode: str

    @abstractmethod
    def connect(self) -> None: ...

    @abstractmethod
    def close(self) -> None: ...

    @abstractmethod
    def get_state(self) -> RobotState: ...

    @abstractmethod
    def plan_tcp_move(self, xyz: tuple[float, float, float], speed: float) -> Trajectory:
        """Straight tip motion at fixed orientation, as an arm joint trajectory. Moves nothing."""

    @abstractmethod
    def execute(self, group: str, trajectory: Trajectory, monitor: Callable[[], None]) -> None:
        """Run to completion, calling monitor() continuously. If monitor raises, stop and re-raise.
        Returning does NOT mean the target was reached; the gateway reads feedback for that."""

    @abstractmethod
    def stop(self) -> None:
        """Stop motion and hold position. Must not open the hand. Safe to call at any time."""
