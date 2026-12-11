"""Hand-centred motions shared by simulation and real robots.

Nothing here knows a robot model. Every motion goes through the safety gateway, and every decision
uses only feedback that a real robot could report, never simulation truth.
"""
import numpy as np

from dexdemo.adapters.base import Trajectory
from dexdemo.config import NotConfigured
from dexdemo.hand import smooth_trajectory
from dexdemo.safety import Rejected, SafetyStop

PICK_LEVEL, BASE_LEVEL = 9, 10
CONFIRM_S, HOLD_S = 0.501, 3.15


def grasp_evidence(state, config):
    """'held', 'missed' or 'unknown', from drive efforts. Finger positions cannot tell them apart."""
    sensing = config.get("robot.hand.grasp_sensing")
    if not sensing:
        return "unknown"

    def pressing(names):
        efforts = [state.joints[n].effort if n in state.joints else None for n in names]
        return None if not efforts or None in efforts else max(map(abs, efforts)) >= sensing["min_effort"]

    thumb, fingers = pressing(sensing["thumb"]), pressing(sensing["fingers"])
    if thumb is None or fingers is None:
        return "unknown"
    return "held" if thumb and fingers else "missed"


class Manipulator:
    """Runs motions in named phases. A failure says which phase it happened in and never opens the hand."""

    def __init__(self, gateway, config, source="agent"):
        self.gw, self.config, self.source = gateway, config, source
        self.phase = None
        gateway.tool_held = lambda state: grasp_evidence(state, config) == "held"

    def names(self, group):
        return self.config.hand_actions() if group == "hand" else tuple(self.config.require(f"robot.{group}.joints"))

    def send(self, phase, group, trajectory, skill, level, target=None):
        self.phase = phase
        return self.gw.execute(group, trajectory, skill=skill, level=level, source=self.source,
                               tcp_target=target)

    def follow(self, phase, group, path, skill, level, target=None, rate_hz=50.0):
        """Follow a timed joint path and require feedback to confirm where it ended."""
        times = np.unique(np.r_[np.arange(1, np.ceil(path.duration * rate_hz)) / rate_hz, path.duration])
        points = tuple(tuple(map(float, path.at(t))) for t in times)
        names = self.names(group)
        state = self.send(phase, group, Trajectory(names, tuple(map(float, times)), points), skill, level, target)
        self.arrived(state, group, names, points[-1])

    def arrived(self, state, group, names, goal):
        error = max(abs(state.joints[n].position - q) for n, q in zip(names, goal))
        if error > float(self.config.require(f"robot.{group}.position_tolerance")):
            self.gw.stop(f"tracking_error: {group} {error:.4f}")
            raise SafetyStop(self.gw.latched)

    def finish(self, action):
        """Run an action and turn every refusal or stop into a reported failure."""
        self.phase = None
        try:
            reason = action()
        except SafetyStop as exc:
            reason = f"SafetyStop: {exc}"
        except (Rejected, NotConfigured) as exc:
            reason = f"MotionRejected: {exc}"
        return dict(ok=reason is None, reason=reason, phase=self.phase, stopped=self.gw.latched)

    def pick(self, plan, *, close=True):
        """Reach, close, check the grasp by feedback and only then lift. Without proof nothing is lifted."""
        return self.finish(lambda: self._pick(plan, close))

    def _pick(self, plan, close):
        if self.gw.tool_expected:             # reaching starts by opening the hand
            raise Rejected("already_holding")
        hand, limits = self.names("hand"), self.config.require("robot.limits.joints")
        velocity = [limits[n]["velocity"] for n in hand]
        state = self.gw.check_live()
        missing = [n for n in hand if n not in state.joints]
        if missing:
            raise Rejected(f"no feedback for {missing}")
        # A joint resting on its limit can read a hair beyond it, which is not a legal command.
        start = [float(np.clip(state.joints[n].position, limits[n]["lower"], limits[n]["upper"])) for n in hand]
        opening = list(map(float, plan["opening"]))
        state = self.send("settle", "hand", smooth_trajectory(hand, start, opening, velocity, min_s=0.25),
                          "life_pick", PICK_LEVEL)
        self.arrived(state, "hand", hand, opening)
        targets = plan["tcp_targets"]
        for phase in ("transit", "approach"):
            self.follow(phase, "arm", plan[phase], "life_pick", PICK_LEVEL, targets[phase])
        closure = plan["finger_closure"]
        steps = range(1, 28)
        command = tuple(map(float, closure.at(1.0 if close else 0.0)))
        points = (tuple(tuple(map(float, closure.at(k / 27))) for k in steps) if close
                  else tuple(command for _ in steps))
        self.send("close", "hand", Trajectory(hand, tuple(0.55 * k / 27 for k in steps), points),
                  "life_pick", PICK_LEVEL)
        state = self.send("confirm", "hand", Trajectory(hand, (CONFIRM_S,), (command,)), "life_pick", PICK_LEVEL)
        evidence = grasp_evidence(state, self.config)
        if evidence != "held":
            return "GraspMissed" if evidence == "missed" else "GraspUnconfirmed"
        self.gw.tool_expected = True          # from here on, losing the object stops the robot
        self.follow("lift", "arm", plan["lift"], "life_pick", PICK_LEVEL, targets["lift"])
        self.send("hold", "hand", Trajectory(hand, (HOLD_S,), (command,)), "life_pick", PICK_LEVEL)

    def drive(self, path):
        """Move the base along a timed path. A held object stays monitored on the way."""
        return self.finish(lambda: self.follow("drive", "base", path, "life_base", BASE_LEVEL))
