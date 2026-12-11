"""A fake robot with injected faults. Software evidence only, it says nothing about real hardware."""
import time

import pytest

from dexdemo.adapters.base import AdapterError, BaseRobotAdapter, Joint, RobotState
from dexdemo.config import Config, NotConfigured
from dexdemo.manipulation import Manipulator, grasp_evidence
from dexdemo.safety import SafetyGateway

ARM, BASE = ("a1", "a2"), ("x", "y")
HAND = ("thumb", "yaw", "index", "middle", "ring", "pinky")
PHASES = ("settle", "transit", "approach", "close", "confirm", "lift", "hold")


class Path:
    def __init__(self, start, goal, duration=1.0):
        self.start, self.goal, self.duration = start, goal, duration

    def at(self, t):
        u = min(1.0, t / self.duration)
        return tuple(a + (b - a) * u for a, b in zip(self.start, self.goal))


class FakeConfig(Config):
    def __init__(self, sensing=True):
        limit = {"lower": -2.0, "upper": 2.0, "velocity": 5.0, "effort": 4.0}
        self.dir, self.mode = "fake", "mock"
        self.data = {"robot": {
            "arm": {"joints": list(ARM), "position_tolerance": .02},
            "base": {"joints": list(BASE), "position_tolerance": .02},
            "hand": {"dof": 6, "joints": list(HAND), "actuated_joints": list(HAND), "position_tolerance": .1,
                     "grasp_sensing": {"thumb": ["thumb"], "fingers": list(HAND[2:]), "min_effort": .02}
                     if sensing else None},
            "limits": {"joints": dict.fromkeys(ARM + BASE + HAND, limit),
                       "workspace": {"min": [-1, -1, -1], "max": [1, 1, 1]}, "tcp_speed": 1.0},
            "safety": {"state_max_age_s": .3, "tool_slip_samples": 3, "verified_skills": ["life_pick", "life_base"]}}}


class Authority:
    denied = None

    def refusal(self, level, source):
        return self.denied


class FakeRobot(BaseRobotAdapter):
    mode = "mock"

    def __init__(self):
        self.q = dict.fromkeys(ARM + BASE + HAND, 0.0)
        self.connected, self.estop, self.age, self.effort = True, True, 0.0, 0.1
        self.broken = self.jammed = self.stop_fails = False
        self.overload = None
        self.moves, self.stops, self.faults = [], 0, {}

    def connect(self): pass
    def close(self): pass
    def plan_tcp_move(self, xyz, speed): raise AdapterError("unused")

    def get_state(self):
        if self.broken:
            raise AdapterError("no answer")
        effort = self.effort if self.q["index"] > .4 else 0.0      # fingers press only when closed
        joints = {n: Joint(q, 0.0, self.overload if self.overload and n == "index" else effort if n in HAND else 0.0)
                  for n, q in self.q.items()}
        return RobotState(time.monotonic() - self.age, self.connected, joints, (0, 0, 0), self.estop)

    def execute(self, group, trajectory, monitor):
        self.moves.append(group)
        for i, point in enumerate(trajectory.points):
            if not (self.jammed and group in ("arm", "base")):
                self.q.update(zip(trajectory.joints, point))
            if i == len(trajectory.points) // 2 and len(self.moves) in self.faults:
                self.faults.pop(len(self.moves))()
            monitor()

    def stop(self):
        self.stops += 1
        if self.stop_fails:
            raise AdapterError("stop failed")


@pytest.fixture
def rig():
    robot, config = FakeRobot(), FakeConfig()
    gateway = SafetyGateway(robot, config, Authority())
    return robot, gateway, Manipulator(gateway, config)


def plan():
    return dict(opening=(0.1,) * 6, transit=Path((0, 0), (.3, .3)), approach=Path((.3, .3), (.4, .4)),
                lift=Path((.4, .4), (.4, .6)), finger_closure=Path((.1,) * 6, (.6,) * 6),
                tcp_targets=dict.fromkeys(("transit", "approach", "lift"), (0, 0, 0)))


def set_(target, **values):
    return lambda: [setattr(target, k, v) for k, v in values.items()]


FAULTS = {
    "disconnected": (dict(connected=False), "communication_lost"),
    "no answer": (dict(broken=True), "communication_lost"),
    "stale": (dict(age=1.0), "state_stale"),
    "estop pressed": (dict(estop=False), "estop_active"),
    "estop unknown": (dict(estop=None), "estop_feedback_missing"),
    "overload": (dict(overload=9.0), "effort_limit"),
}


def test_a_sound_pick_runs_every_phase_through_the_gateway(rig):
    robot, gateway, hand = rig
    result = hand.pick(plan())
    assert result == dict(ok=True, reason=None, phase="hold", stopped=None)
    assert robot.moves == ["hand", "arm", "arm", "hand", "hand", "arm", "hand"]
    assert gateway.tool_expected and not robot.stops


@pytest.mark.parametrize("phase", PHASES)
@pytest.mark.parametrize("fault", FAULTS)
def test_any_fault_in_any_phase_stops_and_never_opens_the_hand(rig, phase, fault):
    robot, gateway, hand = rig
    number = PHASES.index(phase) + 1
    seen = {}
    values, reason = FAULTS[fault]

    def strike():
        set_(robot, **values)()
        seen.update(robot.q)

    robot.faults[number] = strike
    result = hand.pick(plan())
    assert not result["ok"] and reason in result["reason"] and result["phase"] == phase
    assert robot.stops and gateway.latched and len(robot.moves) == number
    assert {n: robot.q[n] for n in HAND} == {n: seen[n] for n in HAND}
    # Even after the fault clears, nothing moves until an operator resets the stop.
    set_(robot, connected=True, broken=False, age=0.0, estop=True, overload=None)()
    assert not hand.pick(plan())["ok"] and not hand.drive(Path((0, 0), (.1, 0)))["ok"]
    assert len(robot.moves) == number


def test_losing_authorisation_stops_the_motion(rig):
    robot, gateway, hand = rig
    robot.faults[6] = set_(gateway.auth, denied="expired")
    result = hand.pick(plan())
    assert "authorisation lost" in result["reason"] and result["phase"] == "lift" and robot.stops


def test_a_stop_that_fails_still_locks_out_further_motion(rig):
    robot, gateway, hand = rig
    robot.stop_fails = True
    robot.faults[2] = set_(robot, estop=False)
    assert hand.pick(plan())["stopped"] == "estop_active" and gateway.latched


def test_a_robot_that_does_not_follow_is_stopped(rig):
    robot, gateway, hand = rig
    robot.jammed = True
    result = hand.pick(plan())
    assert "tracking_error: arm" in result["reason"] and result["phase"] == "transit"
    assert robot.stops and "hand" not in robot.moves[1:]


@pytest.mark.parametrize("effort,reason", [(0.0, "GraspMissed"), (.01, "GraspMissed"), (None, "GraspUnconfirmed")])
def test_without_proof_of_a_grasp_nothing_is_lifted(rig, effort, reason):
    robot, gateway, hand = rig
    robot.effort = effort
    result = hand.pick(plan())
    assert result["reason"] == reason and result["phase"] == "confirm"
    assert len(robot.moves) == 5 and robot.q["index"] == .6      # no lift, and the fingers stay closed


@pytest.mark.parametrize("effort", [0.0, None])
def test_losing_the_object_stops_the_lift(rig, effort):
    robot, gateway, hand = rig
    robot.faults[6] = set_(robot, effort=effort)
    result = hand.pick(plan())
    assert "tool_slipped" in result["reason"] and result["phase"] == "lift"
    assert robot.stops and robot.q["index"] == .6


def test_losing_the_object_stops_the_base(rig):
    robot, gateway, hand = rig
    assert hand.pick(plan())["ok"]
    robot.faults[8] = set_(robot, effort=0.0)
    result = hand.drive(Path((0, 0), (.1, 0)))
    assert "tool_slipped" in result["reason"] and robot.stops and robot.q["index"] == .6


def test_a_joint_resting_a_hair_past_its_limit_can_still_start_a_pick(rig):
    robot, _, hand = rig
    limits = hand.config.require("robot.limits.joints")
    limits["index"] = dict(limits["index"], lower=0.0)
    robot.q["index"] = -1e-6
    start = (0.0,) * 6
    assert hand.pick(dict(plan(), opening=start, finger_closure=Path(start, (.6,) * 6)))["ok"]


def test_a_hand_that_holds_something_does_not_start_another_pick(rig):
    robot, gateway, hand = rig
    assert hand.pick(plan())["ok"]
    moves = len(robot.moves)
    assert "already_holding" in hand.pick(plan())["reason"]
    assert len(robot.moves) == moves and robot.q["index"] == .6


def test_unsafe_requests_are_refused_before_any_motion(rig):
    robot, gateway, hand = rig
    assert "velocity_limit" in hand.drive(Path((0, 0), (1.9, 0), .1))["reason"]
    assert "joint_limit" in hand.drive(Path((0, 0), (3, 0), 10))["reason"]
    outside = plan()
    outside["tcp_targets"]["transit"] = (5, 0, 0)
    assert "outside_workspace" in hand.pick(outside)["reason"] and robot.moves == ["hand"]


def test_a_grasp_cannot_be_confirmed_without_calibration():
    robot = FakeRobot()
    robot.q["index"] = .6
    assert grasp_evidence(robot.get_state(), FakeConfig()) == "held"
    assert grasp_evidence(robot.get_state(), FakeConfig(sensing=False)) == "unknown"


def test_simulation_authorisation_cannot_move_another_robot():
    pytest.importorskip("mujoco")
    from dexdemo.adapters.mujoco import SimulationConfig, simulation_gateway
    with pytest.raises(NotConfigured):
        simulation_gateway(FakeRobot(), SimulationConfig({}))
    with pytest.raises(NotConfigured):
        simulation_gateway(FakeRobot(), FakeConfig())
