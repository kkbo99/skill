"""Read-only BeingBeyond D1 telemetry through the vendor SDK (EDU line by default).

Never opens a device and never commands motion. The caller injects an already initialized
HeadArmRobot and DexHand; only their bound read methods are kept and no motion method is ever called.
This is not a security boundary: motion authority stays with Control and the safety gateway.

Both vendor SDKs expose the same read calls. The EDU line (D1 / D1 Plus / D1 Ultra, package
beingbeyond_d1_edu_sdk) and the older Beingbeyond_D1 repository (package beingbeyond_d1_sdk) share joint
names but not geometry or limits, so the edition must match the real robot.
"""
from dataclasses import dataclass
from math import isfinite
from time import monotonic
from types import MappingProxyType
from typing import Mapping

SIDES = ("left", "right")

# Revolute limits in radians, copied from the URDF each SDK wheel ships.
LIMITS = MappingProxyType({
    # beingbeyond_d1_edu_sdk 0.2.0 wheel, BeingBeyond_D1_edu/robot_right_hand.urdf (repo Beingbeyond_D1_edu, b2ef72c).
    "edu": MappingProxyType({
        "joint_1": (-2.61799, 2.61799),
        "joint_2": (-1.5708, 1.5708),
        "joint_3": (-1.5708, 1.5708),
        "joint_4": (-2.61799, 2.61799),
        "joint_5": (-1.74533, 1.48353),
        "joint_6": (-2.61799, 2.61799),
        "joint_7_head_yaw": (-2.0944, 2.0944),
        "joint_8_head_pitch": (-1.0472, 1.0472),
    }),
    # beingbeyond_d1_sdk 0.2.0, robot_right_hand.urdf (repo Beingbeyond_D1, 8d337e1).
    "standard": MappingProxyType({
        "joint_1": (-1.5708, 1.5708),
        "joint_2": (-1.5708, 1.5708),
        "joint_3": (-1.22173, 1.5708),
        "joint_4": (-2.61799, 2.61799),
        "joint_5": (-1.5708, 1.39626),
        "joint_6": (-2.61799, 2.61799),
        "joint_7_head_yaw": (-2.61799, 2.61799),
        "joint_8_head_pitch": (-1.309, 1.309),
    }),
})
# The user confirmed the real robots are D1 Plus units (EDU line).
DEFAULT_EDITION = "edu"
ARM = tuple(f"joint_{n}" for n in range(1, 7))
HAND_CHANNELS = 6
# Reading noise allowance before a value is flagged (assumption, not a vendor figure).
LIMIT_TOL = 0.01


@dataclass(frozen=True)
class D1Feedback:
    side: str
    edition: str
    started_at: float
    received_at: float
    # name -> (position rad, velocity rad/s). The SDK calls its velocity an approximation.
    joints: Mapping[str, tuple[float, float]]
    # SDK normalized hand command space, 0 = open. No calibrated radian mapping yet.
    hand: tuple[float, ...]
    # Names of readings outside the URDF limits or the hand's [0, 1] range, beyond LIMIT_TOL.
    out_of_limits: tuple[str, ...]
    # The SDK getters return no device timestamp or sequence number.
    device_stamp: None = None

    def sim_positions(self) -> dict[str, float]:
        """Arm angles under the joint names of dexdemo.simulation.d1_dual. The head is not simulated there.
        Names only: d1_dual currently builds its geometry from the standard-repo URDF."""
        return {f"{self.side}_j{name.removeprefix('joint_')}": self.joints[name][0] for name in ARM}


def _floats(values, size, what):
    try:
        out = tuple(values)
    except TypeError:
        raise ValueError(f"missing D1 {what}") from None
    if len(out) != size or any(type(v) is bool or not isinstance(v, (int, float)) or not isfinite(v)
                               for v in out):
        raise ValueError(f"invalid D1 {what}, expected {size} finite numbers")
    return tuple(float(v) for v in out)


class D1SDKAdapter:
    """One D1 side. Reads never establish freshness: there is no device timestamp."""

    def __init__(self, head_arm, hand, side, edition=DEFAULT_EDITION):
        if side not in SIDES:
            raise ValueError(f"side must be one of {SIDES}")
        if edition not in LIMITS:
            raise ValueError(f"edition must be one of {tuple(LIMITS)}")
        limits = LIMITS[edition]
        names = tuple(head_arm.joint_names)
        if len(set(names)) != len(names) or set(names) != set(limits):
            raise ValueError(f"unexpected D1 joint names {names}")
        hand_side = getattr(hand, "hand_type", None)
        if hand_side is not None and hand_side != side:
            raise ValueError(f"{hand_side} hand injected on the {side} D1")
        self.side = side
        self.edition = edition
        self.limits = limits
        self.joint_names = names
        self._read_arm = head_arm.get_positions_and_velocities
        self._read_hand = hand.read_joint_pos

    def read(self) -> D1Feedback:
        started = monotonic()
        reply = self._read_arm()
        if not isinstance(reply, (tuple, list)) or len(reply) != 2:
            raise ValueError("D1 arm reply must be (positions, velocities)")
        q = _floats(reply[0], len(self.joint_names), "joint positions")
        dq = _floats(reply[1], len(self.joint_names), "joint velocities")
        hand = _floats(self._read_hand(), HAND_CHANNELS, "hand positions")
        received = monotonic()
        joints = dict(zip(self.joint_names, zip(q, dq)))
        flagged = [name for name, (value, _) in joints.items()
                   if not self.limits[name][0] - LIMIT_TOL <= value <= self.limits[name][1] + LIMIT_TOL]
        flagged += [f"hand_{i}" for i, value in enumerate(hand) if not -LIMIT_TOL <= value <= 1 + LIMIT_TOL]
        return D1Feedback(self.side, self.edition, started, received, MappingProxyType(joints), hand, tuple(flagged))
