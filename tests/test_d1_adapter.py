"""D1 read-only adapter against fake SDK objects. Evidence level: Mock only, no device."""
import math

import pytest

from dexdemo.adapters.d1 import ARM, LIMITS, D1SDKAdapter

# Head first, as an order the adapter must not assume.
NAMES = ["joint_7_head_yaw", "joint_8_head_pitch", *ARM]
MOTION = {"set_positions", "set_profile", "wait_until_reached", "set_joint_pos", "open_hand",
          "half_close_hand", "gesture_dance", "set_speed", "set_torque", "close", "close_can"}


class Strict:
    """Any attribute that is not declared raises, and motion calls are counted."""
    calls: list

    def __getattr__(self, name):
        if name in MOTION:
            def record(*args, **kwargs):
                self.calls.append(name)
            return record
        raise AssertionError(f"adapter touched {name}")


class HeadArm(Strict):
    def __init__(self):
        self.calls = []
        self.joint_names = list(NAMES)
        self.q = [0.1 * i for i in range(8)]
        self.dq = [0.0] * 8

    def get_positions_and_velocities(self):
        return list(self.q), list(self.dq)


class Hand(Strict):
    def __init__(self, side="right"):
        self.calls = []
        self.hand_type = side
        self.value = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]

    def read_joint_pos(self):
        return list(self.value)


def test_reads_by_name_and_never_moves():
    arm, hand = HeadArm(), Hand()
    reader = D1SDKAdapter(arm, hand, "right")
    frame = reader.read()
    assert frame.joints["joint_7_head_yaw"] == (0.0, 0.0)
    assert frame.joints["joint_1"][0] == pytest.approx(0.2)
    assert frame.sim_positions() == pytest.approx({f"right_j{n}": 0.1 * (n + 1) for n in range(1, 7)})
    assert frame.hand == (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
    assert frame.out_of_limits == () and frame.device_stamp is None
    assert frame.received_at >= frame.started_at
    assert arm.calls == [] and hand.calls == []
    assert not any(hasattr(reader, name) for name in MOTION | {"execute", "stop"})
    assert not any(isinstance(v, Strict) for v in vars(reader).values())


def test_frame_is_a_copy():
    arm = HeadArm()
    reader = D1SDKAdapter(arm, Hand(), "right")
    frame = reader.read()
    arm.q[2] = 9.0
    assert frame.joints["joint_1"][0] == pytest.approx(0.2)
    with pytest.raises(TypeError):
        frame.joints["joint_1"] = (0.0, 0.0)


def test_left_side_names():
    frame = D1SDKAdapter(HeadArm(), Hand("left"), "left").read()
    assert set(frame.sim_positions()) == {f"left_j{n}" for n in range(1, 7)}


@pytest.mark.parametrize("names", [NAMES[:-1], [*NAMES[:-1], "joint_1"], [*NAMES[:-1], "joint_9"]])
def test_rejects_unexpected_joint_names(names):
    arm = HeadArm()
    arm.joint_names = names
    with pytest.raises(ValueError):
        D1SDKAdapter(arm, Hand(), "right")


def test_rejects_wrong_side():
    with pytest.raises(ValueError):
        D1SDKAdapter(HeadArm(), Hand("left"), "right")
    with pytest.raises(ValueError):
        D1SDKAdapter(HeadArm(), Hand(), "middle")


@pytest.mark.parametrize("q,dq", [
    ([0.0] * 7, [0.0] * 8),
    ([0.0] * 8, [0.0] * 9),
    ([math.nan] + [0.0] * 7, [0.0] * 8),
    ([0.0] * 8, [math.inf] + [0.0] * 7),
    ([True] + [0.0] * 7, [0.0] * 8),
    (None, [0.0] * 8),
])
def test_rejects_bad_arm_readings(q, dq):
    arm = HeadArm()
    arm.get_positions_and_velocities = lambda: (q, dq)
    with pytest.raises(ValueError):
        D1SDKAdapter(arm, Hand(), "right").read()


def test_rejects_bad_reply_shape():
    arm = HeadArm()
    arm.get_positions_and_velocities = lambda: [0.0] * 8
    with pytest.raises(ValueError):
        D1SDKAdapter(arm, Hand(), "right").read()


@pytest.mark.parametrize("value", [[0.0] * 5, [math.nan] * 6, None, ["0"] * 6])
def test_rejects_bad_hand_readings(value):
    hand = Hand()
    hand.value = value
    hand.read_joint_pos = lambda: value
    with pytest.raises(ValueError):
        D1SDKAdapter(HeadArm(), hand, "right").read()


def test_flags_out_of_limit_readings():
    arm, hand = HeadArm(), Hand()
    arm.q = [0.0] * 8
    arm.q[NAMES.index("joint_5")] = LIMITS["joint_5"][1] + 0.05
    arm.q[NAMES.index("joint_3")] = LIMITS["joint_3"][0] - 0.005   # inside the noise allowance
    hand.value = [0.0, 0.0, 1.2, 0.0, 0.0, -0.5]
    frame = D1SDKAdapter(arm, hand, "right").read()
    assert frame.out_of_limits == ("joint_5", "hand_2", "hand_5")
