"""GRIP-01: gesture library view, request gate, hold controller, feedback, replay (Refs #65)."""
import os
from pathlib import Path

import numpy as np
import pytest

from dexdemo.planning import grip_library as gl
from dexdemo.simulation import grip_hold as gh
from dexdemo.simulation.grasp_validation import HOLD_START, LIFT_START

HAND_ASSET = Path(__file__).resolve().parents[1] / "assets/linker-sim-assets/hands/o6/o6_right.xml"
needs_hand = pytest.mark.skipif(not HAND_ASSET.exists(), reason="needs the O6 hand asset")
needs_scene = pytest.mark.skipif(not os.environ.get("DEXDEMO_WORKER_C_ROOT"), reason="needs the C1 scene")

RANGES = {"a": dict(range_nm=[-1.0, 0.5]), "b": dict(range_nm=[-0.5, 1.0]), "c": dict(range_nm=None)}


def library(range_ids=("a", "b")):
    return dict(object_id="bowl_1", gestures=[
        dict(gesture_id="bowl_1/thumb+index+middle/across/tilt30-60", grasp_ids=["a", "b"],
             grip_range_nm=gl.grip_range(RANGES, list(range_ids))),
        dict(gesture_id="bowl_1/thumb+index/thumb_out/tilt60-90", grasp_ids=["x"], grip_range_nm=None)])


# ---- library and the request gate ------------------------------------------------------------------

def test_frozen_limits_match_the_verify_gates():
    from scripts import hand_grasp_search as hs
    from scripts import hand_grasp_verify as hv
    assert gh.CAP_NM == hs.CAP_NM == 4.0
    assert gh.DRIVE_MARGIN_NM == hv.DRIVE_MARGIN_NM == 3.6
    assert gh.SHIFTS_M == hv.SHIFTS_M


def test_gesture_range_is_the_intersection_of_measured_grasps():
    span = gl.grip_range(RANGES, ["a", "b", "c", "d"])
    assert (span["lo_nm"], span["hi_nm"]) == (-0.5, 0.5)
    assert span["measured_on"] == ["a", "b"]
    assert span["failed_at_library_grip"] == ["c"] and span["unmeasured"] == ["d"]
    assert gl.grip_range(RANGES, ["c", "d"]) is None


def test_request_gate_maps_levels_and_refuses_what_was_not_verified():
    lib = library()
    g = lib["gestures"][0]["gesture_id"]
    assert gl.check_request(lib, g, "light")["offset_nm"] == -0.5
    assert gl.check_request(lib, g, "normal")["offset_nm"] == 0.0
    assert gl.check_request(lib, g, "firm")["offset_nm"] == 0.5
    assert gl.check_request(lib, g, 0.25)["ok"]
    assert gl.check_request(lib, g, 0.6)["reason_code"] == "GripOutsideValidatedRange"
    assert gl.check_request(lib, g, -0.51)["reason_code"] == "GripOutsideValidatedRange"
    for bad in ("max", float("nan"), True, None):
        assert gl.check_request(lib, g, bad)["reason_code"] == "InvalidGrip"
    assert gl.check_request(lib, "bowl_1/nope", "normal")["reason_code"] == "UnknownGesture"
    assert gl.check_request(lib, lib["gestures"][1]["gesture_id"], "normal")["reason_code"] == "GripRangeUnmeasured"


def test_ranges_file_must_come_from_the_verify_gates(tmp_path):
    import json
    path = tmp_path / "r.json"
    path.write_text(json.dumps(dict(gates="hand_grasp_verify", drive_cap_nm=4.0, grasps=[dict(grasp_id="a", range_nm=[0, 0])])))
    assert gl.load_ranges(path)["a"]["range_nm"] == [0, 0]
    path.write_text(json.dumps(dict(gates="guess", drive_cap_nm=4.0, grasps=[])))
    with pytest.raises(ValueError):
        gl.load_ranges(path)


def test_published_ids_match_the_publisher():
    from scripts import hand_grasp_publish as pub
    from dexdemo.planning.wa37_grasp import digest
    raw = dict(position=[0.01, 0.02, 0.03], axis=[0.0, 0.6, 0.8], rotvec=[0.1, 0.2, 0.3], gesture=[[0, 1, 2], "across", 1])
    for degrees in (45.0, 90.0):
        assert gl.turned(raw, degrees) == pub.turned(raw, degrees)
        assert gl.published_id("bowl_1", gl.turned(raw, degrees)) == \
            f"{pub.BACKEND}/bowl_1/{digest(pub.turned(raw, degrees))[:16]}"


def test_session_refuses_before_any_simulation():
    from dexdemo.simulation.grip_session import GripSession, next_action
    s = GripSession.__new__(GripSession)
    s.instance, s.library, s.raws, s.scene = "bowl_1", library(), {}, None
    g = s.library["gestures"][0]["gesture_id"]
    out = s.request(g, 2.0)
    assert out["refused"] and out["reason_code"] == "GripOutsideValidatedRange" and s.scene is None
    assert s.request(g, "normal")["reason_code"] == "GraspOutsideMeasuredRange"
    assert next_action(out, s.library, set())["action"] == "stop"


def test_agent_stand_in_retries_firmer_then_switches():
    from dexdemo.simulation.grip_session import next_action
    lib = library()
    g = lib["gestures"][0]["gesture_id"]
    slip = dict(held=False, refused=False, gesture_id=g, grip="normal", failures=["ObjectSlip"], closed_loop={})
    assert next_action(slip, lib, {(g, "normal")}) == dict(action="retry", gesture_id=g, grip="firm")
    assert next_action(dict(slip, grip="firm"), lib, {(g, "normal"), (g, "firm")})["action"] == "stop"
    assert next_action(dict(held=True), lib, set()) == dict(action="done")
    assert next_action(dict(held=True, closed_loop=dict(status="FeedbackFault")), lib, set())["action"] == "stop"


# ---- the hold controller with a scripted sensor -------------------------------------------------------

class Script(gh.TactileSensor):
    def __init__(self, readings):
        self.readings = readings

    def read(self, rig, step, reference):
        return self.readings(step)


class Hand:
    bounds = np.array([[0, 0.58], [0, 1.36], [0, 1.6], [0, 1.6], [0, 1.6], [0, 1.6]])


def reading(step, slip=0.0, torque=1.0, loads=(1, 1, 1, 0, 0), use=0.1):
    return gh.Reading(step, np.array(loads, float), np.full(5, use), slip, np.full(6, torque))


def drive(controller, steps, controls=np.full(6, 0.5)):
    sense, gains = np.array([1, 0, 1, 1, 1, 1.0]), np.array([2500, 600, 1250, 1250, 1250, 1250.0])
    out = None
    for step in steps:
        out = controller.update(step, None, None, Hand, controls, sense, gains)
    return out


def test_controller_tightens_on_slip_up_to_the_range_edge_only():
    c = gh.HoldController(0.0, 0.3, Script(lambda s: reading(s, slip=1e-4 * (s - LIFT_START) / 5)))
    out = drive(c, range(LIFT_START, HOLD_START + 400))
    assert c.added_nm == pytest.approx(0.3) and c.status == "active"
    assert c.refusals["ValidatedRangeEdge"] > 0
    assert out[1] == 0 and out[0] == pytest.approx(0.3 / 2500)    # thumb yaw never squeezed


def test_controller_leaves_a_steady_grip_alone_and_waits_for_lift():
    c = gh.HoldController(-0.5, 0.5, Script(lambda s: reading(s)))
    assert not drive(c, range(800, LIFT_START)).any() and not c.history
    drive(c, range(LIFT_START, LIFT_START + 500))
    assert c.added_nm == 0 and len(c.history) == 50


def test_controller_will_not_tighten_near_the_drive_gate():
    c = gh.HoldController(0.0, 1.0, Script(lambda s: reading(s, slip=s * 1e-3, torque=3.01)))
    drive(c, range(LIFT_START, HOLD_START + 200))
    assert c.added_nm == 0 and c.refusals["DriveNearGate"] > 0


def test_settling_during_lift_is_sensed_but_not_squeezed():
    c = gh.HoldController(0.0, 1.0, Script(lambda s: reading(s, slip=s * 1e-3, loads=(1, 0, 0, 0, 0))))
    drive(c, range(LIFT_START, HOLD_START))
    assert c.added_nm == 0 and len(c.history) == (HOLD_START - LIFT_START) // 10
    drive(c, range(HOLD_START, HOLD_START + 30))
    assert c.added_nm == pytest.approx(0.3)


@pytest.mark.parametrize("fault", [
    lambda s: reading(s, slip=float("nan")),
    lambda s: None,
    lambda s: reading(LIFT_START),           # frozen: always the first sample
])
def test_feedback_fault_latches_and_stops_adjusting(fault):
    at = HOLD_START + 100
    c = gh.HoldController(0.0, 1.0, Script(lambda s: reading(s, slip=s * 1e-3) if s < at else fault(s)))
    drive(c, range(LIFT_START, at))
    before = c.added_nm
    assert before > 0
    drive(c, range(at, at + 300))
    assert c.status == "FeedbackFault" and c.added_nm == before
    assert [e for e in c.events if "fault" in e][0]["step"] <= at + 10 * gh.HoldController.STALE_LIMIT


def test_controller_refuses_a_grip_outside_its_range():
    with pytest.raises(ValueError):
        gh.HoldController(0.6, 0.5)
    with pytest.raises(ValueError):
        gh.HoldController(float("nan"), 0.5)


@needs_hand
def test_offset_is_a_blocked_drive_torque_and_skips_the_thumb_yaw():
    from dexdemo.simulation.o6_grasp import O6Grasp
    hand = O6Grasp()
    gains = gh.drive_gains(hand)
    assert gains.tolist() == [2500, 600, 1250, 1250, 1250, 1250]   # thumb pitch, thumb yaw, fingers
    raw = dict(opening=[0.1, 0.5, 0.3, 0.3, 0.3, 0.3], goal=[0.3, 0.9, 0.8, 0.8, 0.2, 0.8])
    moved = np.subtract(gh.with_offset(raw, 0.5, hand)["goal"], raw["goal"]) * gains
    assert moved == pytest.approx([0.5, 0, 0.5, 0.5, -0.5, 0.5])
    assert gh.with_offset(raw, 0.0, hand)["goal"] == raw["goal"]


# ---- the wrist rig ------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def bowl():
    from scripts import hand_grasp_search as hs
    from dexdemo.simulation.o6_grasp import O6Grasp
    hs.setup("bowl_1")
    rng = np.random.default_rng(3)
    raw = None
    while raw is None:
        raw = hs.sample(rng)
    raw = {k: v.tolist() if hasattr(v, "tolist") else v for k, v in raw.items()}
    return hs.oracle_scene("bowl_1")[2], O6Grasp(), raw


@needs_scene
def test_without_controller_the_trial_is_validate_grasp_value_for_value(bowl):
    from dexdemo.simulation.grasp_validation import WristDrive, validate_grasp
    scene, hand, raw = bowl
    c, closure = gh.candidate(raw, hand)
    gate, trace = validate_grasp(scene, hand, c, close=True, preload=0.0, drive=WristDrive(1.0, 4.0, 550),
                                 closure=closure)
    mine = gh.run_trial(scene, hand, c, closure, release_after=False)
    assert mine["gate"] == gate
    for key, value in trace.items():
        assert np.array_equal(mine["trace"][key], value), key


@needs_scene
def test_closed_loop_trial_replays_exactly_and_reports(bowl):
    from scripts.hand_grasp_verify import reintegrate
    scene, hand, raw = bowl
    c, closure = gh.candidate(raw, hand)
    controller = gh.HoldController(0.0, 1.0)
    result = gh.run_trial(scene, hand, c, closure, controller=controller)
    assert gh.replay(scene, hand, c, result["trace"]) == 0
    assert reintegrate(scene, hand, c, result["trace"])["max_qpos_error"] == 0
    assert np.abs(result["trace"]["drive_force"]).max() <= 4.0 + 1e-9
    s = gh.summarize(result, controller=controller, replay_error=0.0)
    assert set(s["finger_load_N"]) == {"thumb", "index", "middle", "ring", "pinky"}
    assert s["margin_to_cap_nm"] == pytest.approx(4.0 - s["drive_peak_nm"], abs=1e-3)
    assert s["sensor"] == gh.SENSOR and s["closed_loop"]["status"] in ("active", "FeedbackFault")


@needs_scene
def test_sensor_fault_in_the_rig_latches(bowl):
    scene, hand, raw = bowl
    c, closure = gh.candidate(raw, hand)
    controller = gh.HoldController(0.0, 1.0, gh.FaultySensor("nan", HOLD_START + 50))
    gh.run_trial(scene, hand, c, closure, controller=controller, release_after=False)
    assert controller.status == "FeedbackFault"
    assert all(e["step"] < HOLD_START + 50 for e in controller.events if "added_nm" in e)
