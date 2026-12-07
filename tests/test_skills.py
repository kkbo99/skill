import math

import pytest

PICK = ("prepare_tweezer", "approach_target", "fine_align", "grasp_target", "lift_target")


def ok(c, name, **args):
    r = c.call(name, args)
    assert r["ok"], r
    return r["data"]


def pick(c):
    ok(c, "locate_target", label="red")
    for s in PICK:
        ok(c, s)


def test_full_pick_and_place(make):
    c = make()
    pick(c)
    ok(c, "verify_grasp")
    ok(c, "place_target", container="container_right")
    ok(c, "verify_placement", label="red", container="container_right")
    x, y, z = c.robot.objects["red"]
    assert abs(y + 0.15) < 0.03 and z == c.robot.radius and c.robot.tool_in_hand
    assert c.call("_verdict")["placement"]["container"] == "container_right"
    assert not c.call("verify_placement", {"label": "red", "container": "container_left"})["ok"]
    assert c.call("_verdict")["placement"] is None


def test_target_missing(make):
    r = make(missing_objects=["red"]).call("locate_target", {"label": "red"})
    assert not r["ok"] and r["reason"] == "target_not_found" and r["retryable"]


def test_alignment_is_really_needed(make):
    c = make()
    ok(c, "locate_target", label="red")
    ok(c, "prepare_tweezer")
    ok(c, "approach_target")
    assert c.call("grasp_target")["reason"] == "not_aligned"
    assert math.dist(c.robot.true_tip[:2], c.robot.objects["red"][:2]) > 0.004
    ok(c, "fine_align")
    assert math.dist(c.robot.true_tip[:2], c.robot.objects["red"][:2]) < 0.0015


def test_object_moved_after_alignment_is_misaligned(make):
    c = make()
    ok(c, "locate_target", label="red")
    for s in PICK[:3]:
        ok(c, s)
    c.robot.objects["red"][0] += 0.006
    r = c.call("grasp_target")
    assert r["reason"] == "misaligned" and c.robot.closure < 0.05


def test_dropped_object_detected_then_retry_works(make):
    c = make(grasp_slips=1)
    pick(c)
    r = c.call("verify_grasp")
    assert not r["ok"] and r["reason"] == "object_not_at_tips" and r["retryable"]
    assert c.call("place_target", {"container": "container_right"})["reason"] == "not_carrying"
    pick(c)
    ok(c, "verify_grasp")


def test_grasp_attempts_are_limited_locally(make):
    c = make(grasp_slips=99)
    for _ in range(3):
        pick(c)
        assert not c.call("verify_grasp")["ok"]
    ok(c, "locate_target", label="red")
    for s in PICK[:3]:
        ok(c, s)
    r = c.call("grasp_target")
    assert r["reason"] == "attempts_exhausted" and not r["retryable"]


@pytest.mark.parametrize("fault,reason", [({"tool_slip_at_arm_step": 20}, "tool_slipped"),
                                          ({"comm_loss_at_arm_step": 20}, "communication_lost")])
def test_safety_faults_abort_the_task(make, fault, reason):
    c = make(**fault)
    ok(c, "locate_target", label="red")
    ok(c, "prepare_tweezer")
    r = c.call("approach_target")
    assert r["status"] == "aborted" and reason in r["reason"] and not r["retryable"]
    assert c.call("prepare_tweezer")["ok"] is False


def test_unauthorized(make):
    c = make(authorize=False)
    c.robot.q.update({j: c.robot.poses["tweezer_hold"][j] for j in c.robot.hand})
    c.robot.tool_in_hand = True
    r = c.call("prepare_tweezer")
    assert r["status"] == "rejected" and "unauthorized" in r["reason"]


def test_agent_cannot_reach_other_operations(make):
    c = make()
    for op in ("release_tool", "run", "begin_task", "_move", "execute", "__init__"):
        assert c.call(op)["status"] == "rejected"
    assert c.call("locate_target", {"label": "red", "source": "operator"})["status"] == "rejected"
