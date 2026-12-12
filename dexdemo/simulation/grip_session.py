"""Agent-facing loop on the wrist rig: pick a gesture and grip, run it, read the feedback, decide again.

The Agent makes the slow choices (gesture, grip level, whether to switch). Every request passes
``grip_library.check_request`` first, so a gesture without a measured range or a grip outside it is refused
before any simulation. A gesture switch is a fresh grasp from the library, never a regrasp mid-hold.
Evidence level: Oracle wrist-rig MuJoCo; no robot motion is authorized here.
"""
from dexdemo.planning.grip_library import LEVELS, check_request, search_grasps

from .grip_hold import HoldController, TactileSensor, candidate, replay, run_trial, summarize, with_offset


class GripSession:
    def __init__(self, instance, library, reports):
        if library.get("object_id") != instance:
            raise ValueError("LibraryObjectMismatch")
        self.instance, self.library = instance, library
        self.raws = {gid: raw for gid, (raw, _) in search_grasps(instance, reports).items()}
        self.scene = None

    def request(self, gesture_id, grip="normal", *, grasp_id=None, shift=(0, 0, 0), closed_loop=True,
                sensor=None):
        """Run one gated trial and return the Agent feedback, or the refusal."""
        verdict = check_request(self.library, gesture_id, grip)
        if not verdict["ok"]:
            return dict(held=False, refused=True, **verdict)
        allowed = verdict["grasp_ids"]
        grasp_id = grasp_id or allowed[0]
        if grasp_id not in allowed or grasp_id not in self.raws:
            return dict(held=False, refused=True, ok=False, reason_code="GraspOutsideMeasuredRange")
        from dexdemo.simulation.o6_grasp import O6Grasp
        from scripts.hand_grasp_search import oracle_scene
        hand = O6Grasp()
        if self.scene is None:
            self.scene = oracle_scene(self.instance)[2]
        offset = verdict["offset_nm"]
        c, closure = candidate(with_offset(self.raws[grasp_id], offset, hand), hand, shift)
        controller = HoldController(offset, verdict["range_nm"][1], sensor or TactileSensor()) if closed_loop else None
        result = run_trial(self.scene, hand, c, closure, controller=controller)
        out = summarize(result, gesture_id=gesture_id, offset_nm=offset, controller=controller,
                        replay_error=replay(self.scene, hand, c, result["trace"]))
        out.update(refused=False, grasp_id=grasp_id, grip=grip)
        out["held"] = bool(out["held"] and out["replay_max_qpos_error"] == 0)
        return out


def next_action(feedback, library, tried):
    """Rule-based stand-in for the Agent's slow decision, for tests and demos. The real Agent is the LLM.

    Refused or a feedback fault, even if the object was held: stop and report. Held: done. Slipped with grip headroom: retry firmer.
    Otherwise switch to the first untried gesture that has a measured range, or stop.
    """
    if feedback.get("refused") or feedback.get("closed_loop", {}).get("status") == "FeedbackFault":
        return dict(action="stop", reason=feedback.get("reason_code") or "FeedbackFault")
    if feedback.get("held"):
        return dict(action="done")
    slipped = any(f in feedback.get("failures", ()) for f in ("ObjectSlip", "InsufficientContactForce"))
    grip = feedback.get("grip")
    if slipped and grip in LEVELS[:-1] and (feedback["gesture_id"], "firm") not in tried:
        return dict(action="retry", gesture_id=feedback["gesture_id"], grip="firm")
    for g in library["gestures"]:
        if g["grip_range_nm"] is not None and (g["gesture_id"], "normal") not in tried:
            return dict(action="switch", gesture_id=g["gesture_id"], grip="normal")
    return dict(action="stop", reason="NoGestureLeft")
