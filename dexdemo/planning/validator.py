"""Independent Control checks. Successful return is still NOT a ValidatedPlan."""
import time

from .contracts import GraspPlan, GraspRequest, digest


def validate(candidate, request, current, started):
    raw = candidate.model_dump() if isinstance(candidate, GraspPlan) else candidate
    plan = GraspPlan.model_validate(raw)
    now = GraspRequest.model_validate(current.model_dump())
    ttl = request.budget.timeout_s
    if (plan.request_digest != digest(request) or plan.binding != request
            or not 0 <= time.monotonic() - started <= plan.valid_for_s <= ttl
            or plan.elapsed_s > ttl):
        raise ValueError("stale_plan")
    for snapshot in (now, request):
        if not 0 <= time.time() - snapshot.object_pose.timestamp <= ttl:
            raise ValueError("stale_observation")
    exclude = {"object_pose": {"timestamp"}}
    if now.model_dump(exclude=exclude) != request.model_dump(exclude=exclude):
        raise ValueError("scene, model, start or object changed")
    artifact = digest([a.model_dump() for a in plan.actions])
    if (plan.artifact_hash != artifact or plan.evidence_ids != ["trace_" + artifact]
            or plan.contacts or plan.T_object_hand or plan.wrist_goal):
        raise ValueError("invalid artifact or unsupported geometry")
    stages = ["pregrasp", "grasp", "stable_hold", "open", "close", "release"]
    for name, action in zip(stages, plan.actions, strict=True):
        if (name != action.name or action.contacts or action.attached
                or action.unavailable_reason != "no_grasp_solver"):
            raise ValueError("unexpected action policy")
        for group in ("arm", "hand"):
            trace = getattr(action, group)
            start = getattr(request, group)
            if name != "pregrasp":
                if trace is not None:
                    raise ValueError("unexpected trajectory")
            elif (not trace or trace.group != group or trace.start != start
                  or trace.times_s != [ttl] or trace.positions != [start.positions]):
                raise ValueError("Fake profile forbids motion")
    return plan
