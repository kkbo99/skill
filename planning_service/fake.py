"""Protocol control sample only. Echo the observed start as a stationary trace."""
from time import monotonic
from uuid import uuid4

from dexdemo.planning.contracts import Action, GraspPlan, Trajectory, digest


class FakeBackend:
    def solve(self, request, cancelled):
        started = monotonic()
        actions = []
        for name in ("pregrasp", "grasp", "stable_hold", "open", "close", "release"):
            if cancelled.is_set():
                raise InterruptedError
            traces = {}
            for group in ("arm", "hand"):
                state = getattr(request, group)
                traces[group] = Trajectory(group=group, start=state, times_s=[request.budget.timeout_s],
                                           positions=[state.positions]) if name == "pregrasp" else None
            actions.append(Action(name=name, **traces, contacts=[], attached=False,
                                  unavailable_reason="no_grasp_solver"))
        artifact = digest([a.model_dump() for a in actions])
        return GraspPlan(schema_version="1.0", plan_id=uuid4().hex, request_digest=digest(request),
                         binding=request, backend="fake", status="candidate", verification_level="mock",
                         algorithm_version="fake-1", T_object_hand=None, wrist_goal=None, contacts=[],
                         actions=actions, artifact_hash=artifact, evidence_ids=["trace_" + artifact],
                         validation_report={"physical_verified": False, "scope": "wire_roundtrip_only",
                                            "reason": "no_physics_or_ik"},
                         elapsed_s=monotonic() - started, valid_for_s=request.budget.timeout_s)
