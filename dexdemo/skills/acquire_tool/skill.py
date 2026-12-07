from dexdemo.core.contracts import SkillSpec
from dexdemo.safety import Rejected
from .verifier import verify


class AcquireToolSkill:
    def describe(self):
        return SkillSpec("Acquire passive tweezers from the stand (legacy Mock only).",
                         {"tool_id": {"type": "string", "enum": ["tweezers_01"]},
                          "required_functions": {"type": "array", "items": {
                              "type": "string", "enum": ["stable_hold"]}, "minItems": 1, "maxItems": 1}},
                         "fresh empty hand", "measured tip transform", "stable lifted grip",
                         ("tool_grasp_failed", "verification_uncertain"), 75, False, True)

    def check(self, snapshot, request):
        if snapshot["held_tool"] != "none" or snapshot["payload"] != "none":
            raise Rejected("not_empty_or_unknown")
        if request.args["required_functions"] != ["stable_hold"]:
            raise Rejected("unsupported_function")

    def plan(self, observe_and_plan, request):
        return observe_and_plan()

    def execute(self, execute_checked, plan):
        return execute_checked(plan)

    def verify(self, observe, result):
        return verify(observe(), result)
