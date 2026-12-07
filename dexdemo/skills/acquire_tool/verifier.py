"""Independent post-lift evidence; never infer opening capability from contact."""
from dexdemo.core.contracts import SkillFailure


def verify(observation, result):
    if not (observation["fresh"] and observation["contact"] and observation["tips"]
            and observation["lifted"] and observation["off_stand"]
            and observation["stamp"] > result["stamp"]):
        raise SkillFailure("verification_uncertain", observation=observation)
    return {"tool_id": "tweezers_01", "held": "verified", "backend": "legacy_mock",
            "verified_functions": ["stable_hold"], "measurement": result, "evidence": observation}
