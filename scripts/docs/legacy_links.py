"""Exact checkout-dependent links in the preserved historical reports."""
BODEX_BASE = "https://github.com/JYChen18/BODex/blob/06b9a3c90870d33bde9d6c665d4ed2819471407e/"
BODEX_LINKS = {
    "P4A2_B.md": {
        "src/curobo/opt/qp/reluqp.py#L23",
        "src/curobo/rollout/cost/grasp_energy/qp.py#L102",
    },
    "P4A3_B.md": {"src/curobo/rollout/cost/grasp_energy/qp.py"},
    "P4B.md": {"src/curobo/opt/qp/reluqp.py"},
}
LOCAL_LOGS = {
    "logs/agent-mock-20261207-073936-4750/result.json",
    "logs/agent-mock-20261207-073936-4750/events.jsonl",
}
LEGACY_LINE_ANCHOR = "V0.3_Architecture_and_Refactoring_Specification.md#L513"


def bodex_url(page, link):
    prefix = "../third_party/BODex/"
    if link.startswith(prefix) and link.removeprefix(prefix) in BODEX_LINKS.get(page, set()):
        return BODEX_BASE + link.removeprefix(prefix)
    return None
