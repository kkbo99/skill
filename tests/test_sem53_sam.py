import numpy as np

from scripts.perception.evaluate_sem53_sam import pair


def test_repeat_fp_can_match_only_one_candidate_per_query():
    mask = np.ones((3, 3), bool)
    fp = dict(outcome="fp")
    result = pair([fp], [fp, fp], [mask], [mask, mask])
    assert len(result["retained_fp"]) == 1
    assert len(result["new_fp"]) == 1
    assert result["removed_fp"] == []


def test_pair_joins_same_class_targets_by_instance_and_fp_by_geometry():
    left = np.array([[1, 0]], dtype=bool)
    right = ~left
    a = [dict(outcome="tp", target_id=3), dict(outcome="fp")]
    b = [dict(outcome="tp", target_id=2), dict(outcome="fp")]
    assert pair(a, b, [right, left], [left, right]) == dict(
        new_tp=[2], lost_tp=[3], new_fp=[1], removed_fp=[1], retained_fp=[])
