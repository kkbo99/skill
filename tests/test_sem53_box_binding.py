import pytest

from scripts.perception.sem53_associate import candidates


@pytest.mark.parametrize("boxes, message", [
    ({}, "unbound terminal"),
    ({"p0": [1, 1, 9, 9]}, "differs from source proposal"),
])
def test_substituted_proposal_rejected_before_mask_access(tmp_path, boxes, message):
    call = dict(status="returned", terminal=True, proposal_id="p0", step="box", prompt=[0.1]*4)
    row = dict(height=10, width=10, result=dict(decisions={}, calls=[call]))
    with pytest.raises(ValueError, match=message):
        candidates(row, tmp_path, boxes)
