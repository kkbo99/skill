import numpy as np
import pytest

from scripts.perception.sem53_point_audit import check_native


def test_empty_return_still_requires_full_image_dimensions():
    raw = dict(out_obj_ids=np.empty(0, int), out_binary_masks=np.empty((0, 3, 5), bool),
               out_probs=np.empty(0), out_boxes_xywh=np.empty((0, 4)))
    call = dict(returned_ids=[])
    ids, masks, _ = check_native(raw, "", call, (3, 5))
    assert ids == [] and masks.shape == (0, 3, 5)
    with pytest.raises(ValueError, match="invalid full masks"):
        check_native(raw, "", call, (5, 3))


def test_second_prompt_cannot_substitute_for_first_native_result():
    raw = dict(first_out_obj_ids=np.array([1]), first_out_binary_masks=np.ones((1, 3, 5), bool),
               first_out_probs=np.ones(1), first_out_boxes_xywh=np.ones((1, 4)))
    with pytest.raises(ValueError, match="native ID mismatch"):
        check_native(raw, "first_", dict(first_ids=[], returned_ids=[1]), (3, 5))
