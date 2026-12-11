import json
from hashlib import sha256

import numpy as np
import pytest
from PIL import Image

from scripts.perception.evaluate_sem49_point import assignments, merge_masks
from scripts.perception.sem49_point import bound_points, isolated_call, local_mask


def sample(point, index=0):
    req = {"id": "r", "query": "mug", "image_sha256": "image", "width": 6, "height": 4}
    raw = {
        "id": "r",
        "manifest_sha256": "manifest",
        "point": {
            "complete": True,
            "prompt": "Point to mug.",
            "transform": {"image_index": 0, "size_wh": [6, 4]},
            "document": {
                "multi_modal": [
                    {
                        "type": "points",
                        "coordinates": [{"x": point[0], "y": point[1], "mm_ix": index}],
                    }
                ]
            },
        },
    }
    prop = dict(
        **req,
        manifest_sha256="manifest",
        raw_native_points=[point],
        statuses={"point": "proposed"},
        raw_sha256=sha256(json.dumps(raw).encode()).hexdigest(),
    )
    return req, prop, raw


@pytest.mark.parametrize(
    "point,index", [([0, 0], 1), ([6, 3], 0), ([-1, 0], 0), ([0, 4], 0)]
)
def test_bad_coordinates_and_image_index(point, index):
    with pytest.raises(ValueError):
        bound_points(*sample(point, index), "manifest")


def test_zero_border_and_swapped_image():
    req, prop, raw = sample([0, 0])
    assert bound_points(req, prop, raw, "manifest") == [[0, 0]]
    with pytest.raises(ValueError):
        bound_points(req | {"image_sha256": "swapped"}, prop, raw, "manifest")


def test_isolated_state_and_point_only_prompt():
    states = []

    class Model:
        def init_state(self, resource_path):
            assert len(resource_path) == 1
            state = {"num_frames": 1, "orig_width": 6, "orig_height": 4}
            states.append(state)
            return state

        def add_prompt(
            self,
            inference_state,
            frame_idx,
            obj_id,
            points,
            point_labels,
            rel_coordinates,
            clear_old_points,
        ):
            assert clear_old_points and "used" not in inference_state
            inference_state["used"] = True
            assert (
                frame_idx == 0
                and obj_id == 1
                and points == [[0.5, 0.5]]
                and point_labels == [1]
                and rel_coordinates
            )
            return 0, {
                "out_obj_ids": np.array([7, 1]),
                "out_binary_masks": np.zeros((2, 4, 6), bool),
                "out_boxes_xywh": np.zeros((2, 4)),
                "out_probs": np.ones(2),
            }

    for _ in range(2):
        output = isolated_call(
            Model(), Image.new("RGB", (6, 4)), [3, 2], lambda x, **kw: x
        )
        assert output["out_obj_ids"].tolist() == [7, 1]
    assert len(states) == 2 and states[0] is not states[1]


def test_dedup_preserves_v4_and_all_sources():
    a = np.array([[True, False]])
    b = ~a
    masks, sources = merge_masks([a], [("p0", a), ("p1", b), ("p2", b)], 0.8)
    assert sources == [["v4:0", "p0"], ["p1", "p2"]]
    assert assignments(masks, np.array([[1, 2]])) == {0: 1, 1: 2}


def test_repeat_uses_same_object_frame_and_replaces_first_click():
    observed = []

    class Model:
        def init_state(self, resource_path):
            return {"num_frames": 1, "orig_width": 6, "orig_height": 4}

        def add_prompt(self, **kwargs):
            observed.append(kwargs)
            ids = [7] if len(observed) == 1 else [7, 1]
            return 0, {
                "out_obj_ids": np.array(ids),
                "out_binary_masks": np.zeros((len(ids), 4, 6), bool),
                "out_boxes_xywh": np.zeros((len(ids), 4)),
                "out_probs": np.ones(len(ids)),
            }

    out = isolated_call(
        Model(), Image.new("RGB", (6, 4)), [3, 2], lambda x, **kw: x, repeat=True
    )
    assert out["first_out_obj_ids"].tolist() == [7]
    assert out["out_obj_ids"].tolist() == [7, 1]
    assert observed[0] == observed[1] and observed[0]["clear_old_points"]
    assert observed[0]["inference_state"] is observed[1]["inference_state"]


def test_ignore_unrequested_local_ids():
    other = np.ones((3, 4), bool)
    requested = np.eye(3, 4, dtype=bool)
    output = {
        "out_obj_ids": np.array([9, 1]),
        "out_binary_masks": np.stack([other, requested]),
    }
    index, selected = local_mask(output, 1)
    assert index == 1 and np.array_equal(selected, requested)
    assert local_mask(output, 2) == (None, None)
