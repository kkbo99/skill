import json

import numpy as np
import pytest

from scripts.perception.evaluate_sem53 import (
    aggregate,
    fp_change,
    localization,
    response,
)


def test_instance_match_counts_duplicate_and_wrong_parent_points():
    truth = np.array([[1, 1, 0], [0, 2, 0]])
    parent = np.array([[1, 1, 1], [0, 2, 0]])
    scored = localization("point", [[0, 0], [1, 0], [2, 0]], truth, parent, "found")
    assert len(scored["matched"]) == 1
    assert len(scored["fp"]) == 2
    assert scored["missed"] == [2]
    assert (scored["duplicate_hits"], scored["parent_confusions"]) == (1, 1)


def test_native_half_open_box_iou_and_abstention():
    truth = np.array([[1, 1, 0], [0, 2, 0]])
    scored = localization("box", [[0, 0, 1, 1]], truth, None, "found")
    assert scored["matched"][0] == {"target": 1, "iou": 0.5}
    assert scored["missed"] == [2]
    rows = [
        {"arms": {"box": localization("box", [], truth, None, s)}, "role": "object"}
        for s in ("unknown", "not_run")
    ]
    grouped = aggregate(rows, "box")
    assert grouped["evaluated"] == 1 and grouped["scores"]["fn"] == 2
    assert grouped["status"] == {"unknown": 1, "not_run": 1}


def test_detached_signal_is_rejected_and_missing_is_explicit(tmp_path):
    req = {
        "id": "r",
        "query": "cloth",
        "image_sha256": "original",
        "width": 3,
        "height": 2,
    }
    assert response(tmp_path, "point", req, ["original"]) == ("not_run", None)
    path = tmp_path / "point-r.json"
    path.write_text(json.dumps(dict(req, arm="point", image_inputs=["another"])))
    with pytest.raises(ValueError, match="detached"):
        response(tmp_path, "point", req, ["original"])


def test_fp_bounds_require_no_identity_assumption():
    assert fp_change(2, 3) == {"new_fp_range": [1, 3], "removed_fp_range": [0, 2]}
