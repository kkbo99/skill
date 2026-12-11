import numpy as np
import pytest

from scripts.perception.obj50_c1_diagnostic import ray_triangles
from scripts.perception.obj50_score import index_rows, LABELS, REPORTS, VIEWS


@pytest.mark.parametrize("change", ["missing", "duplicate", "unknown", "source", "required"])
def test_score_requires_exact_frozen_requests(change):
    rows = [dict(label=k, mode=m, report_sha256=REPORTS[suffix], required=["visible_surface"])
            for k, suffix in LABELS.items() for m in VIEWS]
    assert len(index_rows(rows)) == 24
    if change == "missing":
        rows.pop()
    elif change == "duplicate":
        rows[-1] = rows[0]
    elif change == "unknown":
        rows[-1]["mode"] = "new camera"
    elif change == "source":
        rows[-1]["report_sha256"] = "00" * 32
    else:
        rows[-1]["required"] = []
    with pytest.raises(ValueError):
        index_rows(rows)


def test_visual_ray_takes_nearest_face_and_preserves_background():
    from types import SimpleNamespace
    frame = SimpleNamespace(T_base_optical=np.eye(4), K=np.eye(3), valid=np.ones((4, 4), bool))
    face = np.array([[0, 0, 1], [2, 0, 1], [0, 2, 1]])
    depth = ray_triangles(np.array([face * 2, face]), frame)
    assert depth[1, 1] == 1
    assert np.isinf(depth[3, 3])
