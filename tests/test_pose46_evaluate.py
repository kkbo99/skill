import numpy as np
import pytest

from scripts.perception.pose46_evaluate import metrics, summarize


def test_local_plane_and_cylinder_have_distinct_origin_gauges():
    ref = {
        "origin_m": [0, 0, 0],
        "direction": [0, 0, 1],
        "rotation": np.eye(3).tolist(),
        "radius_m": 0.03,
    }
    pred = {
        "origin_m": [0.003, 0.004, 0.02],
        "direction": [0, 0, -1],
        "residual_m": 0.0,
        "radius_m": 0.031,
    }
    plane = metrics(pred, {"task": "plane", "challenge": "nominal"}, ref, [])
    cylinder = metrics(pred, {"task": "cylinder", "challenge": "nominal"}, ref, [])
    assert plane["origin_error_m"] == pytest.approx(0.020)
    assert cylinder["origin_error_m"] == pytest.approx(0.005)
    assert cylinder["radius_error_m"] == pytest.approx(0.001)
    assert plane["direction_error_deg"] == 0


def test_negative_denominator_is_separate_from_geometric_failures():
    base = {"correct_output": False, "reason": None}
    rows = [
        dict(base, must_reject=True, emitted=True),
        dict(base, must_reject=False, emitted=True),
        dict(base, must_reject=True, emitted=False),
    ]
    result = summarize(rows)
    assert result["false_accept_rate"] == 0.5
    assert result["incorrect_accepted"] == 2
    assert result["output_rate"] == pytest.approx(2 / 3)


def test_reserved_points_for_pca_edge_use_unbounded_line():
    from scripts.perception.pose46_evaluate import validation_distances

    prediction = {"origin_m": [0, 0, 0], "direction": [1, 0, 0]}
    points = np.array([[0.05, 0.003, 0.004], [-0.02, 0, 0]])
    np.testing.assert_allclose(
        validation_distances(prediction, "edge", points), [0.005, 0]
    )


@pytest.mark.parametrize(
    "corruption,expected",
    [
        ("missing_corner", "missing"),
        ("duplicate", "duplicate"),
        ("duplicate_replaces_missing", "duplicate"),
        ("unknown_key", "unexpected"),
        ("unknown_view", "unexpected"),
        ("wrong_baseline", "baseline"),
        ("row_baseline", "baseline"),
        ("extra_baseline", "unexpected baseline"),
        ("duplicate_manifest", "duplicate"),
        ("missing_baseline", "missing"),
    ],
)
def test_invalid_matrix_never_replaces_existing_scores(tmp_path, corruption, expected):
    import json

    from scripts.perception.pose46_evaluate import evaluate

    key = "clean-milk_carton-visible_corner"
    case = {
        "key": key,
        "task": "corner",
        "condition": "clean",
        "instance": "milk_carton",
        "challenge": "visible_corner",
    }
    (tmp_path / "fixture").mkdir()
    cases = [case, case] if corruption == "duplicate_manifest" else [case]
    (tmp_path / "fixture/manifest.json").write_text(json.dumps(cases))
    config = tmp_path / "config.json"
    config.write_text("{}")
    truth = tmp_path / "clean/oracle/truth.json"
    truth.parent.mkdir(parents=True)
    truth.write_text('{"milk_carton":{}}')
    for baseline in ("B0", "B1", "B2", "B3", "B4"):
        rows = [
            {
                "key": key,
                "views": view,
                "elapsed_ms": 1,
                "cpu_ms": 1,
                "prediction": {"status": "unknown", "reason": "insufficient"},
            }
            for view in ("fixed", "fixed+wrist")
        ]
        payload = {
            "baseline": baseline,
            "rows": rows,
            "cold_first_estimate_ms": 1,
            "peak_rss_mib": 1,
        }
        if baseline == "B4":
            if corruption == "missing_corner":
                rows.pop()
            elif corruption == "duplicate":
                rows.append(rows[0])
            elif corruption == "duplicate_replaces_missing":
                rows[1] = rows[0]
            elif corruption == "unknown_key":
                rows[0]["key"] = "not-in-manifest"
            elif corruption == "unknown_view":
                rows[0]["views"] = "wrist"
            elif corruption == "wrong_baseline":
                payload["baseline"] = "B3"
            elif corruption == "row_baseline":
                rows[0]["baseline"] = "B1"
            elif corruption == "extra_baseline":
                (tmp_path / "B5.json").write_text(json.dumps(payload))
            elif corruption == "missing_baseline":
                continue
        (tmp_path / f"{baseline}.json").write_text(json.dumps(payload))
    for name in ("summary.json", "metrics.json"):
        (tmp_path / name).write_text("previous score")
    with pytest.raises(ValueError, match=expected):
        evaluate(tmp_path, config)
    for name in ("summary.json", "metrics.json"):
        assert (tmp_path / name).read_text() == "previous score"


@pytest.mark.parametrize(
    "change,field",
    [
        ({"status": "success"}, "status"),
        ({"status": "symmetric"}, "status"),
        ({"direction": [1, 0, 1]}, "direction"),
        ({"direction": [0, 0, 0]}, "direction"),
        ({"direction": [0, 0, float("inf")]}, "direction"),
        ({"origin_m": [[0, 0, 0]]}, "origin_m"),
        ({"origin_m": [0, 0, float("nan")]}, "origin_m"),
        ({"origin_m": ["0", "0", "0"]}, "origin_m"),
        ({"normal": [0, 0, 2]}, "normal"),
        ({"radius_m": -1}, "radius_m"),
        ({"residual_m": -0.1}, "residual_m"),
        ({"visible_extents_m": [-0.2, 0.4]}, "visible_extents_m"),
        ({"visible_planes": [{"origin_m": [0, 0, 0], "normal": [0, 0, 2]}]}, "normal"),
        ({"boundary_points_m": [[0, 0, 0]] * 2}, "boundary_points_m"),
        ({"visible_obb_axes": [[0, 0, 1]] * 3}, "visible_obb_axes"),
    ],
)
def test_invalid_prediction_is_rejected_before_geometry_io(tmp_path, change, field):
    import json

    from scripts.perception.pose46_evaluate import BASELINES, evaluate

    (tmp_path / "fixture").mkdir()
    (tmp_path / "fixture/manifest.json").write_text(
        '[{"key":"surface","task":"plane"}]'
    )
    prediction = {
        "status": "partial",
        "direction": [0, 0, 1],
        "origin_m": [0, 0, 0],
        "reason": None,
        "radius_m": None,
        "residual_m": 0.0,
    }
    for baseline in BASELINES:
        rows = [
            {"key": "surface", "views": view, "prediction": prediction}
            for view in ("fixed", "fixed+wrist")
        ]
        if baseline == "B4":
            rows[-1]["prediction"] = {**prediction, **change}
        (tmp_path / f"{baseline}.json").write_text(
            json.dumps({"baseline": baseline, "rows": rows})
        )
    with pytest.raises(ValueError, match=field):
        evaluate(tmp_path, tmp_path / "absent-config.json")
    assert not (tmp_path / "metrics.json").exists()
    assert not (tmp_path / "summary.json").exists()
