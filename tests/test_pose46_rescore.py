"""Portability of the comparator used for frozen Issue #46 score archives."""

import math

import pytest

from scripts.perception.pose46_rescore import compare_metrics, compare_values


@pytest.mark.parametrize("field", ["direction_error_deg", "normal_error_deg"])
def test_dot_product_roundoff_at_alignment(field):
    angle = math.degrees(math.acos(1.0 - math.ulp(1.0)))
    diffs = list(compare_values({field: angle}, {field: 0.0}))
    assert [diff["field"] for diff in diffs] == [field]


@pytest.mark.parametrize(
    ("actual", "archived"),
    [
        ({"direction_error_deg": 3e-6}, {"direction_error_deg": 0.0}),
        ({"direction_error_deg": 45.000001}, {"direction_error_deg": 45.0}),
        ({"origin_error_m": 1e-7}, {"origin_error_m": 0.0}),
        ({"by_view": {"correct": True}}, {"by_view": {"correct": 1}}),
        ({"rows": 42}, {"rows": 42.0}),
        ({"correct_output": True}, {"correct_output": False}),
        ({"views": "fixed"}, {"views": "fixed+wrist"}),
        ({"spans": [1.0]}, {"spans": [1.0, 0.0]}),
        ({"spans": [1.0]}, {}),
        ({"cpu_ms": math.inf}, {"cpu_ms": math.inf}),
    ],
)
def test_material_differences_raise(actual, archived):
    with pytest.raises(ValueError):
        list(compare_values(actual, archived))


def test_nested_summaries_and_list_valued_metrics_keep_field_identity():
    summary = {"B4": {"cpu_ms": {"p95": 2.0}}}
    old_summary = {"B4": {"cpu_ms": {"p95": math.nextafter(2.0, 0.0)}}}
    assert list(compare_values(summary, old_summary))[0]["field"] == "B4.cpu_ms.p95"

    row = {"key": "scene", "baseline": "B4", "views": "fixed"}
    diffs = compare_metrics(
        [{**row, "visible_plane_spans_m": [0.01, 0.02]}],
        [{**row, "visible_plane_spans_m": [0.01, math.nextafter(0.02, 0.0)]}],
    )
    assert diffs == [
        {
            **row,
            "field": "visible_plane_spans_m.1",
            "rescored": 0.02,
            "archived": math.nextafter(0.02, 0.0),
        }
    ]
