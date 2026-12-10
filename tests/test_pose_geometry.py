import json

import numpy as np
import pytest

from dexdemo.perception.pose_geometry import estimate


def ring(span):
    a = np.linspace(-span / 2, span / 2, 120)
    return np.column_stack(
        (0.2 + 0.04 * np.cos(a), -0.1 + 0.04 * np.sin(a), np.full_like(a, 0.3))
    )


def test_short_arc_observability_overrides_low_residual():
    result = estimate(ring(0.45), "circle", "B4", 0.001)
    assert result["status"] == "unknown"
    assert result["origin_m"] is None


def test_rim_radius_and_normal_are_observable_up_to_symmetry():
    r = estimate(ring(4.8), "circle", "B4", 0.001)
    assert r["status"] == "symmetric"
    np.testing.assert_allclose(r["origin_m"], [0.2, -0.1, 0.3], atol=0.001)
    assert r["radius_m"] == pytest.approx(0.04, abs=0.001)
    assert abs(r["direction"][2]) > 0.99
    json.dumps(r, allow_nan=False)


def test_box_single_face_only_describes_visible_patch():
    x, y = np.meshgrid(np.linspace(0, 0.2, 18), np.linspace(0, 0.06, 10))
    p = np.column_stack((x.ravel(), y.ravel(), np.ones(x.size)))
    r = estimate(p, "box", "B4", 0.001)
    assert r["status"] == "partial"
    assert r["model_scope"] == "visible_surface"
    assert abs(r["direction"][2]) > 0.99
    assert "object_center" not in r["observable"]


def test_thin_mixed_layers_do_not_define_one_local_tangent():
    x, y = np.meshgrid(np.linspace(0, 0.1, 15), np.linspace(0, 0.08, 13))
    p = np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size)))
    r = estimate(np.vstack((p, p + [0, 0, 0.004])), "plane", "B4", 0.001)
    assert r["status"] == "unknown"
    assert r["reason"] == "mixed_parallel_surfaces"


def test_nearly_isotropic_patch_has_no_long_axis():
    r = estimate(ring(2 * np.pi), "line", "B4", 0.001)
    assert r["status"] == "unknown"


def test_invalid_inputs():
    assert (
        estimate(np.full((20, 3), np.nan), "plane", "B4", 0.001)["status"] == "unknown"
    )
    with pytest.raises(ValueError):
        estimate(np.zeros((20, 3)), "plane", "B4", -1)


def test_local_thin_edge_observes_tangent_only():
    x = np.linspace(0.1, 0.2, 100)
    points = np.c_[x, 0.0002 * np.sin(x * 900), np.zeros_like(x)]
    result = estimate(points, "edge", "B4", 0.001)
    assert result["status"] == "partial"
    assert abs(result["direction"][0]) > 0.99
    assert "unoriented_normal" not in result["observable"]


def test_two_disconnected_ring_candidates_reject_conflicted_mask():
    points = ring(5.0)
    shifted = points[:60] + [0.25, 0, 0]
    result = estimate(np.vstack((points, shifted)), "circle", "B4", 0.001)
    assert result["status"] == "unknown"
    assert result["reason"] == "disconnected_support"


def test_planar_edge_uses_native_boundary_where_available():
    from dexdemo.perception import pose_pcl

    try:
        pose_pcl.library()
    except pose_pcl.PCLUnavailable as exc:
        pytest.skip(str(exc))
    x, y = np.meshgrid(np.linspace(0, 0.16, 81), np.linspace(0, 0.04, 21))
    points = np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size)))
    result = estimate(points, "edge", "B2", 0.002)
    assert result["status"] == "partial"
    assert "pcl.boundary" in result["method"]


def test_corner_from_three_supported_faces():
    u, v = np.meshgrid(np.linspace(0, 0.025, 15), np.linspace(0, 0.025, 15))
    uv = np.c_[u.ravel(), v.ravel(), np.zeros(u.size)]
    origin = [0.22, -0.14, 0.06]
    points = np.vstack((uv, uv[:, [2, 0, 1]], uv[:, [1, 2, 0]])) + origin
    result = estimate(points, "corner", "B4", 0.0006)
    assert result["status"] == "partial"
    assert len(result["visible_planes"]) == 3
    np.testing.assert_allclose(result["origin_m"], origin, atol=0.001)


def test_single_planar_crop_has_ambiguous_opposite_edges():
    x, y = np.meshgrid(np.linspace(0, 0.16, 81), np.linspace(0, 0.04, 21))
    p = np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size)))
    result = estimate(p, "edge", "B4", 0.002)
    assert result["reason"] == "ambiguous_parallel_edges"


def test_b2_corner_requires_native_boundary_candidate(monkeypatch):
    from dexdemo.perception import pose_geometry, pose_pcl

    def unexpected_open3d(*args):
        pytest.fail("B2 must obtain corner candidates from the PCL boundary adapter")

    monkeypatch.setattr(pose_geometry, "_o3d_plane", unexpected_open3d)
    monkeypatch.setattr(
        pose_pcl, "fit", lambda *args: {"coefficients": [], "indices": []}
    )
    u, v = np.meshgrid(np.linspace(-0.025, 0.025, 15), np.linspace(-0.025, 0.025, 15))
    xy = np.column_stack((u.ravel(), v.ravel(), np.zeros(u.size)))
    points = np.vstack((xy, xy, xy[:, [2, 0, 1]], xy[:, [1, 2, 0]]))
    result = estimate(points, "corner", "B2", 0.001)
    assert result["status"] == "unknown"
    assert result["reason"] == "insufficient_boundary_support"
