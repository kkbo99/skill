import numpy as np
import pytest

from dexdemo.perception.pose_geometry import estimate


TOL = 0.001


def face(axis, start=0.0, stop=0.04):
    u, v = np.meshgrid(np.linspace(start, stop, 26), np.linspace(start, stop, 26))
    return np.roll(np.c_[np.zeros(u.size), u.ravel(), v.ravel()], axis, axis=1)


@pytest.mark.parametrize("kind", ["roi", "single_physical_face", "occluded_face"])
def test_single_patch_has_no_independent_corner_support(kind):
    points = face(2)
    if kind == "roi":
        points = points[(points[:, 0] < 0.032) & (points[:, 1] > 0.005)]
    if kind == "occluded_face":
        points = points[points[:, 0] + points[:, 1] >= 0.018]
    result = estimate(points, "corner", "B4", TOL)
    assert result["status"] == "unknown"
    assert result["origin_m"] is None
    assert result["reason"] == "insufficient_physical_corner_evidence"


def test_occlusion_on_one_of_three_faces_prevents_extrapolated_vertex():
    third = face(2)
    third = third[np.linalg.norm(third, axis=1) >= 0.018]
    result = estimate(np.vstack([face(0), face(1), third]), "corner", "B4", TOL)
    assert result["origin_m"] is None
    assert result["reason"] == "unsupported_plane_intersection"


def test_crossing_patches_have_no_physical_vertex():
    points = np.vstack([face(axis, -0.02, 0.02) for axis in range(3)])
    result = estimate(points, "corner", "B4", TOL)
    assert result["origin_m"] is None
    assert result["reason"] == "unsupported_plane_intersection"


def test_observed_trihedral_vertex_has_local_support_on_every_face():
    origin = np.array([0.05, 0.22, -0.14])
    points = np.vstack([face(axis) for axis in range(3)]) + origin
    result = estimate(points, "corner", "B4", TOL)
    assert result["status"] == "partial"
    np.testing.assert_allclose(result["origin_m"], origin, atol=TOL)
    assert result["intersection_condition"] < 2
    assert all(f["local_inliers"] >= 3 for f in result["visible_planes"])
