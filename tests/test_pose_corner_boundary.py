from types import SimpleNamespace

import numpy as np
import pytest

from dexdemo.perception.geometry import reconstruct
from dexdemo.perception.pose_corner_boundary import estimate_silhouette_corner
from dexdemo.perception.rgbd import RGBDFrame


def observations(background=0.72, second_offset=0.06, second_shift=0):
    views, surfaces = [], []
    for offset, camera in ((0.0, "fixed"), (second_offset, "wrist")):
        mask = np.zeros((85, 161), dtype=bool)
        left = 73 - round(offset / 0.002) + (second_shift if camera == "wrist" else 0)
        mask[29:59, left : left + 45] = True
        depth = np.where(mask, 0.6, background)
        transform = np.eye(4)
        transform[0, 3] = offset
        frame = RGBDFrame(
            np.zeros((*mask.shape, 3), np.uint8),
            depth,
            np.isfinite(depth),
            np.array([[300.0, 0.0, 80.0], [0.0, 300.0, 40.0], [0.0, 0.0, 1.0]]),
            transform,
            camera,
            "base",
            "sim",
            1,
            1,
            1,
            "fixture",
        )
        views.append(SimpleNamespace(frame=frame, instance_mask=mask))
        surfaces.append(reconstruct(frame, mask))
    return views, surfaces


ORIGIN = np.array([-0.014, -0.022, 0.6])
TOL = 0.002


def estimate(views, surfaces, center=ORIGIN, half_extent=0.008):
    return estimate_silhouette_corner(
        views, surfaces, center - half_extent, center + half_extent, TOL, {}
    )


def test_two_distinct_views_confirm_one_measured_single_face_vertex():
    result = estimate(*observations())
    assert result["status"] == "partial"
    assert result["observable"] == ["corner_origin", "unoriented_normal"]
    np.testing.assert_allclose(result["origin_m"], ORIGIN, atol=TOL)
    assert abs(result["direction"][2]) > 0.99
    assert result["stability"]["origin_m"] <= TOL
    assert result["stability"]["max_view_angle_deg"] >= 3
    assert len(result["silhouette_views"]) == 2
    assert result["residual_m"] < TOL


@pytest.mark.parametrize("background", [0.55, 0.60, np.nan])
def test_missing_nearer_or_continuous_exterior_cannot_confirm_corner(background):
    assert estimate(*observations(background=background)) is None


def test_crop_without_original_vertex_rejects():
    assert estimate(*observations(), center=ORIGIN + [0.026, 0.024, 0.0]) is None


def test_multiple_full_mask_vertices_in_roi_are_ambiguous():
    assert estimate(*observations(), half_extent=0.11) is None


@pytest.mark.parametrize("offset,shift", [(0.0, 0), (0.06, 4)])
def test_repeated_viewpoint_and_disagreeing_world_vertices_reject(offset, shift):
    assert estimate(*observations(second_offset=offset, second_shift=shift)) is None


@pytest.mark.parametrize("exterior", [0.52, 0.6, np.nan])
def test_partial_occlusion_or_missing_pixel_on_one_incident_arm_rejects(exterior):
    from dataclasses import replace

    views, surfaces = observations()
    frame = views[1].frame
    depth = frame.depth_m.copy()
    depth[28, 49] = exterior
    frame = replace(frame, depth_m=depth, valid=np.isfinite(depth))
    views[1].frame = frame
    surfaces[1] = reconstruct(frame, views[1].instance_mask)
    assert estimate(views, surfaces) is None


def test_visible_apex_in_one_view_only_cannot_define_single_face_corner():
    views, surfaces = observations()
    assert estimate(views[:1], surfaces[:1]) is None
