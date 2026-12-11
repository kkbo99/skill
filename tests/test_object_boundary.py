from dataclasses import replace

import numpy as np
import pytest

from dexdemo.perception.rgbd import RGBDPair
from test_pose_boundary import frame_fixture

LO = [-1., -1., 0.]
HI = [1., 1., 1.]


@pytest.mark.parametrize("z,label", [(.65, "unknown_contour"), (.55, "foreground_occlusion"),
                                     (.6, "unknown_contour"), (np.nan, "missing_depth")])
def test_d0_contour_types(z, label):
    from dexdemo.perception.object_boundary import observe_boundary
    frame, mask = frame_fixture(z)
    rows = observe_boundary(frame, mask, LO, HI, tolerance_m=.003)["samples"]
    assert len(rows) == 68
    assert {r["boundary_type"] for r in rows} == {label}


def test_crop_and_fov_provenance():
    from dexdemo.perception.object_boundary import observe_boundary
    frame, mask = frame_fixture(.65)
    mask[:5, 6:27] = True
    frame = replace(frame, depth_m=np.where(mask, .6, .65))
    result = observe_boundary(frame, mask, LO, HI, tolerance_m=.003)
    assert sum(r["boundary_type"] == "fov_truncation" for r in result["samples"]) == 21
    crop = observe_boundary(frame, mask, [-.003, -.003, .59], [.003, .003, .61], tolerance_m=.003)
    assert not crop["samples"] and crop["roi_excluded_contour_pixels"] > 0


def test_crease_interior():
    from dexdemo.perception.object_boundary import observe_boundary
    frame, mask = frame_fixture(.65)
    depth = np.where(mask, .6 + abs(np.arange(mask.shape[1]) - 16) * .0015, .65)
    result = observe_boundary(replace(frame, depth_m=depth), mask, LO, HI, tolerance_m=.003)
    assert any(row["uv"][0] == 16 for row in result["curvature_samples"])


def test_distinct_view_metric_projection_and_no_promotion():
    from dexdemo.perception.object_boundary import compare_boundary_views
    frame, mask = frame_fixture(.65)
    transform = np.eye(4)
    transform[0, 3] = .004
    wrist = replace(frame, camera="wrist", T_base_optical=transform,
                    depth_m=np.roll(frame.depth_m, -2, axis=1))
    second = np.roll(mask, -2, axis=1)
    pair = RGBDPair(frame, wrist, 0)
    rows = compare_boundary_views(pair, mask, second, LO, HI, tolerance_m=.003)["samples"]
    assert len(rows) == 68
    assert sum(r["cross_view"] == "corresponding_contour" for r in rows) == 64
    assert sum(r["cross_view"] == "normal_unmeasured" for r in rows) == 4
    assert all(r["boundary_type"] == "unknown_contour" for r in rows)
    conflict = RGBDPair(frame, replace(wrist, depth_m=wrist.depth_m - .03), 0)
    rows = compare_boundary_views(conflict, mask, second, LO, HI, tolerance_m=.003)["samples"]
    assert all(r["cross_view"] == "foreground_depth" for r in rows)
    duplicate = RGBDPair(frame, replace(frame, camera="second"), 0)
    rows = compare_boundary_views(duplicate, mask, mask, LO, HI, tolerance_m=.003)["samples"]
    assert all(r["cross_view"] == "same_viewpoint" for r in rows)


def test_native_optical_depth_scaling_and_nan():
    import os
    if not os.environ.get("DEXDEMO_TEST_ORGANIZED_PCL"):
        pytest.skip("requires rebuilt PCL 1.15.1 bridge")
    from dexdemo.perception.object_boundary import observe_boundary
    for foreground, background, expected in [(.6, .65, 2), (.6, .55, 4), (.6, np.nan, 1),
                                               (.6, .609, 2), (1.2, 1.209, 0)]:
        frame, mask = frame_fixture(background)
        depth = np.where(mask, foreground, background)
        frame = replace(frame, depth_m=depth, valid=np.isfinite(depth))
        rows = observe_boundary(frame, mask, LO, [1.,1.,2.], tolerance_m=.003, relative_step=.01)["samples"]
        labels = [r["pcl_label_bits"] for r in rows]
        if np.isnan(background):
            # PCL's directional search across NaNs can leave the corner unlabelled.
            assert labels.count(1) == 67 and labels.count(0) == 1
        else:
            assert set(labels) == {expected}


def test_contour_tangent_uses_measured_metric_segment_and_rejects_corner():
    from dexdemo.perception.object_boundary import observe_boundary
    frame, mask = frame_fixture(.65)
    result = observe_boundary(frame, mask, LO, HI, tolerance_m=.003)
    rows = {tuple(r["uv"]):r for r in result["samples"]}
    straight = rows[16, 5]["tangent_segment"]
    assert abs(straight["axis_unsigned"][0]) == pytest.approx(1.)
    assert straight["span_m"] == pytest.approx(.008)
    assert straight["max_residual_m"] < 1e-10
    assert straight["uv"] == [[14, 5], [15, 5], [16, 5], [17, 5], [18, 5]]
    assert rows[6, 5]["tangent_segment"] is None
