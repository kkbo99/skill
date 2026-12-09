from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip("open3d")

from dexdemo.perception.geometry import Surface, reconstruct
from dexdemo.perception.rgbd import RGBDFrame
from dexdemo.perception.open3d_geometry import backproject, filtered_surface, register_local, tsdf_points


def frame():
    transform = np.array([[0., -1, 0, .3], [1, 0, 0, .2], [0, 0, 1, .1], [0, 0, 0, 1]])
    return RGBDFrame(np.zeros((24, 32, 3), np.uint8), np.full((24, 32), .6),
                     np.ones((24, 32), bool), np.array([[150., 0, 15.5], [0, 145., 11.5], [0, 0, 1.]]),
                     transform, "fixed", "world", "sim", 100, 100, 100, "a")


def test_open3d_metric_backprojection_respects_nonidentity_extrinsic_and_validity():
    source = frame()
    mask = np.ones(source.depth_m.shape, bool)
    mask[0, 0] = False
    a = backproject(source, mask)
    b = reconstruct(source, mask)
    np.testing.assert_array_equal(a.uv, b.uv)
    np.testing.assert_allclose(a.xyz_m, b.xyz_m, atol=1e-7, rtol=0)
    assert len(a.xyz_m) == mask.sum()


def test_units_and_timestamp_fail_closed():
    source = frame()
    assert not len(backproject(replace(source, valid=np.zeros_like(source.valid))).xyz_m)
    with pytest.raises(ValueError, match="outside metric range"):
        backproject(replace(source, depth_m=source.depth_m * 1_000))
    with pytest.raises(ValueError, match="asynchronous"):
        backproject(replace(source, pose_time_ns=80_000_000))


def test_depth_discontinuity_and_thin_occluder_protect_normals():
    source = frame()
    z = source.depth_m.copy()
    z[:, 16:] += .004
    z[:, 19] = np.nan
    s = filtered_surface(replace(source, depth_m=z, valid=np.isfinite(z)))
    assert np.isfinite(s.normals[(s.uv[:, 0] == 5) & (s.uv[:, 1] > 0) & (s.uv[:, 1] < 23)]).all()
    assert np.isnan(s.normals[np.isin(s.uv[:, 0], [15, 16, 18, 20])]).all()


def make_surface(xyz, normals):
    return Surface(xyz, normals, np.zeros((len(xyz), 2), int), 1., "world", "sim", "a", 0)


def test_local_icp_rejects_plane_and_accepts_small_well_observed_translation():
    tiled = np.linspace(-.06, .06, 13)
    x, y = (a.ravel() for a in np.meshgrid(tiled, tiled))
    flat = np.column_stack((x, y, np.zeros_like(x)))
    plane = make_surface(flat, np.tile([0., 0., 1.], (len(x), 1)))
    assert register_local(plane, plane).reason == "degenerate_geometry"
    faces = np.vstack((flat + [0., 0., .07], np.roll(flat, 1, axis=1) + [.07, 0., 0.],
                       np.roll(flat, 2, axis=1) + [0., .07, 0.]))
    normals = np.repeat([[0., 0., 1.], [1., 0., 0.], [0., 1., 0.]], len(x), axis=0)
    target = make_surface(faces, normals)
    shift = [.002, -.001, .001]
    result = register_local(make_surface(faces - shift, normals), target)
    assert result.reason is None
    np.testing.assert_allclose(result.transform[:3, 3], shift, atol=1e-5)
    moved = make_surface(faces - [.012, 0, 0], normals)
    assert register_local(moved, target).reason == "calibration_prior_disagreement"


def test_tsdf_has_surface_in_base_frame_without_filling_invalid_input():
    source = frame()
    empty = replace(source, valid=np.zeros_like(source.valid))
    assert not len(tsdf_points([(empty, None)], stationary_scene=True))
    points = tsdf_points([(source, None)], stationary_scene=True, voxel_m=.01)
    assert len(points)
    np.testing.assert_allclose(points[:, 2], .7, atol=.012)


def test_range_gate_preserves_usable_pixels_and_rejects_missing_stationary_declaration():
    source = frame()
    depth = source.depth_m.copy()
    depth[3, 4] = .02
    result = backproject(replace(source, depth_m=depth))
    assert len(result.xyz_m) == depth.size - 1
    assert not np.any(np.all(result.uv == (4, 3), axis=1))
    with pytest.raises(ValueError, match="stationary"):
        tsdf_points([(source, None)])


def test_local_icp_rejects_incompatible_time_and_insufficient_overlap():
    xyz = np.random.default_rng(1).uniform(-.1, .1, size=(32, 3))
    normals = np.tile([0., 0., 1.], (len(xyz), 1))
    a = make_surface(xyz, normals)
    assert register_local(a, replace(a, stamp_ns=20_000_001)).reason == "incompatible_observation"
    assert register_local(a, replace(a, xyz_m=xyz + [1., 0., 0.])).reason == "insufficient_overlap"


def test_native_uint16_depth_scale_is_millimetres_per_metre():
    import open3d as o3d

    intrinsics = o3d.camera.PinholeCameraIntrinsic(2, 2, 150., 150., .5, .5)
    depth = o3d.geometry.Image(np.full((2, 2), 600, dtype=np.uint16))
    points = o3d.geometry.PointCloud.create_from_depth_image(depth, intrinsics, depth_scale=1000.)
    np.testing.assert_allclose(np.asarray(points.points)[:, 2], .6, atol=1e-7)


def test_backend_metric_support_gates_each_instance():
    from dexdemo.core.task_spec import Predicate, TaskSpec
    from dexdemo.perception.rgbd import RGBDPair
    from dexdemo.perception.scene_geometry import InstanceMask, SceneGeometry

    source = frame()
    bad = np.full(source.valid.shape, .02)
    bad[8:12, 8:12] = .6
    fixed = replace(source, depth_m=bad)
    wrist = replace(source, camera="wrist", depth_m=np.full(source.valid.shape, .02))
    task = TaskSpec(id="inspect", action="grasp", timeout_s=1.,
                    goals=[Predicate(kind="held", subject="cup:1", unit="bool")])
    graph = SceneGeometry(task=task, kinds={"cup": "rigid"}, source="test_fixture",
                          surface_backend=filtered_surface)
    bundle = [InstanceMask("cup", "untrusted-depth", np.ones(source.valid.shape, bool))]
    result = graph.update(RGBDPair(fixed, wrist, 0), bundle, bundle, source="test_fixture")
    assert {r["reason"] for r in result.rejections} == {"outside_metric_depth", "insufficient_depth"}
    assert not result.nodes


def test_icp_rejects_high_residual_even_with_full_overlap_and_no_translation():
    x, y = (a.ravel() for a in np.meshgrid(np.linspace(-.05, .05, 11), np.linspace(-.05, .05, 11)))
    flat = np.column_stack((x, y, np.zeros_like(x)))
    faces, expanded, normals = [], [], []
    for axis in range(3):
        for sign in (-1, 1):
            offset = np.roll([0., 0., float(sign)], axis)
            rotated = np.roll(flat, axis, axis=1)
            faces.append(rotated + .07 * offset)
            expanded.append(rotated + .089 * offset)
            normals.append(np.tile(offset, (len(flat), 1)))
    unit = np.concatenate(normals)
    result = register_local(make_surface(np.concatenate(expanded), unit),
                            make_surface(np.concatenate(faces), unit))
    assert result.overlap > .95
    assert result.reason == "excess_residual" and result.transform is None
    assert result.rmse_m == pytest.approx(.019, abs=1e-5)


def test_tsdf_preserves_oblique_camera_surface_and_lateral_translation():
    source = frame()
    angle = np.deg2rad(21.)
    c, s = np.cos(angle), np.sin(angle)
    pose = np.array([[c, 0., s, .31], [0., 1., 0., -.16], [-s, 0., c, .15], [0., 0., 0., 1.]])
    x = tsdf_points([(replace(source, T_base_optical=pose), None)], stationary_scene=True)
    assert len(x)
    p = pose[:3, 3] + .6 * pose[:3, 2]
    assert np.quantile(abs((x - p) @ pose[:3, 2]), .95) < .006
    assert abs(np.median(x[:, 0]) - p[0]) < .025
