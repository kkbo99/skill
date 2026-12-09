import numpy as np
import pytest

from dexdemo.perception.rgbd import RGBDFrame


def observation(*, depth=0.85, rotation=None, translation=(0.0, 0.0, 0.0), valid=None):
    transform = np.eye(4)
    if rotation is not None:
        transform[:3, :3] = rotation
    transform[:3, 3] = translation
    return RGBDFrame(
        rgb=np.zeros((24, 32, 3), dtype=np.uint8),
        depth_m=np.full((24, 32), depth),
        valid=np.ones((24, 32), dtype=bool) if valid is None else valid,
        K=np.array([[90.0, 11.0, 15.0], [0.0, 120.0, 11.0], [0.0, 0.0, 1.0]]),
        T_base_optical=transform,
        camera="test_camera",
        base="test_base",
        clock="synthetic",
        rgb_time_ns=1,
        depth_time_ns=1,
        pose_time_ns=1,
        scene_version="test_scene",
    )


def zero_model(**changes):
    from dexdemo.perception.uncertainty import NoiseModel

    return NoiseModel(**({
        "pixel_cov_px2": np.zeros((2, 2)),
        "depth_variance_m2": 0.0,
        "extrinsic_translation_cov_m2": np.zeros((3, 3)),
        "extrinsic_rotation_cov_rad2": np.zeros((3, 3)),
        "kinematic_translation_cov_m2": np.zeros((3, 3)),
        "kinematic_rotation_cov_rad2": np.zeros((3, 3)),
    } | changes))


def test_propagate_matches_depth_ray_and_pixel_scaling():
    from dexdemo.perception.uncertainty import propagate

    pixels = [[15, 11], [26, 19]]
    pixel_cov = np.array([[0.6, 0.13], [0.13, 0.8]])
    model = zero_model(pixel_cov_px2=pixel_cov, depth_variance_m2=9e-6)
    near = observation(depth=0.5)
    far = observation(depth=1.0)
    near_cov = propagate(near, pixels, model)
    far_cov = propagate(far, pixels, model)
    ray_off_axis = np.array([(11 - 11 * (8 / 120)) / 90, 8 / 120, 1])
    np.testing.assert_allclose(near_cov[0, 2], [0, 0, 9e-6])
    np.testing.assert_allclose(near_cov[1, 2], 9e-6 * ray_off_axis)
    np.testing.assert_allclose(far_cov[0, :2, :2], 4 * near_cov[0, :2, :2])
    np.testing.assert_allclose(near_cov, near_cov.transpose(0, 2, 1))
    assert near_cov.shape == (2, 3, 3)
    assert near_cov.dtype == np.float64
    assert (np.linalg.eigvalsh(near_cov) >= 0).all()


def test_invalid_depth_and_unknown_noise_remain_unknown():
    from dexdemo.perception.uncertainty import NoiseModel, propagate

    valid = np.ones((24, 32), dtype=bool)
    valid[11, 15] = False
    frame = observation(valid=valid)
    pixels = [[15, 11], [14, 11], [-1, 11], [32, 11], [14, 24], [14, 11]]
    known = propagate(frame, pixels, zero_model())
    assert np.isnan(known[[0, 2, 3, 4]]).all()
    np.testing.assert_array_equal(known[[1, 5]], np.zeros((2, 3, 3)))
    assert propagate(frame, np.empty((0, 2), dtype=int), zero_model()).shape == (0, 3, 3)
    assert np.isnan(propagate(frame, pixels, NoiseModel())).all()
    assert np.isnan(propagate(frame, pixels, zero_model(depth_variance_m2=None))).all()
    with pytest.raises(ValueError, match="integer"):
        propagate(frame, [[0.1, 0.0]], zero_model())


@pytest.mark.parametrize("changes", [
    {"pixel_cov_px2": [[1, 2], [0, 1]]},
    {"pixel_cov_px2": [[1e-13, 2e-13], [2e-13, 1e-13]]},
    {"depth_variance_m2": -1e-9},
    {"depth_variance_m2": np.inf},
    {"depth_variance_m2": np.array([0.1])},
    {"extrinsic_translation_cov_m2": np.eye(2)},
    {"extrinsic_rotation_cov_rad2": np.diag([0, np.nan, 1])},
])
def test_rejects_invalid_noise(changes):
    with pytest.raises(ValueError):
        zero_model(**changes)


def test_model_uses_an_immutable_copy():
    position_cov = np.eye(3)
    model = zero_model(kinematic_translation_cov_m2=position_cov)
    position_cov[0, 0] = 9.0
    np.testing.assert_array_equal(model.kinematic_translation_cov_m2, np.eye(3))
    assert not model.kinematic_translation_cov_m2.flags.writeable


def rotate_xyz(points, angles):
    """Apply finite X, then Y, then Z rotations, broadcasting over samples."""
    x, y, z = np.asarray(points).T
    cosine, sine = np.cos(angles).T, np.sin(angles).T
    y, z = cosine[0] * y - sine[0] * z, sine[0] * y + cosine[0] * z
    x, z = cosine[1] * x + sine[1] * z, -sine[1] * x + cosine[1] * z
    return np.stack((cosine[2] * x - sine[2] * y, sine[2] * x + cosine[2] * y, z), axis=-1)


def sample_points(frame, nominal, perturbations):
    """Independently evaluate finite optical and base-axis pose perturbations."""
    u, v, depth = (nominal + perturbations[..., :3]).T
    fx, skew, cx = frame.K[0]
    _, fy, cy = frame.K[1]
    ray_y = (v - cy) / fy
    ray_x = (u - cx - skew * ray_y) / fx
    optical = np.stack((depth * ray_x, depth * ray_y, depth), axis=-1)
    calibrated = rotate_xyz(optical, perturbations[..., 6:9]) + perturbations[..., 3:6]
    transform = frame.T_base_optical
    base = calibrated @ transform[:3, :3].T + transform[:3, 3]
    return rotate_xyz(base, perturbations[..., 12:15]) + perturbations[..., 9:12]


def validation_metrics():
    """Recompute finite differences and nonlinear Gaussian sampling evidence."""
    from dexdemo.perception.uncertainty import pose_jacobians, projection_jacobian, propagate

    seed = 40
    sample_count = 60_000
    step = 1e-6
    rng = np.random.default_rng(seed)
    model = zero_model(
        pixel_cov_px2=[[0.60, 0.13], [0.13, 0.80]],
        depth_variance_m2=9e-6,
        extrinsic_translation_cov_m2=np.diag([2.0, 3.0, 4.0]) * 1e-6,
        extrinsic_rotation_cov_rad2=[[36e-6, 5e-6, 0], [5e-6, 25e-6, 0], [0, 0, 16e-6]],
        kinematic_translation_cov_m2=np.diag([3.0, 5.0, 2.0]) * 1e-6,
        kinematic_rotation_cov_rad2=np.diag([9.0, 36.0, 25.0]) * 1e-6,
    )
    blocks = (model.pixel_cov_px2, np.array([[model.depth_variance_m2]]),
              model.extrinsic_translation_cov_m2, model.extrinsic_rotation_cov_rad2,
              model.kinematic_translation_cov_m2, model.kinematic_rotation_cov_rad2)
    perturbations = np.column_stack([
        rng.multivariate_normal(np.zeros(len(block)), block, size=sample_count) for block in blocks
    ])
    rotation = rotate_xyz(np.eye(3), np.array([0.23, -0.37, 0.69])).T
    cases = []
    for name, frame, uv in (
        ("center_near", observation(depth=0.45), [15, 11]),
        ("off_axis_near", observation(depth=0.85, rotation=rotation,
                                      translation=(0.32, -0.18, 0.50)), [28, 4]),
        ("off_axis_far", observation(depth=1.6, rotation=rotation,
                                     translation=(-0.39, 0.24, 0.18)), [3, 20]),
    ):
        depth = float(frame.depth_m[uv[1], uv[0]])
        nominal = np.array([*uv, depth])
        axis_steps = step * np.eye(15)
        numeric = ((sample_points(frame, nominal, axis_steps)
                    - sample_points(frame, nominal, -axis_steps)) / (2 * step)).T
        optical = np.linalg.solve(frame.K, np.array([*uv, 1])) * depth
        transform = frame.T_base_optical
        jacobian = np.column_stack((
            transform[:3, :3] @ projection_jacobian(frame.K, [uv], [depth])[0],
            *(block[0] for block in pose_jacobians(transform, optical[None, :])),
        ))
        analytical = propagate(frame, [uv], model)[0]
        empirical = np.cov(sample_points(frame, nominal, perturbations), rowvar=False)
        depth_only = propagate(frame, [uv], zero_model(depth_variance_m2=model.depth_variance_m2))[0]
        cases.append({
            "case": name,
            "pixel_uv": uv,
            "depth_m": depth,
            "K": frame.K.tolist(),
            "T_base_optical": transform.tolist(),
            "max_abs_jacobian_error_by_block": [
                float(np.max(np.abs(jacobian[:, axis] - numeric[:, axis])))
                for axis in (slice(0, 2), slice(2, 3), slice(3, 6),
                             slice(6, 9), slice(9, 12), slice(12, 15))
            ],
            "analytical_cov_m2": analytical.tolist(),
            "monte_carlo_cov_m2": empirical.tolist(),
            "relative_frobenius_error": float(np.linalg.norm(analytical - empirical) / np.linalg.norm(empirical)),
            "depth_only_relative_frobenius_error": float(
                np.linalg.norm(depth_only - empirical) / np.linalg.norm(empirical)),
        })
    return {
        "evidence": "synthetic numerical validation",
        "numpy_version": np.__version__,
        "seed": seed,
        "sample_count_per_case": sample_count,
        "finite_difference_step_per_input_unit": step,
        "covariance_blocks_in_order": [
            "pixel_u_v_px2", "optical_depth_m2", "extrinsic_translation_m2", "extrinsic_rotation_rad2",
            "kinematic_translation_m2", "kinematic_rotation_rad2",
        ],
        "input_covariances": [block.tolist() for block in blocks],
        "thresholds": {"max_abs_jacobian_error": 1e-8, "max_relative_frobenius_error": 0.02,
                       "min_depth_only_relative_frobenius_error": 0.2},
        "cases": cases,
    }


def test_covariances_agree_with_finite_differences_and_monte_carlo():
    metrics = validation_metrics()
    thresholds = metrics["thresholds"]
    for case in metrics["cases"]:
        assert max(case["max_abs_jacobian_error_by_block"]) < thresholds["max_abs_jacobian_error"]
        assert case["relative_frobenius_error"] < thresholds["max_relative_frobenius_error"]
        assert case["depth_only_relative_frobenius_error"] > thresholds["min_depth_only_relative_frobenius_error"]
