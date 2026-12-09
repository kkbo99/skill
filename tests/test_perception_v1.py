import numpy as np
import pytest


def frame(**changes):
    from dexdemo.perception.rgbd import RGBDFrame
    return RGBDFrame(**(dict(
        rgb=np.zeros((9, 9, 3), np.uint8), depth_m=np.ones((9, 9), np.float32),
        valid=np.ones((9, 9), bool), K=np.array([[10., 0, 4], [0, 10., 4], [0, 0, 1]]),
        T_base_optical=np.eye(4), camera="fixed", base="world",
        clock="simulation", rgb_time_ns=100, depth_time_ns=100, pose_time_ns=100,
        scene_version="scene-1",
    ) | changes))


def test_projection_uses_optical_axes_and_base_pose():
    from dexdemo.perception.geometry import reconstruct
    pose = np.array([[0., -1, 0, 1], [1, 0, 0, 2], [0, 0, 1, 3], [0, 0, 0, 1]])
    points = reconstruct(frame(T_base_optical=pose))
    np.testing.assert_allclose(points.xyz_m[0], [1.4, 1.6, 4.])
    np.testing.assert_allclose(points.normals[40], [0., 0., -1.])
    assert points.valid_fraction == 1


def test_contract_is_immutable_and_rejects_invalid_measurements_and_oracle(tmp_path):
    from dexdemo.perception.rgbd import load_observation, save_observation
    image = np.zeros((9, 9, 3), np.uint8)
    observation = frame(rgb=image)
    image[0, 0] = 255
    assert not observation.rgb[0, 0].any()
    assert not observation.rgb.flags.writeable
    with pytest.raises(ValueError, match="positive finite"):
        frame(depth_m=np.zeros((9, 9), np.float32))
    save_observation(tmp_path / "image.npz", observation)
    assert load_observation(tmp_path / "image.npz").camera == "fixed"
    np.savez(tmp_path / "oracle.npz", geom_ids=np.full((9, 9), 7))
    with pytest.raises(ValueError, match="observation fields"):
        load_observation(tmp_path / "oracle.npz")


def test_pair_rejects_pose_skew_frame_mismatch_and_view_reuse():
    from dexdemo.perception.rgbd import RGBDPair
    fixed = frame()
    wrist = frame(camera="wrist")
    assert RGBDPair(fixed, wrist, max_skew_ns=5).wrist.camera == "wrist"
    with pytest.raises(ValueError, match="geometry frame"):
        RGBDPair(fixed, frame(camera="wrist", base="different"), 5)
    with pytest.raises(ValueError, match="asynchronous"):
        RGBDPair(fixed, frame(camera="wrist", pose_time_ns=110), 5)
    with pytest.raises(ValueError, match="distinct"):
        RGBDPair(fixed, fixed, 5)


def test_holes_and_depth_discontinuities_are_not_filled():
    from dexdemo.perception.geometry import reconstruct
    depth = np.ones((9, 9), np.float32)
    depth[:, 5:] = 2
    depth[4, 2] = np.nan
    points = reconstruct(frame(depth_m=depth, valid=np.isfinite(depth)))
    assert len(points.xyz_m) == 80
    bad = (points.uv[:, 0] == 4) | (points.uv[:, 0] == 5)
    assert np.isnan(points.normals[bad]).all()
    assert points.valid_fraction == 80 / 81


def test_task_fusion_deduplicates_voxels_and_rejects_scene_changes():
    from dexdemo.core.task_spec import Predicate, TaskSpec
    from dexdemo.perception.geometry import TaskReconstruction, reconstruct
    task = TaskSpec(id="clear", action="rigid", goals=[
        Predicate(kind="inside", subject="cup", reference="tray", unit="bool")], timeout_s=1.)
    fusion = TaskReconstruction(task, voxel_m=.02, max_points=100)
    fixed = reconstruct(frame())
    assert fusion.integrate(fixed, "spoon").reason == "outside_task"
    assert len(fusion.integrate(fixed, "cup").xyz_m) == 81
    assert len(fusion.integrate(reconstruct(frame(camera="wrist")), "cup").xyz_m) == 81
    assert fusion.integrate(reconstruct(frame(scene_version="other")), "cup").reason == "scene_changed"


def test_oracle_evaluator_scores_missing_and_wrong_masks():
    from scripts.perception.evaluate import mask_metrics
    truth = np.array([[1, 1, 0], [0, 0, 2]])
    mask = np.array([[1, 0, 1], [0, 0, 0]], dtype=bool)
    scores = mask_metrics([mask], truth, min_iou=.3)
    assert scores == {"matched_ious": [1 / 3], "true_positives": 1, "false_positives": 0,
                      "false_negatives": 1, "precision": 1., "recall": .5}
    missing = mask_metrics([], truth)
    assert missing["false_negatives"] == 2
    assert missing["precision"] is None


def test_reconstruction_worker_runs_with_observations_only(tmp_path):
    from dexdemo.perception.rgbd import save_observation
    from scripts.perception.reconstruct import run
    src = tmp_path / "observations" / "case"
    src.mkdir(parents=True)
    save_observation(src / "00-fixed.npz", frame())
    save_observation(src / "00-wrist.npz", frame(camera="wrist"))
    output = tmp_path / "reconstruction"
    run(src.parent, output)
    with np.load(output / "case" / "00-fixed.npz", allow_pickle=False) as result:
        assert result["xyz_m"].shape == (81, 3)
        assert result["scene_version"].item() == "scene-1"
        assert "labels" not in result.files
    assert (output / "case" / "00-fixed.png").is_file()


def test_reconstruction_requires_pair_and_fuses_only_bound_masks(tmp_path):
    from hashlib import sha256

    from dexdemo.core.task_spec import Predicate, TaskSpec
    from dexdemo.perception.rgbd import save_observation
    from scripts.perception.reconstruct import run

    observations = tmp_path / "observations"
    scene = observations / "case"
    scene.mkdir(parents=True)
    save_observation(scene / "00-fixed.npz", frame())
    with pytest.raises(ValueError, match="incomplete"):
        run(observations, tmp_path / "incomplete")
    save_observation(scene / "00-wrist.npz", frame(camera="wrist"))
    task = TaskSpec(id="clear", action="grasp", goals=[
        Predicate(kind="held", subject="cup", unit="bool")], timeout_s=1.)
    masks = tmp_path / "masks" / "case"
    masks.mkdir(parents=True)
    for path in scene.glob("*.npz"):
        mask = np.zeros((9, 9), bool)
        mask[2:5, 2:5] = True
        np.savez(masks / path.name, mask=mask, instance="cup",
                 observation_sha256=sha256(path.read_bytes()).hexdigest())
    output = tmp_path / "fusion"
    run(observations, output, task=task, masks=masks.parent)
    with np.load(output / "case" / "00-wrist.fusion.npz", allow_pickle=False) as result:
        assert result["reason"].item() == ""
        assert result["xyz_m"].shape == (9, 3)


def test_oracle_evaluator_rejects_wrong_view_at_same_stamp(tmp_path):
    from scripts.perception.evaluate import oracle_data

    path = tmp_path / "oracle.npz"
    np.savez(path, schema_version="oracle-1", scene_version="scene-1", stamp_ns=100,
             camera="wrist", observation_sha256="wrist-fixture")
    with pytest.raises(ValueError, match="same capture"):
        oracle_data(path, frame(), "fixed-fixture")


def test_mask_matching_prioritizes_maximum_iou_independent_of_input_order():
    from scripts.perception.evaluate import mask_metrics

    truth = np.array([[1, 1, 0]])
    partial = np.array([[True, False, False]])
    exact = truth == 1
    assert mask_metrics([partial, exact], truth) == mask_metrics([exact, partial], truth)
    assert mask_metrics([partial, exact], truth)["matched_ious"] == [1.]


def test_fusion_rejections_do_not_advance_session_state():
    from dexdemo.core.task_spec import Predicate, TaskSpec
    from dexdemo.perception.geometry import TaskReconstruction, reconstruct

    task = TaskSpec(id="cup-scan", action="grasp", goals=[
        Predicate(kind="held", subject="cup", unit="bool")], timeout_s=1.)
    fusion = TaskReconstruction(task, voxel_m=.02, max_points=81)
    assert len(fusion.integrate(reconstruct(frame()), "cup").xyz_m) == 81
    expired = 2_000_000_000
    later = frame(rgb_time_ns=expired, depth_time_ns=expired, pose_time_ns=expired)
    assert fusion.integrate(reconstruct(later), "cup").reason == "stale_observation"
    elsewhere = np.eye(4)
    elsewhere[0, 3] = 2
    assert fusion.integrate(reconstruct(frame(T_base_optical=elsewhere)), "cup").reason == "capacity_exceeded"
    assert len(fusion.integrate(reconstruct(frame(camera="wrist")), "cup").xyz_m) == 81
