"""Regression checks for the dynamic MuJoCo test fixture and its separate truth."""

import numpy as np
import pytest

pytest.importorskip("mujoco")


def test_moved_fixture_truth_reassigns_old_and_new_positions():
    from scripts.perception.spec38_capture import build_scene, load_matrix, sample_oracle

    matrix = load_matrix()
    case = next(row for row in matrix["cases"] if row["id"] == "moved_revealed")
    scene = build_scene(case)
    points = np.array([[-.12, .025, .045], [.13, .025, .045], [0., 0., .24]])
    before = sample_oracle(scene, scene.at(0, 100_000_000), points, .02, 0)
    after = sample_oracle(scene, scene.at(1, 200_000_000), points, .02, 1)
    assert before["instance_id"].tolist() == ["block"]
    assert before["occupied"].tolist() == [True, False, False]
    assert after["occupied"].tolist() == [False, True, False]


def test_held_object_has_its_own_truth_and_is_excluded_from_environment():
    from scripts.perception.spec38_capture import build_scene, load_matrix, sample_oracle

    matrix = load_matrix()
    case = next(row for row in matrix["cases"] if row["id"] == "robot_held")
    scene = build_scene(case)
    held_center = np.array([[.04, -.03, .125]])
    result = sample_oracle(scene, scene.at(1, 200_000_000), held_center, .02, 1)
    assert result["instance_occupied"].tolist() == [[True]]
    assert result["held_occupied"].tolist() == [True]
    assert result["robot_occupied"].tolist() == [False]
    assert result["occupied"].tolist() == [False]
