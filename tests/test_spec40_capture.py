"""Check the capture boundary without requiring an OpenGL context."""

import numpy as np
import pytest


pytest.importorskip("mujoco")


def test_public_manifest_excludes_geometry_and_exposes_feasible_camera_poses():
    from scripts.perception.spec40_capture import build_scene, load_matrix, public_manifest

    matrix = load_matrix()
    case = next(row for row in matrix["cases"] if row["id"] == "blocked_endpoints")
    scene = build_scene(matrix, case)
    manifest = public_manifest(matrix, case, scene.version)

    assert set(manifest) == {
        "schema_version", "case_id", "split", "target_id", "target_label", "roi_lower_m", "roi_upper_m",
        "initial_candidate_id", "candidates", "scene_version", "calibration", "fixed_order",
        "feasibility_scope", "observation_cost_units",
    }
    assert len(manifest["candidates"]) == 8
    assert [row["candidate_id"] for row in manifest["candidates"] if row["feasible"]] == ["view-00"]
    for row in manifest["candidates"]:
        assert set(row) == {"candidate_id", "optical_to_world", "intrinsics", "feasible"}
        pose = np.asarray(row["optical_to_world"])
        rotation = pose[:3, :3]
        np.testing.assert_allclose(rotation.T @ rotation, np.eye(3), atol=1e-12)
        optical = (np.asarray(matrix["camera_aim_m"]) - pose[:3, 3]) @ rotation
        np.testing.assert_allclose(optical[:2], 0., atol=1e-12)
        assert optical[2] > 0


def test_oracle_surface_samples_contain_target_and_exclude_occluders():
    from scripts.perception.spec40_capture import build_scene, load_matrix, oracle_surface

    matrix = load_matrix()
    case = next(row for row in matrix["cases"] if row["id"] == "occluded_roi")
    scene = build_scene(matrix, case)
    points = oracle_surface(scene, matrix["oracle_spacing_m"])

    assert len(points) > 1000
    assert (points[:, 1] > -.06).all()  # The screen is centered at y=-.12.
    assert np.any(np.all((points >= case["roi_lower_m"]) & (points <= case["roi_upper_m"]), axis=1))
