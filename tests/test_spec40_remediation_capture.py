"""Validate the independent #40 remediation fixture without rendering RGB-D."""

from pathlib import Path

import pytest


pytest.importorskip("mujoco")


def test_remediation_holdout_has_independent_target_and_clutter():
    from scripts.perception.spec40_capture import CONFIG, build_scene, load_matrix, public_manifest

    remediation_path = Path("config/perception/spec40-remediation-capture.json")
    assert remediation_path.is_file(), "the remediation needs its own capture matrix"
    original = load_matrix(CONFIG)
    remediation = load_matrix(remediation_path)
    case, = remediation["cases"]

    assert case["split"] == "holdout"
    for field in ("id", "seed", "target_id", "target_label"):
        assert all(case[field] != frozen[field] for frozen in original["cases"])
    for frozen in original["cases"]:
        assert case["target"] != frozen["target"]
        assert case["occluders"] != frozen["occluders"]
        assert (case["roi_lower_m"], case["roi_upper_m"]) != (frozen["roi_lower_m"], frozen["roi_upper_m"])

    scene = build_scene(remediation, case)
    manifest = public_manifest(remediation, case, scene.version)
    assert manifest["case_id"] == case["id"]
    assert manifest["split"] == "holdout"
    assert "target" not in manifest and "occluders" not in manifest
    assert manifest["candidates"][0]["feasible"]
    assert sum(row["feasible"] for row in manifest["candidates"]) > 1
