import json
from hashlib import sha256

import numpy as np
import pytest

from dexdemo.perception.rgbd import RGBDFrame, save_observation


@pytest.fixture
def capture(tmp_path):
    root = tmp_path / "capture"
    case = root / "synthetic"
    for directory in ("observations", "fixtures", "oracle"):
        (case / directory).mkdir(parents=True)
    intrinsics = dict(width=8, height=8, fx=50., fy=50., cx=3.5, cy=3.5)
    pose = np.eye(4)
    pose[2, 3] = -.3
    candidates = [
        dict(candidate_id=view, optical_to_world=pose.tolist(), intrinsics=intrinsics, feasible=available)
        for view, available in (("view-00", True), ("view-01", False), ("view-02", True))
    ]
    manifest = dict(schema_version="spec40-manifest-1", case_id="synthetic", split="development",
                    target_id="target:1", target_label="target", roi_lower_m=[-.14, -.14, .16],
                    roi_upper_m=[.14, .14, .24], initial_candidate_id="view-00",
                    candidates=candidates, calibration="cal-1", scene_version="environment-1")
    (case / "manifest.json").write_text(json.dumps(manifest))
    raw = RGBDFrame(np.zeros((8, 8, 3), dtype=np.uint8), np.full((8, 8), .5), np.ones((8, 8), dtype=bool),
                    np.array([[50., 0., 3.5], [0., 50., 3.5], [0., 0., 1.]]), pose, "camera", "world",
                    "simulation", 10, 10, 10, "environment-1")
    source = case / "observations/view-00.npz"
    save_observation(source, raw)
    np.savez(case / "fixtures/view-00.npz", mask=raw.valid, source="oracle_fixture",
             observation_sha256=sha256(source.read_bytes()).hexdigest(), target_id="target:1",
             target_label="target")
    (case / "oracle/surface.npz").write_bytes(b"withheld")
    return root


def test_fixed_single_finishes_without_opening_other_views_or_oracle(capture, tmp_path):
    from scripts.perception.spec40_benchmark import replay

    output = tmp_path / "replay"
    report = replay(capture, output, "development", modes=("fixed_single",))

    row, = report["episodes"]
    step, = row["steps"]
    assert row["action"] == "ready_for_planning"
    assert row["captures"] == 1
    assert step["candidate_id"] == "view-00"
    assert step["request_before_read"]["kind"] == "initial"
    assert step["capture_times_ns"] == [10, 10, 10]
    assert step["occupancy_version"] and step["geometry_version"]
    assert (output / "replay.json").is_file()


def test_evaluation_uses_finalized_replay_and_measures_new_support(capture, tmp_path):
    from scripts.perception.spec40_benchmark import evaluate, replay

    output = tmp_path / "replay"
    score = tmp_path / "score.json"
    with pytest.raises(FileNotFoundError, match="replay.json"):
        evaluate(capture, output, score)
    replay(capture, output, "development", modes=("fixed_single",))
    np.savez(capture / "synthetic/oracle/surface.npz",
             points_m=np.array([[.005, .005, .2], [.105, .005, .2]]))
    report = evaluate(capture, output, score)

    row, = report["episodes"]
    step, = row["steps"]
    assert step["actual_gain_cells"] == 1
    assert step["actual_gain_fraction"] == .5
    assert row["false_ready"] is True
    assert row["final_coverage"] == .5


@pytest.mark.parametrize("failure, action, reason", [
    ("identity", "invalidated", "fixture_identity_conflict"),
    ("scene", "invalidated", "scene_version_changed"),
    ("depth", "insufficient_evidence", "view_budget_exhausted"),
])
def test_fixed_count_does_not_declare_readiness_after_invalid_observation(
        capture, tmp_path, failure, action, reason):
    from dataclasses import replace

    from dexdemo.perception.rgbd import load_observation
    from scripts.perception.spec40_benchmark import replay

    case = capture / "synthetic"
    path = case / "observations/view-00.npz"
    raw = load_observation(path)
    if failure == "scene":
        save_observation(path, replace(raw, scene_version="next-scene"))
    elif failure == "depth":
        save_observation(path, replace(raw, valid=np.zeros_like(raw.valid)))
    np.savez(case / "fixtures/view-00.npz", mask=raw.valid, source="oracle_fixture",
             observation_sha256=sha256(path.read_bytes()).hexdigest(),
             target_id="different-target" if failure == "identity" else "target:1", target_label="target")

    row, = replay(capture, tmp_path / "negative", "development", modes=("fixed_single",))["episodes"]
    assert row["action"] == action
    assert reason in row["reasons"]
    assert row["captures"] == 1
    if failure == "depth":
        step, = row["steps"]
        assert step["rejection"] == "no_valid_depth"


def test_active_no_reachable_candidate_reports_reason_without_reading_it(capture, tmp_path):
    from scripts.perception.spec40_benchmark import replay

    path = capture / "synthetic/manifest.json"
    manifest = json.loads(path.read_text())
    manifest["candidates"][-1]["feasible"] = False
    path.write_text(json.dumps(manifest))

    row, = replay(capture, tmp_path / "negative", "development", modes=("uncertainty",))["episodes"]
    assert row["action"] == "insufficient_evidence"
    assert "no_usable_candidate" in row["reasons"]
    step, = row["steps"]
    assert step["decision"]["request"] is None
    scores = {score.candidate_id: score.reason for score in step["decision"]["scores"]}
    assert scores == {"view-00": "repeat_view", "view-01": "unreachable", "view-02": "unreachable"}


def test_fixed_double_counts_an_occluded_first_capture(capture, tmp_path):
    from dataclasses import replace

    from dexdemo.perception.rgbd import load_observation
    from scripts.perception.spec40_benchmark import replay

    case = capture / "synthetic"
    initial = case / "observations/view-00.npz"
    frame = load_observation(initial)
    save_observation(initial, replace(frame, valid=np.zeros_like(frame.valid)))
    followup = case / "observations/view-02.npz"
    save_observation(followup, frame)
    for path in (initial, followup):
        np.savez(case / "fixtures" / path.name, mask=frame.valid, source="oracle_fixture",
                 observation_sha256=sha256(path.read_bytes()).hexdigest(),
                 target_id="target:1", target_label="target")

    row, = replay(capture, tmp_path / "double", "development", modes=("fixed_double",))["episodes"]
    assert row["captures"] == 2
    assert [step["accepted_views"] for step in row["steps"]] == [0, 1]
    assert row["action"] == "ready_for_planning"
