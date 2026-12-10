from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from dexdemo.perception.rgbd import RGBDFrame, save_observation
from scripts.perception.sam31_experiment import save_predictions


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def evaluation_files(tmp_path):
    capture = tmp_path / "capture"
    run = tmp_path / "run"
    archive = Path("scene") / "00-fixed.npz"
    observation = capture / "observations" / archive
    oracle = capture / "oracle" / archive
    for path in (observation, oracle):
        path.parent.mkdir(parents=True)
    rgb = np.zeros((3, 6, 3), dtype=np.uint8)
    frame = RGBDFrame(
        rgb, np.ones((3, 6)), np.ones((3, 6), dtype=bool), np.eye(3), np.eye(4),
        "fixed", "base", "sim", 20, 20, 20, "scene-v1",
    )
    save_observation(observation, frame)
    plane = np.full((3, 6, 2), -1)
    plane[:2, :2] = (0, 5)
    plane[:2, 2:4] = (1, 5)
    plane[2, 4:] = (2, 5)
    plane[1, 4:] = (3, 5)
    np.savez_compressed(
        oracle, schema_version="oracle-1", scene_version="scene-v1", camera="fixed",
        stamp_ns=20, observation_sha256=digest(observation), labels=plane,
        geom_name=np.array(["tool_visual", "second_cup_visual", "lid_proxy", "bin_shell_proxy"]),
    )
    prompts = [
        "cup",
        {"text": "trash can", "label": "trash_can", "role": "object"},
        {"text": "trash can lid", "label": "trash_can_lid", "role": "part", "parent": "trash_can"},
        "cup handle",
        "banana",
        "stapler",
    ]
    masks = [(plane[..., 0] == 0), (plane[..., 0] == 2) | (plane[..., 0] == 3), (plane[..., 0] == 2)]
    instances = [[masks[0], masks[0]], [masks[1]], [masks[2]], [masks[0]], [masks[0]], [masks[0]]]
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"cases": [
        {"id": "case", "scene": "scene", "images": ["00-fixed"], "prompts": prompts},
    ]}))
    rows = []
    for index, (prompt, predictions) in enumerate(zip(prompts, instances)):
        path = run / "case" / "00-fixed" / f"{index:02d}"
        count = len(predictions)
        scores = np.full(count, .49 if index == 5 else .5)
        save_predictions(path, rgb, np.asarray(predictions).reshape(count, 3, 6),
                         np.zeros((count, 4)), scores, np.arange(count), 2)
        rows.append(dict(case="case", scene="scene", image="00-fixed", prompt_index=index,
                         prompt=prompt if isinstance(prompt, str) else prompt["text"],
                         observation_sha256=digest(observation), rgb_sha256=digest(path / "rgb.png"),
                         predictions_sha256=digest(path / "predictions.npz"),
                         routing=[dict(raw_index=i, reason="below_score" if index == 5 else "accepted",
                                       local_id=None) for i in range(count)]))
    (run / "report.json").write_text(json.dumps(dict(
        manifest_sha256=digest(manifest), rows=rows, policy={"score_threshold": .5},
    )))
    return manifest, run, capture


def test_cli_reports_mask_errors_and_unscored_parts(evaluation_files, tmp_path):
    output = tmp_path / "output.json"
    result = subprocess.run([sys.executable, "-m", "scripts.perception.evaluate_sem42",
                             *map(str, evaluation_files), str(output)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    report = json.loads(output.read_text())
    cup, _, lid, handle, banana, stapler = report["rows"]
    assert cup["matched_ious"] == [1.0]
    assert (cup["precision"], cup["recall"]) == (0.5, 0.5)
    assert lid["parent_evidence"]["pairs"][0]["containment"] == 1.0
    assert lid["same_prompt_duplicate_pairs"] == []
    assert cup["same_prompt_duplicate_pairs"] == [{"prediction_ids": [0, 1], "iou": 1.0}]
    assert (handle["status"], handle["reason"], handle["precision"]) == (
        "unscored", "no independent part mask", None,
    )
    assert (banana["false_positives"], banana["negative_clean"]) == (1, False)
    assert (stapler["false_positives"], stapler["negative_clean"]) == (0, True)
    assert (stapler["raw_proposals"], stapler["predictions"]) == (1, 0)
    assert stapler["routing_counts"] == {"below_score": 1}
    assert report["per_scene"]["scene"]["true_positives"] == 3
    assert report["per_role"]["negative"]["negative_false_alarm_rate"] == 0.5


@pytest.mark.parametrize("tampering, message", [
    ("observation_digest", "Prediction observation digest"),
    ("oracle_timestamp", "Oracle and observation"),
    ("native_shape", "native resolution"),
    ("manifest_coverage", "row coverage"),
    ("prediction_bytes", "Prediction artifact digest"),
    ("rgb_bytes", "Prediction RGB differs"),
    ("routing_coverage", "Routing coverage"),
    ("score_policy", "score threshold"),
])
def test_cli_rejects_unbound_or_misaligned_evidence(evaluation_files, tmp_path, tampering, message):
    manifest, run, capture = evaluation_files
    path = run / "case" / "00-fixed" / "00"
    report_path = run / "report.json"
    report = json.loads(report_path.read_text())
    row = report["rows"][0]
    if tampering == "observation_digest":
        row["observation_sha256"] = "0" * 64
    if tampering == "oracle_timestamp":
        oracle = capture / "oracle" / "scene" / "00-fixed.npz"
        with np.load(oracle) as source:
            fields = dict(source)
        np.savez_compressed(oracle, **(fields | {"stamp_ns": 21}))
    if tampering in {"native_shape", "prediction_bytes"}:
        prediction = path / "predictions.npz"
        with np.load(prediction) as source:
            fields = dict(source)
        np.savez_compressed(prediction, **(fields | {"masks": fields["masks"][:, :1]}))
        if tampering == "native_shape":
            row["predictions_sha256"] = digest(prediction)
    if tampering == "manifest_coverage":
        report["rows"].pop()
    if tampering == "rgb_bytes":
        from PIL import Image

        Image.fromarray(np.ones((3, 6, 3), dtype=np.uint8)).save(path / "rgb.png")
        row["rgb_sha256"] = digest(path / "rgb.png")
    if tampering == "routing_coverage":
        row["routing"].pop()
    if tampering == "score_policy":
        report["policy"]["score_threshold"] = .7
    report_path.write_text(json.dumps(report))
    output = tmp_path / "output.json"
    result = subprocess.run([sys.executable, "-m", "scripts.perception.evaluate_sem42",
                             str(manifest), str(run), str(capture), str(output)], capture_output=True, text=True)
    assert result.returncode != 0
    assert message in result.stderr
    assert not output.exists()
