import numpy as np
import pytest


def test_routing_preserves_separate_objects_and_parts_and_filters_aliases_and_negatives():
    from scripts.perception.sem42_predict import route_candidates

    def proposal(query, index, mask, score):
        return (query, index, mask, (0., 0., 6., 6.), score)

    first = np.zeros((6, 6), bool)
    first[:3, :3] = True
    other = np.zeros_like(first)
    other[3:, 3:] = True
    part = np.zeros_like(first)
    part[:2, :2] = True
    queries = [
        {"text": "cup", "role": "object", "label": "cup"},
        {"text": "mug", "role": "object", "label": "cup"},
        {"text": "cup handle", "role": "part", "label": "cup_handle", "parent": "cup"},
        {"text": "elephant", "role": "negative", "label": "elephant"},
    ]
    candidates = [proposal(0, 0, first, .82), proposal(0, 1, other, .72),
                  proposal(1, 0, first, .92), proposal(2, 0, part, .78),
                  proposal(3, 0, other, .99), proposal(0, 2, other, .25)]
    kept, audit = route_candidates(queries, candidates)
    assert [(q, i) for q, i, *_ in kept] == [(0, 1), (1, 0), (2, 0)]
    reasons = {(record["query_index"], record["raw_index"]): record for record in audit}
    assert reasons[0, 0]["reason"] == "duplicate_mask"
    assert reasons[3, 0]["reason"] == "negative_query"
    assert reasons[0, 2]["reason"] == "below_threshold"
    assert reasons[2, 0]["parent_id"] == "q1:0"


def test_manifest_does_not_allow_replaying_duplicate_case_ids_or_escaping_capture_root():
    from scripts.perception.sem42_predict import parse_cases

    item = {"id": "safe", "scene": "scene", "images": ["00-fixed"], "prompts": ["cup"]}
    with pytest.raises(ValueError, match="duplicate case"):
        parse_cases({"cases": [item, item]})
    with pytest.raises(ValueError, match="capture identifier"):
        parse_cases({"cases": [dict(item, images=["../other"])]})


def test_historical_masks_cannot_bypass_predictor_ingress_binding(tmp_path):
    from hashlib import sha256

    from scripts.perception.scene_replay import read_masks

    frame_file = tmp_path / "frame.npz"
    frame_file.write_bytes(b"same saved RGB-D")
    legacy = tmp_path / "legacy.npz"
    np.savez(legacy, source="semantic_prediction", observation_sha256=sha256(frame_file.read_bytes()).hexdigest(),
             masks=np.ones((1, 5, 6), bool), labels=["cup"], local_ids=["rgb-only"])
    with pytest.raises(ValueError, match="predictor-ingress evidence"):
        read_masks(legacy, frame_file, "semantic_prediction", calibration="calibrated")


def test_native_predictions_reject_out_of_shape_and_support_empty_masks():
    from scripts.perception.sem42_predict import _native_arrays

    blank = dict(masks=np.zeros((0, 1, 4, 6)), boxes=np.zeros((0, 4)), scores=np.zeros(0))
    assert _native_arrays(blank, (4, 6))[0].shape == (0, 4, 6)
    wrong = dict(blank, masks=np.zeros((0, 4, 5)))
    with pytest.raises(ValueError, match="native image resolution"):
        _native_arrays(wrong, (4, 6))


def test_run_report_uses_its_own_schema_without_mutating_the_frozen_policy():
    from scripts.perception.sem42_predict import run_report_header

    frozen = {"schema": "sem42-policy-1", "policy": {"score_threshold": .5}}
    report = run_report_header(frozen, cold_load_ms=12.5)
    assert report == {"schema": "sem42-run-1", "policy": {"score_threshold": .5}, "cold_load_ms": 12.5}
    assert frozen["schema"] == "sem42-policy-1"


def test_semantic_capture_pairs_are_validated_against_the_frozen_image_index(tmp_path):
    from dexdemo.perception.rgbd import RGBDFrame, save_observation
    from scripts.perception.reconstruct import observation_pairs

    obs = tmp_path / "observations"
    (obs / "novel").mkdir(parents=True)
    (tmp_path / "matrix.json").write_text('{"timestamps_ns":[1],"cases":[{"id":"novel"}]}')
    for role in ("fixed", "wrist"):
        frame = RGBDFrame(np.zeros((2, 3, 3), np.uint8), np.ones((2, 3)), np.ones((2, 3), bool),
                         np.eye(3), np.eye(4), role, "world", "sim", 1, 1, 1, "novel")
        save_observation(obs / "novel" / f"00-{role}.npz", frame)
    required = {("novel", "00-fixed"), ("novel", "00-wrist")}
    assert len(list(observation_pairs(obs, expected_images=required))) == 1
    with pytest.raises(ValueError, match="frozen image index"):
        list(observation_pairs(obs, expected_images={("novel", "00-fixed")}))
