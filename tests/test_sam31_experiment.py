from types import SimpleNamespace

import numpy as np
import pytest


def test_checkpoint_audit_rejects_missing_and_shape_mismatch():
    from scripts.perception.sam31_experiment import parameter_audit

    expected = {"detector.weight": SimpleNamespace(shape=(3, 2)),
                "tracker.weight": SimpleNamespace(shape=(4,))}
    actual = {"detector.weight": SimpleNamespace(shape=(2, 3)),
              "unexpected.weight": SimpleNamespace(shape=(1,))}
    audit = parameter_audit(expected, actual)
    assert audit == {"missing": ["tracker.weight"], "unexpected": ["unexpected.weight"],
                     "shape_mismatch": {"detector.weight": [[3, 2], [2, 3]]},
                     "matched": 0}


def test_record_binds_masks_to_native_resolution_and_records_absence(tmp_path):
    from scripts.perception.sam31_experiment import save_predictions

    rgb = np.zeros((8, 10, 3), np.uint8)
    with pytest.raises(ValueError, match="native image"):
        save_predictions(tmp_path, rgb, np.zeros((1, 8, 9), bool),
                         np.zeros((1, 4)), np.ones(1), np.arange(1), 1.2)
    output = tmp_path / "negative"
    row = save_predictions(output, rgb, np.empty((0, 8, 10), bool),
                           np.empty((0, 4)), np.empty(0), np.empty(0, int), 1.2)
    assert row["instances"] == 0
    assert (output / "rgb.png").is_file()
    with np.load(output / "predictions.npz", allow_pickle=False) as data:
        assert data["masks"].shape == (0, 8, 10)


def test_offline_truth_combines_compound_geometry_and_keeps_instances_distinct():
    from scripts.perception.evaluate_sam31 import target_labels

    oracle = dict(geom_name=np.array(["tool_visual", "second_cup_visual",
                                      "spoon_handle_proxy", "spoon_bowl_proxy"]),
                  labels=np.array([[[0, 5], [1, 5]], [[2, 5], [3, 5]]]))
    np.testing.assert_array_equal(target_labels(oracle, "cup"), [[1, 2], [0, 0]])
    np.testing.assert_array_equal(target_labels(oracle, "spoon"), [[0, 0], [1, 1]])
    np.testing.assert_array_equal(target_labels(oracle, "banana"), np.zeros((2, 2)))


def test_meta_tracking_requires_cuda_before_loading_checkpoint(monkeypatch, capsys, tmp_path):
    from scripts.perception import sam31_experiment

    manifest = tmp_path / "manifest.json"
    manifest.write_text('{"cases":[]}')
    monkeypatch.setattr("sys.argv", ["sam31", str(manifest), str(tmp_path), str(tmp_path),
                                     "--mode", "tracking", "--checkpoint", "/missing.pt"])
    with pytest.raises(SystemExit, match="2"):
        sam31_experiment.main()
    assert "requires the coordinated CUDA device" in capsys.readouterr().err


def test_evaluator_rejects_reordered_prompts_even_for_same_image():
    from scripts.perception.evaluate_sam31 import require_manifest_alignment

    cases = [{"id": "test", "prompts": ["cup", "banana"]}]
    report = {"mode": "image", "rows": [{"case": "test", "prompt": "banana"},
                                       {"case": "test", "prompt": "cup"}]}
    with pytest.raises(ValueError, match="manifest"):
        require_manifest_alignment(cases, report)
