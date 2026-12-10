from dataclasses import replace
import json

import numpy as np
import pytest

from dexdemo.perception.rgbd import RGBDFrame


def frame():
    shape = (8, 12)
    return RGBDFrame(
        np.zeros((*shape, 3), np.uint8), np.ones(shape, np.float32), np.ones(shape, bool),
        np.array([[1000., 0., 6.], [0., 1000., 4.], [0., 0., 1.]]), np.eye(4),
        "fixed", "world", "mujoco", 1, 2, 3, "table-01",
    )


def evidence(*, image=None, mask=None, config=None):
    from dexdemo.perception.semantic_observation import (
        FrameBinding, ModelProvenance, SemanticDetection, SemanticObservation, SemanticQuery,
    )

    image = frame() if image is None else image
    if mask is None:
        mask = np.zeros(image.depth_m.shape, dtype=bool)
        mask[2:6, 2:10] = True
    return SemanticObservation(
        FrameBinding.from_frame(image, "calibration-a"),
        ModelProvenance("https://github.com/facebookresearch/sam3", "ba" * 20, "ab" * 32,
                        {"score": .8, "sizes": [8]} if config is None else config),
        (SemanticQuery("object", "coffee mug", "cup"),
         SemanticQuery("part", "mug handle", "handle", parent="cup"),
         SemanticQuery("negative", "missing plate", "plate")),
        (SemanticDetection("cup-p0", 0, mask, (2, 2, 10, 6), .92),
         SemanticDetection("handle-p1", 1, mask, (2, 2, 10, 6), .83),
         SemanticDetection("plate-p0", 2, mask, (2, 2, 10, 6), .7)),
    )


def test_round_trip_keeps_model_queries_shapes_and_canonical_geometry_label(tmp_path):
    from dexdemo.perception.semantic_observation import load_semantic_observation, save_semantic_observation

    original = evidence()
    path = tmp_path / "fixed-semantic.npz"
    save_semantic_observation(path, original)
    restored = load_semantic_observation(path)
    assert restored.digest == original.digest
    assert restored.binding.times_ns == (1, 2, 3)
    assert restored.binding.calibration == "calibration-a"
    assert restored.provenance.source_revision == "ba" * 20
    assert restored.provenance.config["score"] == .8
    assert restored.queries[0].prompt == "coffee mug"
    assert restored.queries[1].parent == "cup"
    assert [prediction.score for prediction in restored.detections] == [.92, .83, .7]
    assert restored.detections[0].box_xyxy == (2, 2, 10, 6)
    (cup,) = restored.to_instance_masks(frame(), "calibration-a")
    assert (cup.label, cup.local_id) == ("cup", "cup-p0")
    assert cup.mask.shape == (8, 12) and cup.mask.dtype == bool
    assert cup.mask[2:6, 2:10].all() and cup.mask.sum() == 32


def test_empty_predictions_preserve_query_and_provenance(tmp_path):
    from dexdemo.perception.semantic_observation import load_semantic_observation, save_semantic_observation

    original = replace(evidence(), detections=())
    path = tmp_path / "empty.npz"
    save_semantic_observation(path, original)
    restored = load_semantic_observation(path)
    assert restored.queries == original.queries and restored.to_instance_masks(frame(), "calibration-a") == ()


@pytest.mark.parametrize("change", [
    {"rgb": np.ones((8, 12, 3), np.uint8)},
    {"depth_m": np.full((8, 12), 2., np.float32)},
    {"valid": np.zeros((8, 12), bool)},
    {"rgb_time_ns": 10}, {"depth_time_ns": 10}, {"pose_time_ns": 10},
    {"camera": "wrist"}, {"base": "arm"}, {"clock": "system"}, {"scene_version": "table-02"},
    {"K": np.array([[1001., 0., 6.], [0., 1000., 4.], [0., 0., 1.]])},
    {"T_base_optical": np.array([[1., 0., 0., 1.], [0., 1., 0., 0.], [0., 0., 1., 0.], [0., 0., 0., 1.]])},
], ids=["rgb", "same-rgb-depth", "validity", "rgb-time", "depth-time", "pose-time",
        "camera", "base", "clock", "scene", "intrinsics", "extrinsics"])
def test_conversion_rejects_substituted_frame(change):
    image = frame()
    with pytest.raises(ValueError, match="binding"):
        evidence(image=image).to_instance_masks(replace(image, **change), "calibration-a")


def test_conversion_rejects_different_calibration_version():
    with pytest.raises(ValueError, match="binding"):
        evidence().to_instance_masks(frame(), "calibration-b")


@pytest.mark.parametrize("change,field", [
    ({"mask": np.ones((8, 12), np.uint8)}, "Boolean"),
    ({"mask": np.ones((4, 6), bool)}, "shape"),
    ({"box_xyxy": (2, 2, 13, 6)}, "box"),
    ({"box_xyxy": (2, 2, 2, 6)}, "box"),
    ({"box_xyxy": (2, 2, np.nan, 6)}, "box"),
    ({"score": np.nan}, "score"),
    ({"score": 1.1}, "score"),
    ({"query_index": 7}, "index"),
    ({"query_index": -1}, "index"),
    ({"local_id": "handle-p1"}, "ID"),
])
def test_invalid_detection_cannot_leave_contract(change, field):
    original = evidence()
    with pytest.raises(ValueError, match=field):
        first = replace(original.detections[0], **change)
        replace(original, detections=(first, *original.detections[1:]))


def test_evidence_remains_immutable_after_callers_change_input():
    mask = np.ones((8, 12), bool)
    config = {"options": {"scales": [1, 2]}}
    original = evidence(mask=mask, config=config)
    digest = original.digest
    mask[:] = False
    config["options"]["scales"][0] = 9
    original.to_instance_masks(frame(), "calibration-a")
    assert original.digest == digest
    assert original.detections[0].mask.all()
    assert original.provenance.config["options"]["scales"][0] == 1
    with pytest.raises(ValueError):
        original.detections[0].mask.flags.writeable = True
    with pytest.raises(TypeError):
        original.provenance.config["options"]["scales"] = (3,)


@pytest.mark.parametrize("substitution,error", [
    ("mask_bits", "digest"), ("mask_dtype", "Boolean"), ("mask_shape", "shape"),
    ("query_index", "digest"), ("instance_id", "digest"), ("provenance", "digest"),
    ("schema", "schema"),
])
def test_load_rejects_substituted_payload(tmp_path, substitution, error):
    from dexdemo.perception.semantic_observation import load_semantic_observation, save_semantic_observation

    path = tmp_path / "replacement.npz"
    save_semantic_observation(path, evidence())
    with np.load(path, allow_pickle=False) as data:
        payload = {key: data[key] for key in data.files}
    if substitution == "mask_bits":
        payload["masks"][0, 3, 3] = False
    elif substitution == "mask_dtype":
        payload["masks"] = payload["masks"].astype(np.uint8)
    elif substitution == "mask_shape":
        payload["masks"] = payload["masks"][:, :4, :6]
    else:
        manifest = json.loads(payload["manifest"].item())
        if substitution == "query_index":
            manifest["detections"][0]["query_index"] = 1
        elif substitution == "instance_id":
            manifest["detections"][0]["local_id"] = "a-new-id"
        elif substitution == "provenance":
            manifest["provenance"]["weights_sha256"] = "cd" * 32
        else:
            manifest["schema_version"] = "semantic-observation-99"
        payload["manifest"] = json.dumps(manifest)
    np.savez_compressed(path, **payload)
    with pytest.raises(ValueError, match=error):
        load_semantic_observation(path)


def test_scene_geometry_consumes_verified_object_masks():
    from dexdemo.core.task_spec import Predicate, TaskSpec
    from dexdemo.perception.rgbd import RGBDPair
    from dexdemo.perception.scene_geometry import SceneGeometry

    fixed = frame()
    wrist = replace(fixed, camera="wrist")
    task = TaskSpec(id="inspect", action="grasp", timeout_s=1.,
                    goals=[Predicate(kind="held", subject="cup:1", unit="bool")])
    geometry = SceneGeometry(task=task, kinds={"cup": "rigid"}, stationary_scene=True)
    scene = geometry.update(
        RGBDPair(fixed, wrist, 2),
        evidence(image=fixed).to_instance_masks(fixed, "calibration-a"),
        evidence(image=wrist).to_instance_masks(wrist, "calibration-a"),
        source="semantic_prediction",
    )
    (node,) = scene.nodes
    assert node.state.instance == "cup:1" and node.views == ("fixed", "wrist")
    assert len(node.observed.xyz_m) >= 32 and not scene.rejections


def test_invalid_mask_dtype_cannot_be_rebound_through_array_metadata():
    original = evidence()
    original.detections[0].mask.dtype = np.uint8
    with pytest.raises(ValueError, match="Boolean"):
        replace(original)
    with pytest.raises(ValueError, match="digest"):
        original.to_instance_masks(frame(), "calibration-a")
