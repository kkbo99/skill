from hashlib import sha256
import json

import cv2
import numpy as np
import pytest

from dexdemo.perception.rgbd import load_observation
from scripts.perception.pose46_semantic_grade import read_prediction
from scripts.perception.pose46_semantic_integration import CAMERAS, CASE, prepare


def test_worker_c_import_excludes_privileged_annotations_and_keeps_camera_identity(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    for camera in CAMERAS:
        meta = dict(camera=camera, simulated=True, depth_unit_m=.001, depth_encoding="uint16, 0 = invalid",
                    intrinsics=dict(width=6, height=4, cx=2.5, cy=1.5, fx=100., fy=100.),
                    T_table_from_camera_optical=np.eye(4).tolist(), depth_range_m=[.4, 6.],
                    coverage={"objects": {"hidden_part": [100, 200]}})
        (source / f"rgbd_{camera}.json").write_text(json.dumps(meta))
        cv2.imwrite(str(source / f"rgbd_{camera}_color.png"), np.zeros((4, 6, 3), np.uint8))
        cv2.imwrite(str(source / f"rgbd_{camera}_depth.png"), np.full((4, 6), 501, np.uint16))
    first = tmp_path / "first"
    prepare(source, first)
    for camera in CAMERAS:
        meta_path = source / f"rgbd_{camera}.json"
        meta = json.loads(meta_path.read_text())
        meta["coverage"] = {"unknown_object": [1, 2, 3]}
        meta_path.write_text(json.dumps(meta))
    second = tmp_path / "second"
    prepare(source, second)
    for name in ("calibration.json", "inputs.json", "manifest.json", "frozen-policy.json"):
        assert (first / name).read_bytes() == (second / name).read_bytes()
    for camera in CAMERAS:
        path = f"observations/{CASE}/{camera}.npz"
        before, after = [load_observation(d / path) for d in (first, second)]
        assert before.camera == after.camera == camera
        assert before.scene_version == after.scene_version
        np.testing.assert_array_equal(before.depth_m, np.full((4, 6), .501))


def test_independent_grader_rejects_swapped_artifact_and_report(tmp_path):
    images = []
    for name in CAMERAS:
        target = tmp_path / CASE / name
        target.mkdir(parents=True)
        (target / "semantic.npz").write_bytes(name.encode())
        images.append(dict(case=CASE, scene=CASE, image=name, semantic_sha256=sha256(name.encode()).hexdigest()))
    report = tmp_path / "report.json"
    report.write_text(json.dumps({"images": images}))
    result = {"report_sha256": sha256(report.read_bytes()).hexdigest()}
    (tmp_path / CASE / CAMERAS[0] / "semantic.npz").write_bytes(CAMERAS[1].encode())
    with pytest.raises(ValueError, match="mask artifact changed"):
        read_prediction(tmp_path, result, CAMERAS[0], "bowl")
    report.write_text(json.dumps({"images": list(reversed(images))}))
    with pytest.raises(ValueError, match="result and SAM report mismatch"):
        read_prediction(tmp_path, result, CAMERAS[0], "bowl")
    result["report_sha256"] = sha256(report.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="capture index"):
        read_prediction(tmp_path, result, CAMERAS[0], "bowl")
