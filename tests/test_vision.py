import math

import cv2
import numpy as np
import pytest

from dexdemo.perception.camera import StaticCamera
from dexdemo.perception.vision import Vision


@pytest.fixture
def image(tmp_path):
    """A noisy still with a red disc; no calibration attached."""
    rng = np.random.default_rng(0)
    img = cv2.GaussianBlur(rng.integers(150, 230, (480, 640, 3), np.uint8), (5, 5), 0)
    cv2.circle(img, (200, 150), 12, (30, 30, 210), -1, cv2.LINE_AA)
    cv2.imwrite(str(tmp_path / "s.png"), img)
    return tmp_path / "s.png"


def test_static_image(cfg, image):
    v = Vision(StaticCamera(image), cfg)
    f = v.capture_image()
    d = v.detect_object(f, "red")
    assert d["ok"] and math.dist(d["px"], (200, 150)) < 1 and d["confidence"] > 0.8
    assert {"target_id", "frame", "stamp", "reason"} <= set(d)
    assert math.dist(v.detect_object(f, "red", roi=(170, 120, 60, 60))["px"], (200, 150)) < 1
    assert v.detect_object(f, "green")["reason"] == "target_not_found"
    assert "unknown_label" in v.detect_object(f, "purple")["reason"]


def test_uncalibrated_camera_gives_no_3d(cfg, image):
    v = Vision(StaticCamera(image), cfg)
    p = v.get_object_pose(v.capture_image(), "red")
    assert not p["ok"] and p["reason"] == "camera_not_calibrated" and "position" not in p


def test_mock_scene_geometry(make):
    c = make()
    f = c.vision.capture_image()
    p = c.vision.get_object_pose(f, "red")
    assert math.dist(p["position"], c.robot.objects["red"]) < 0.0005
    assert set(c.vision.detect_containers(f)) == {"container_left", "container_right"}
    tips = c.vision.detect_tweezer_tips(f)
    assert tips["both_visible"]
    mid = c.vision.on_plane(f, tips["midpoint"], c.robot.true_tip[2])
    assert math.dist(mid, c.robot.true_tip) < 0.0005
