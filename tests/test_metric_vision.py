import math

import cv2
import numpy as np
import pytest

from dexdemo.perception.camera import Frame
from dexdemo.perception.vision import Vision


@pytest.fixture
def scene():
    transform = np.diag([1., -1., -1., 1.])
    transform[2, 3] = .5
    return Frame(np.full((320, 480, 3), 220, np.uint8), 123., "cam", "static",
                 np.array([[1000., 0, 240], [0, 1000., 160], [0, 0, 1.]]), None, transform)


def test_battery_size_colour_and_roi(cfg, scene):
    v = Vision(None, cfg)
    for x, radius, color in [(70, 34, (90,)*3), (160, 20, (0, 0, 255)), (240, 20, (100,)*3)]:
        cv2.circle(scene.image, (x, 160), radius, color, -1)
    d = v.detect_object(scene, "battery")
    assert d["ok"] and len(d["all"]) == 1
    assert v.get_object_pose(scene, "battery")["position"] == pytest.approx((0, 0, .0016), abs=.0005)
    scene.K = None
    assert v.detect_object(scene, "battery", (205, 120, 80, 80))["px"] == pytest.approx((240, 160), abs=1)
    assert v.get_object_pose(scene, "battery")["reason"] == "camera_not_calibrated"


def test_tool_yaw_and_calibration(cfg, scene):
    v = Vision(None, cfg)
    assert not v.estimate_tweezer_pose(scene)["valid"]
    cv2.circle(scene.image, (240, 160), 8, (255, 255, 0), -1)
    for x in (220, 260):
        cv2.circle(scene.image, (x, 40), 6, (200, 40, 200), -1)
    p = v.estimate_tweezer_pose(scene)
    assert p["valid"] and p["ok"] and p["stamp"] == scene.stamp
    assert p["position"] == pytest.approx((0, 0, .045))
    assert p["yaw"] == pytest.approx(math.pi / 2)
    scene.K = None
    assert v.detect_tweezer(scene)["ok"]
    assert not v.estimate_tweezer_pose(scene)["valid"]


def test_stand_and_cell_mock_projection(make):
    c = make(hold=False)
    frame = c.vision.capture_image()
    pose = c.vision.detect_tweezer(frame)
    assert pose["valid"] and pose["frame_id"] == c.config.require("robot.frames.base")
    assert pose["position"][:2] == pytest.approx(c.robot.tool_pose[:2], abs=.0005)
    assert pose["yaw"] == pytest.approx(c.robot.tool_pose[2], abs=.01)
    cell = c.vision.get_object_pose(frame, "battery")
    assert cell["position"] == pytest.approx(c.robot.objects["battery"], abs=.0005)
    assert math.dist(*cell["grasp_points"]) == pytest.approx(.02)
    assert cell["surface_position"][2] == pytest.approx(.0032)


def test_lifted_cell_and_placement(make):
    c = make()
    robot, v = c.robot, c.vision
    origin = tuple(robot.objects["battery"])
    with robot._lock:
        robot.carried = "battery"
        robot.objects["battery"] = list(robot.true_tip)
        robot.q.update(robot.poses["tweezer_closed"])
    frame = v.capture_image()
    assert v.verify_grasp(frame, "battery", origin, robot.true_tip[2])["grasped"]
    with robot._lock:
        robot.carried = None
        x, y, _ = next(iter(c.config.require("robot.mock.containers").values()))
        robot.objects["battery"] = [x, y, robot.battery_height]
    placed = v.capture_image()
    box = "container_left" if y > 0 else "container_right"
    assert v.verify_placement(placed, "battery", box)["placed"]
    assert not v.verify_grasp(placed, "battery", origin, robot.true_tip[2])["grasped"]
