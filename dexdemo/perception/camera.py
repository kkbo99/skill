"""Camera sources. A frame without calibration can still be detected in, but never yields 3D."""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass
class Frame:
    image: np.ndarray                    # BGR
    stamp: float                         # unix time
    frame_id: str
    source: str                          # static | mock | ros2
    K: np.ndarray | None = None          # intrinsics, 3x3
    dist: np.ndarray | None = None
    T_base_cam: np.ndarray | None = None # 4x4, optical frame in the base frame


class CameraError(RuntimeError):
    pass


class StaticCamera:
    def __init__(self, path, K=None, dist=None, T_base_cam=None):
        self.path, self.cal = Path(path), (K, dist, T_base_cam)

    def capture(self) -> Frame:
        image = cv2.imread(str(self.path))
        if image is None:
            raise CameraError(f"cannot read {self.path}")
        return Frame(image, time.time(), "static_image", "static", *self.cal)


class MockCamera:
    """Renders the mock robot's current state through a pinhole camera looking straight down."""

    def __init__(self, robot, config):
        self.robot = robot
        c = config.require("perception.camera")
        self.size = (c["width"], c["height"])
        self.K = np.array([[c["focal_px"], 0, c["width"] / 2], [0, c["focal_px"], c["height"] / 2], [0, 0, 1.0]])
        self.T = np.eye(4)               # image right = -y, image down = -x (seen from behind the robot)
        self.T[:3, :3] = [[0, -1, 0], [-1, 0, 0], [0, 0, -1]]
        self.T[:3, 3] = c["position"]
        self.containers = config.require("robot.mock.containers")

    def _px(self, p):
        q = np.linalg.inv(self.T) @ np.array([*p, 1.0])
        uv = self.K @ (q[:3] / q[2])
        return (int(round(uv[0] * 16)), int(round(uv[1] * 16))), self.K[0, 0] / q[2]

    def capture(self) -> Frame:
        r = self.robot
        img = np.full((self.size[1], self.size[0], 3), (205, 215, 220), np.uint8)
        with r._lock:
            objects, tip, gap = {k: tuple(v) for k, v in r.objects.items()}, r.true_tip, r.gap
            if r.carried:
                gap = max(gap, 2 * r.object_radius(r.carried))
            held, on_stand = r.tool_in_hand, r.on_stand
        ip = lambda p: tuple(v // 16 for v in self._px(p)[0])
        for x, y, h in self.containers.values():
            cv2.rectangle(img, ip((x + h, y + h, 0)), ip((x - h, y - h, 0)), (190, 90, 20), -1)
            h -= 0.008
            cv2.rectangle(img, ip((x + h, y + h, 0)), ip((x - h, y - h, 0)), (235, 235, 235), -1)
        colors = {"red": (30, 30, 210), "green": (50, 170, 40), "yellow": (30, 200, 230)}

        def ball(p, radius, color):
            centre, s = self._px(p)
            cv2.circle(img, centre, int(radius * s * 16), color, -1, cv2.LINE_AA, 4)
        for name, p in objects.items():
            if name == "battery":
                p = (p[0], p[1], p[2] + r.battery_height)  # visible top face
                ball(p, r.battery_radius, (55, 55, 55))
                ball(p, r.battery_radius * 0.85, (170, 170, 170))
            else:
                ball(p, r.radius, colors[name])
        if on_stand:
            hx, hy, yaw = r.tool_pose
            c, s = math.cos(yaw), math.sin(yaw)

            def local(u, v):
                return hx + u*c - v*s, hy + u*s + v*c, r.tool_height

            for side in (-1, 1):
                end = local(0.09, side * (r.opening / 2 + 0.002))
                cv2.line(img, ip(local(-0.02, 0)), ip(end), (70, 70, 70), 5, cv2.LINE_AA)
                ball(end, 0.002, (200, 40, 200))
            cv2.circle(img, ip(local(0, 0)), 8, (255, 255, 0), -1, cv2.LINE_AA)
        if held:
            x, y, z = tip
            for side in (-1, 1):
                off = side * (gap / 2 + 0.002)
                cv2.line(img, ip((x - 0.004, y + off, z)), ip((x - 0.07, y + side * 0.006, z + 0.06)), (70, 70, 70), 5, cv2.LINE_AA)
                ball((x, y + off, z), 0.002, (200, 40, 200))
            cv2.circle(img, ip((x - 0.11, y, z + 0.09)), 70, (40, 40, 40), -1, cv2.LINE_AA)
        return Frame(img, time.time(), "mock_camera_optical", "mock", self.K, np.zeros(5), self.T)
