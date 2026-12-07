"""OpenCV perception tools. Every result is a dict with ok, target_id, frame, stamp, source,
confidence and reason. 3D positions exist only when intrinsics AND extrinsics are known."""
from __future__ import annotations

import math

import cv2
import numpy as np

from dexdemo.config import Config
from dexdemo.perception.battery import find_cells
from dexdemo.perception.camera import Frame


def result(image: Frame, ok: bool, target_id=None, reason=None, confidence=None, **data) -> dict:
    return {"ok": ok, "target_id": target_id, "frame": data.pop("frame", image.frame_id), "stamp": image.stamp,
            "source": image.source, "confidence": confidence, "reason": reason, **data}


class Vision:
    def __init__(self, camera, config: Config):
        self.camera, self.config = camera, config

    def capture_image(self) -> Frame:
        return self.camera.capture()

    # -- 2D ---------------------------------------------------------------
    @staticmethod
    def _contours(image, ranges, offset=(0, 0)):
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        mask = np.zeros(hsv.shape[:2], np.uint8)
        for lo, hi in ranges:
            mask |= cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))
        found = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE, offset=offset)[0]
        out = []
        for c in found:
            m = cv2.moments(c)
            if m["m00"] > 0:
                out.append({"contour": c, "area": m["m00"], "px": (m["m10"] / m["m00"], m["m01"] / m["m00"])})
        return sorted(out, key=lambda b: -b["area"])

    def segment_object(self, frame: Frame, label: str, roi=None, *, height=None) -> list[dict]:
        """Blobs of one label. roi=(x, y, w, h) restricts the search at full resolution."""
        spec = self.config.get("perception.battery" if label == "battery" else f"perception.objects.{label}")
        if not spec:
            return []
        image, offset = frame.image, (0, 0)
        if roi:
            x, y, w, h = (max(0, int(v)) for v in roi)
            image, offset = image[y:y + h, x:x + w], (x, y)
            if image.size == 0:
                return []
        if label == "battery":
            z = (self._cell_height() if height is None else height) + spec["thickness"] / 2
            return find_cells(image, offset, spec, lambda px: self.on_plane(frame, px, z))
        lo, hi = self.config.require("perception.object_area_px")
        blobs = [b for b in self._contours(image, spec["hsv"], offset) if lo <= b["area"] <= hi]
        for i, b in enumerate(blobs, 1):
            (_, radius) = cv2.minEnclosingCircle(b["contour"])
            b["id"], b["confidence"] = f"{label}_{i}", round(min(1.0, b["area"] / (math.pi * radius ** 2 + 1e-6)), 2)
        return blobs

    def _cell_height(self):
        spec = self.config.require("perception.battery")
        return spec["table_z"] + spec["thickness"] / 2

    def detect_object(self, frame: Frame, label: str, roi=None) -> dict:
        if label != "battery" and not self.config.get(f"perception.objects.{label}"):
            return result(frame, False, reason=f"unknown_label: {label}; known: {sorted(self.config.require('perception.objects'))}")
        blobs = self.segment_object(frame, label, roi)
        if not blobs:
            return result(frame, False, reason="target_not_found")
        return result(frame, True, blobs[0]["id"], confidence=blobs[0]["confidence"], px=blobs[0]["px"],
                      all=[{"id": b["id"], "px": b["px"], "confidence": b["confidence"]} for b in blobs])

    def detect_containers(self, frame: Frame) -> dict[str, dict]:
        """The leftmost container in the image is container_left, the rightmost container_right."""
        spec = self.config.require("perception.container")
        blobs = sorted((b for b in self._contours(frame.image, spec["hsv"])
                        if cv2.contourArea(cv2.convexHull(b["contour"])) >= spec["min_area_px"]), key=lambda b: b["px"][0])
        if len(blobs) == 1:
            return {"container": blobs[0]}
        names = ["container_left", *(f"container_middle_{i}" for i in range(1, len(blobs) - 1)), "container_right"]
        return dict(zip(names, blobs)) if blobs else {}

    def detect_tweezer_tips(self, frame: Frame) -> dict:
        spec = self.config.require("perception.tips")
        blobs = [b for b in self._contours(frame.image, spec["hsv"]) if b["area"] >= spec["min_area_px"]][:2]
        if not blobs:
            return result(frame, False, "tweezer_tips", "tips_not_visible")
        pts = [b["px"] for b in blobs]
        mid = tuple(sum(c) / len(pts) for c in zip(*pts))
        # One blob: the tips touch, or one is hidden. Lower confidence; alignment needs both.
        return result(frame, True, "tweezer_tips", confidence=0.95 if len(pts) == 2 else 0.5,
                      tips=pts, midpoint=mid, both_visible=len(pts) == 2)

    def _tool_markers(self, frame: Frame) -> dict:
        """Locate the cyan grip marker and both individually marked tips."""
        spec = self.config.require("perception.tweezer")
        grips = [b for b in self._contours(frame.image, spec["handle_hsv"])
                 if b["area"] >= spec["min_area_px"]]
        if len(grips) != 1:
            return result(frame, False, "tweezer", "ambiguous_handle" if grips else "handle_not_visible")
        tips = self.detect_tweezer_tips(frame)
        if not tips["ok"] or not tips["both_visible"]:
            return result(frame, False, "tweezer", tips["reason"] or "only_one_tip_visible")
        return result(frame, True, "tweezer", confidence=tips["confidence"],
                      px=grips[0]["px"], midpoint=tips["midpoint"], tips=tips["tips"])

    def detect_tweezer(self, frame: Frame) -> dict:
        """Stand pose in base coordinates, yaw in radians from grip towards tips."""
        detection = self._tool_markers(frame)
        base = self.config.require("robot.frames.base")
        def pose(ok, reason=None, position=None, yaw=None):
            return dict(detection, valid=ok, reason=reason, frame=base, frame_id=base,
                        position=position, yaw=yaw)
        if not detection["ok"]:
            return pose(False, detection["reason"])
        z = self.config.require("perception.tweezer.stand_z")
        grip, tips = (self.on_plane(frame, detection[k], z) for k in ("px", "midpoint"))
        if grip is None or tips is None:
            return pose(False, "camera_not_calibrated")
        if not np.isfinite([grip, tips]).all() or math.dist(grip, tips) < .01:
            return pose(False, "invalid_tool_geometry")
        return pose(True, position=grip, yaw=math.atan2(tips[1]-grip[1], tips[0]-grip[0]))

    def estimate_tweezer_pose(self, frame: Frame) -> dict:
        detection = self.detect_tweezer(frame)
        return dict(detection, ok=detection["valid"])

    # -- 3D ---------------------------------------------------------------
    @staticmethod
    def on_plane(frame: Frame, px, z: float):
        """Where the pixel's ray meets the base-frame plane at height z, or None if uncalibrated."""
        if frame.K is None or frame.T_base_cam is None:
            return None
        dist = frame.dist if frame.dist is not None else np.zeros(5)
        u, v = cv2.undistortPoints(np.array([[px]], np.float64), np.asarray(frame.K, np.float64),
                                   np.asarray(dist, np.float64)).reshape(2)
        ray, origin = frame.T_base_cam[:3, :3] @ np.array([u, v, 1.0]), frame.T_base_cam[:3, 3]
        if abs(ray[2]) < 1e-6 or (z - origin[2]) / ray[2] <= 0:
            return None
        p = origin + ray * (z - origin[2]) / ray[2]
        return tuple(float(c) for c in p)

    def get_object_pose(self, frame: Frame, label: str, near=None, blob_id=None) -> dict:
        found = self.detect_object(frame, label)
        if not found["ok"]:
            return found
        z = self._cell_height() if label == "battery" else self.config.get("perception.object_center_height")
        if z is None:
            return result(frame, False, found["target_id"], "object_center_height_not_configured", px=found["px"])
        cell = self.config.require("perception.battery") if label == "battery" else None
        surface_z = z + cell["thickness"] / 2 if cell else z
        options = [(b, self.on_plane(frame, b["px"], surface_z)) for b in found["all"]]
        if options[0][1] is None:
            return result(frame, False, found["target_id"], "camera_not_calibrated", px=found["px"])
        if blob_id:
            options = [o for o in options if o[0]["id"] == blob_id]
            if not options:
                return result(frame, False, blob_id, "target_not_found")
        if near:
            options.sort(key=lambda o: math.dist(o[1][:2], near[:2]))
        blob, p = options[0]
        geometry = {}
        if cell:
            # Gantry jaws close along base Y at the middle of the cylindrical edge.
            x, y, _ = p
            radius = cell["diameter"] / 2
            geometry = dict(surface_position=p, grasp_points=((x, y-radius, z), (x, y+radius, z)))
            p = (x, y, z)
        return result(frame, True, blob["id"], confidence=blob["confidence"], px=blob["px"], position=p, **geometry,
                      frame=self.config.require("robot.frames.base"), method="ray_plane")

    def get_alignment_error(self, frame: Frame, label: str, near, tip_z: float) -> dict:
        """Target minus tweezer midpoint on the table plane, metres. Each point uses its own height."""
        tips = self.detect_tweezer_tips(frame)
        if not tips["ok"] or not tips["both_visible"]:
            return result(frame, False, "tweezer_tips", tips["reason"] or "only_one_tip_visible")
        target = self.get_object_pose(frame, label, near=near)
        if not target["ok"]:
            return target
        mid = self.on_plane(frame, tips["midpoint"], tip_z)
        dx, dy = target["position"][0] - mid[0], target["position"][1] - mid[1]
        return result(frame, True, target["target_id"], confidence=min(target["confidence"], tips["confidence"]),
                      error=(dx, dy), distance=math.hypot(dx, dy), target=target["position"], tips=mid,
                      frame=target["frame"])

    def verify_grasp(self, frame: Frame, label: str, origin, tip_z: float) -> dict:
        """Held = the object appears at the tips AND no longer where it was picked up. A single camera
        cannot tell "held" from "still on the table below the tips", so lift_target shifts sideways first."""
        tips = self.detect_tweezer_tips(frame)
        if not tips["ok"]:
            return result(frame, False, label, "tips_not_visible", grasped=None)
        mid = self.on_plane(frame, tips["midpoint"], tip_z)
        if mid is None:
            return result(frame, False, label, "camera_not_calibrated", grasped=None)
        if math.dist(mid[:2], origin[:2]) < self.config.require("perception.moved_distance"):
            return result(frame, False, label, "tips_still_above_pickup_point", grasped=None)
        surface_z = tip_z + self.config.require("perception.battery.thickness") / 2 if label == "battery" else tip_z
        for b in self.segment_object(frame, label, height=tip_z):
            p = self.on_plane(frame, b["px"], surface_z)
            if math.dist(p[:2], mid[:2]) <= self.config.require("perception.grasp_distance"):
                return result(frame, True, b["id"], confidence=b["confidence"], grasped=True)
        return result(frame, True, label, "object_not_at_tips", 0.9, grasped=False)

    def verify_placement(self, frame: Frame, label: str, container: str) -> dict:
        box = self.detect_containers(frame).get(container)
        if box is None:
            return result(frame, False, container, "container_not_found", placed=None)
        tips = self.detect_tweezer_tips(frame)
        hull = cv2.convexHull(box["contour"])
        for b in self.segment_object(frame, label):
            if cv2.pointPolygonTest(hull, b["px"], False) > 0:
                if tips["ok"] and any(math.dist(b["px"], t) < 25 for t in [*tips["tips"], tips["midpoint"]]):
                    return result(frame, True, b["id"], "object_still_at_tips", placed=False)
                return result(frame, True, b["id"], confidence=b["confidence"], placed=True)
        return result(frame, True, label, "object_not_in_container", 0.9, placed=False)
