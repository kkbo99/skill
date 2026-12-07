"""Detect a neutral, circular cell by edge geometry, including broken rims."""
import math

import cv2
import numpy as np


def find_cells(image, offset, spec, project):
    gray = cv2.GaussianBlur(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (5, 5), 1)
    saturation = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)[:, :, 1]
    edges = cv2.Canny(gray, 35, 90)
    lo, hi = spec["radius_px"]
    candidates = []

    def accept(center, axes, angle, method):
        x, y = center
        radius = max(axes) / 2
        ratio = min(axes) / max(axes) if radius else 0
        if not lo <= radius <= hi or ratio < spec["min_axis_ratio"]:
            return
        r = int(min(axes) / 4)
        u, v = round(x), round(y)
        if not (r <= u < gray.shape[1] - r and r <= v < gray.shape[0] - r):
            return
        if np.median(saturation[v-r:v+r+1, u-r:u+r+1]) > spec["max_saturation"]:
            return
        px = (x + offset[0], y + offset[1])
        theta = math.radians(angle)
        ring = cv2.ellipse2Poly(tuple(map(round, px)), tuple(round(a / 2) for a in axes),
                                round(angle), 0, 360, 5).reshape(-1, 1, 2)
        for axis in axes:
            dx, dy = axis / 2 * math.cos(theta), axis / 2 * math.sin(theta)
            a, b = project((px[0]-dx, px[1]-dy)), project((px[0]+dx, px[1]+dy))
            if a is not None and b is not None:
                if abs(math.dist(a, b) / spec["diameter"] - 1) > spec["diameter_tolerance"]:
                    return
            theta += math.pi / 2
        candidates.append(dict(px=px, contour=ring, area=cv2.contourArea(ring), radius_px=radius,
                               confidence=round(ratio * (.95 if method == "ellipse" else .85), 3),
                               method=method))

    for c in cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)[0]:
        if len(c) < 5 or cv2.contourArea(c) < .5 * math.pi * lo**2:
            continue
        center, axes, angle = cv2.fitEllipse(c)
        if .85 <= cv2.contourArea(c) / max(1, math.pi * axes[0] * axes[1] / 4) <= 1.1:
            accept(center, axes, angle, "ellipse")
    if not candidates:
        circles = cv2.HoughCircles(gray, cv2.HOUGH_GRADIENT, 1, 2 * lo, param1=90,
                                   param2=23, minRadius=lo, maxRadius=hi)
        if circles is not None:
            for x, y, radius in circles[0].tolist():
                accept((x, y), (2 * radius, 2 * radius), 0, "hough")
    out = []
    for b in sorted(candidates, key=lambda b: (-b["confidence"], -b["area"])):
        if all(math.dist(b["px"], prev["px"]) > prev["radius_px"] for prev in out):
            b["id"] = f"battery_{len(out)+1}"
            out.append(b)
    return out
