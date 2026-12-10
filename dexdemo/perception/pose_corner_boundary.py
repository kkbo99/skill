"""Two-view confirmation of a single visible planar silhouette corner."""

import cv2
import numpy as np
from scipy.spatial.distance import pdist

from .geometry import DEFAULT_DEPTH_RANGE


def _metric_arm(points, normals, tolerance, pixel_step):
    origin = points[0]
    relative = points - origin
    length = np.linalg.norm(relative[-1])
    if length < max(5 * tolerance, 5 * pixel_step):
        return None
    tangent = relative[-1] / length
    along = relative @ tangent
    transverse = np.linalg.norm(relative - along[:, None] * tangent, axis=1)
    if np.max(transverse) > min(tolerance, 1.5 * pixel_step):
        return None
    # Both halves must measure the same incident line, independently of its
    # endpoint-to-endpoint direction. This rejects smooth arcs and contour steps.
    middle = len(points) // 2
    halves = np.array([points[middle] - origin, points[-1] - points[middle]])
    if np.any(halves @ tangent < 0.95 * np.linalg.norm(halves, axis=1)):
        return None
    valid = normals[np.isfinite(normals).all(axis=1)]
    if len(valid) < max(4, len(normals) * 0.65):
        return None
    normal = valid.mean(axis=0)
    if np.linalg.norm(normal) < 0.98:
        return None
    normal /= np.linalg.norm(normal)
    if np.min(valid @ normal) < 0.966 or abs(tangent @ normal) > 0.2:
        return None
    return tangent, normal, transverse, length


def _view_vertex(view, surface, lower, upper, tolerance, depth_range):
    mask = view.instance_mask
    frame = view.frame
    contours, _ = cv2.findContours(
        mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
    )
    xyz = np.full((*mask.shape, 3), np.nan)
    normals = np.full_like(xyz, np.nan)
    x, y = surface.uv.T
    xyz[y, x], normals[y, x] = surface.xyz_m, surface.normals
    height, width = mask.shape
    measured = (
        frame.valid
        & (frame.depth_m >= depth_range.min_m)
        & (frame.depth_m <= depth_range.max_m)
    )
    neighbors = np.array([[-1, 0], [1, 0], [0, -1], [0, 1]])
    found = []
    for contour in contours:
        chain = contour[:, 0]
        vertices = cv2.approxPolyDP(contour, 1.25, True)[:, 0]
        if len(vertices) < 3:
            continue
        indices = {tuple(uv): i for i, uv in enumerate(chain)}
        for i, (u, v) in enumerate(vertices):
            origin = xyz[v, u]
            if not np.all((origin >= lower) & (origin < upper)):
                continue
            index = indices[(u, v)]
            pixel_step = frame.depth_m[v, u] / min(frame.K[0, 0], frame.K[1, 1])
            arms = []
            for sign in (-1, 1):
                end = indices[tuple(vertices[(i + sign) % len(vertices)])]
                steps = min(24, ((end - index) * sign) % len(chain))
                if steps < 7:
                    break
                uv = chain[(index + sign * np.arange(steps + 1)) % len(chain)]
                if np.any((uv < 1) | (uv >= [width - 1, height - 1])):
                    break
                x, y = uv.T
                points = xyz[y, x]
                if not np.isfinite(points).all():
                    break
                nx, ny = (uv[:, None, :] + neighbors).transpose(2, 0, 1)
                outside = ~mask[ny, nx]
                delta = frame.depth_m[ny, nx] - frame.depth_m[y, x, None]
                farther = measured[ny, nx] & (delta > tolerance)
                if not np.all(outside.any(axis=1)) or np.any(outside & ~farther):
                    break
                # Interior surface normals nearest each contour sample. Corner
                # tips commonly lack normals. Require coverage along both arms.
                adjacent = normals[ny, nx].copy()
                adjacent[~mask[ny, nx] | (abs(delta) > tolerance)] = np.nan
                counts = np.isfinite(adjacent).all(axis=-1).sum(axis=1)
                local_normals = np.nansum(adjacent, axis=1) / np.maximum(
                    1, counts[:, None]
                )
                local_normals[counts == 0] = np.nan
                arm = _metric_arm(points, local_normals, tolerance, pixel_step)
                if arm is None:
                    break
                arms.append(arm)
            if len(arms) != 2:
                continue
            first, second = arms
            if abs(first[0] @ second[0]) > 0.65 or first[1] @ second[1] < 0.966:
                continue
            normal = first[1] + second[1]
            normal /= np.linalg.norm(normal)
            found.append((origin, normal, arms))
    return found[0] if len(found) == 1 else None


def estimate_silhouette_corner(
    views, surfaces, lower_m, upper_m, tolerance_m, depth_ranges
):
    """Return a measured local vertex only if every view agrees on a unique candidate."""
    if len(views) < 2:
        return None
    candidates = []
    for view, surface in zip(views, surfaces, strict=True):
        result = _view_vertex(
            view,
            surface,
            lower_m,
            upper_m,
            tolerance_m,
            depth_ranges.get(view.frame.camera, DEFAULT_DEPTH_RANGE),
        )
        if result is None:
            return None
        candidates.append(result)
    origins = np.array([c[0] for c in candidates])
    origin = origins.mean(axis=0)
    spread = float(np.max(pdist(origins)))
    if spread > tolerance_m:
        return None
    rays = origin - np.array([v.frame.T_base_optical[:3, 3] for v in views])
    rays /= np.linalg.norm(rays, axis=1)[:, None]
    parallax = float(np.rad2deg(np.arccos(np.clip(np.min(rays @ rays.T), -1, 1))))
    if parallax < 3:
        return None
    face_normals = np.array([c[1] for c in candidates])
    cos_angle = np.clip(np.min(face_normals @ face_normals.T), 0, 1)
    if cos_angle < 0.966:
        return None
    directions = np.array([[a[0] for a in c[2]] for c in candidates])
    for i, first in enumerate(directions):
        for second in directions[i + 1 :]:
            match = first @ second.T
            if max(match.diagonal().min(), np.fliplr(match).diagonal().min()) < 0.966:
                return None
    normal = face_normals.mean(axis=0)
    normal /= np.linalg.norm(normal)
    residuals = np.concatenate([a[2] for c in candidates for a in c[2]])
    metrics = [
        {
            "camera_id": v.frame.camera,
            "origin_m": c[0].tolist(),
            "normal": c[1].tolist(),
            "arm_tangents": [a[0].tolist() for a in c[2]],
            "arm_samples": [len(a[2]) for a in c[2]],
            "arm_lengths_m": [float(a[3]) for a in c[2]],
        }
        for v, c in zip(views, candidates)
    ]
    return {
        "status": "partial",
        "reason": None,
        "model_scope": "visible_surface",
        "origin_m": origin.tolist(),
        "direction": normal.tolist(),
        "normal": normal.tolist(),
        "radius_m": None,
        "observable": ["corner_origin", "unoriented_normal"],
        "method": "multiview_measured_silhouette",
        "inliers": sum(sum(m["arm_samples"]) - 1 for m in metrics),
        "residual_m": float(np.sqrt(np.mean(residuals**2))),
        "silhouette_views": metrics,
        "stability": {
            "origin_m": spread,
            "direction_deg": float(np.rad2deg(np.arccos(cos_angle))),
            "max_view_angle_deg": parallax,
        },
    }
