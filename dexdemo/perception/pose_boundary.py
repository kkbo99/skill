"""Measured full-instance mask boundary around a task region, for Object Modeling."""
import numpy as np
from scipy.ndimage import binary_erosion

from .geometry import DEFAULT_DEPTH_RANGE


def summarize_boundary(frame, mask, surface, lower_m, upper_m, tolerance_m, depth_range=DEFAULT_DEPTH_RANGE):
    """Keep the instance contour in image coordinates before cropping it in metric space.

    Each measured pixel gets one exterior depth ordering. Nearest valid exterior
    samples can expose foreground occluders. Missing exterior support stays unknown.
    Neighbouring interior normals are taken from the admitted object surface.
    """
    cross = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)
    contour = mask & ~binary_erosion(mask, structure=cross, border_value=1)
    x, y = surface.uv.T
    selected = contour[y, x] & np.all((surface.xyz_m >= lower_m) & (surface.xyz_m < upper_m), axis=1)
    normals = np.full((*mask.shape, 3), np.nan)
    normals[y, x] = surface.normals
    measured = (frame.valid & (frame.depth_m >= depth_range.min_m) & (frame.depth_m <= depth_range.max_m))
    height, width = mask.shape
    counts = dict(farther=0, nearer=0, continuous=0, unmeasured=0, mixed=0, tangent_pixels=0)
    samples = []
    for (u, v), xyz in zip(surface.uv[selected], surface.xyz_m[selected]):
        neighbors = [(a, b) for a, b in ((u-1, v), (u+1, v), (u, v-1), (u, v+1))
                     if 0 <= a < width and 0 <= b < height]
        exterior = [(a, b) for a, b in neighbors if not mask[b, a]]
        outside = [frame.depth_m[b, a] - frame.depth_m[v, u] for a, b in exterior if measured[b, a]]
        missing = len(exterior) - len(outside) + 4 - len(neighbors)
        signs = {1 if d > tolerance_m else -1 if d < -tolerance_m else 0 for d in outside}
        relation = {frozenset(): "unmeasured", frozenset({1}): "farther",
                    frozenset({-1}): "nearer", frozenset({0}): "continuous"}.get(frozenset(signs), "mixed")
        if missing and outside:
            relation = "mixed"
        counts[relation] += 1
        interior = [normals[b, a] for a, b in neighbors
                    if mask[b, a] and np.isfinite(normals[b, a]).all()
                    and abs(frame.depth_m[b, a] - frame.depth_m[v, u]) <= tolerance_m]
        normal = None
        if interior:
            mean = np.mean(interior, axis=0)
            length = np.linalg.norm(mean)
            if length > 0 and np.all(np.asarray(interior) @ (mean / length) >= np.cos(np.deg2rad(15))):
                normal = (mean / length).tolist()
                counts["tangent_pixels"] += 1
        samples.append(dict(uv=[int(u), int(v)], xyz_m=xyz.tolist(), exterior_depth=relation,
                            local_normal=normal, unmeasured_exterior_neighbors=missing))
    return dict(contour_pixels=len(samples), samples=samples, **counts)
