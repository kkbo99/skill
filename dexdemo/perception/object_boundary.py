"""Instance-contour diagnostics. Observations never authorize contact or a rigid pose."""
import numpy as np
from scipy.ndimage import binary_erosion

from .geometry import DEFAULT_DEPTH_RANGE, metric_support, reconstruct
from .pose_boundary import summarize_boundary
from .rgbd import array_digest, observation_digest


def _curvature_samples(surface, shape, selected, tolerance_m):
    """Adjacent supported normals that turn sharply across a depth-continuous patch."""
    normals = np.full((*shape, 3), np.nan)
    points = np.full_like(normals, np.nan)
    u, v = surface.uv.T
    normals[v, u] = surface.normals
    points[v, u] = surface.xyz_m
    cosine = np.ones(shape)
    # The original D0 tangent criterion uses a 15 degree normal cone.
    for a, b in [(np.s_[:-1, :], np.s_[1:, :]), (np.s_[:, :-1], np.s_[:, 1:])]:
        dot = np.sum(normals[a] * normals[b], axis=-1)
        close = np.linalg.norm(points[a] - points[b], axis=-1) <= tolerance_m
        turns = np.where(close & np.isfinite(dot), np.clip(dot, -1., 1.), 1.)
        cosine[a] = np.minimum(cosine[a], turns)
        cosine[b] = np.minimum(cosine[b], turns)
    high = selected & (cosine[v, u] < np.cos(np.deg2rad(15.)))
    return [dict(uv=[int(x), int(y)], xyz_m=points[y, x].tolist(),
                 normal_change_deg=float(np.rad2deg(np.arccos(cosine[y, x]))),
                 boundary_type="curvature_candidate") for x, y in surface.uv[high]]


def _tangent_segment(key, rows, tolerance_m, optical_axis):
    """Metric line support from a connected two-pixel neighbourhood of the same contour."""
    row = rows[key]
    if row["local_normal"] is None or row["boundary_type"] not in ("unknown_contour", "foreground_occlusion"):
        return None
    reached = {key}
    frontier = {key}
    for _ in range(2):
        neighbors = {(x+dx, y+dy) for x, y in frontier for dx in (-1, 0, 1) for dy in (-1, 0, 1)}
        frontier = {uv for uv in neighbors - reached if uv in rows
                    and rows[uv]["exterior_depth"] == row["exterior_depth"]
                    and rows[uv]["boundary_type"] == row["boundary_type"]}
        reached.update(frontier)
    if len(reached) < 5:
        return None
    pixels = sorted(reached)
    points = np.array([rows[k]["xyz_m"] for k in pixels])
    if np.ptp(points @ optical_axis) > tolerance_m:
        return None
    centered = points - points.mean(axis=0)
    _, singular, axes = np.linalg.svd(centered, full_matrices=False)
    if singular[0] == 0 or singular[1] > np.tan(np.deg2rad(15.)) * singular[0]:
        return None
    along = centered @ axes[0]
    span = float(np.ptp(along))
    origin = along[pixels.index(key)]
    residual = float(np.linalg.norm(centered - along[:, None] * axes[0], axis=1).max())
    if span <= tolerance_m or not along.min() < origin < along.max() or residual > tolerance_m:
        return None
    return dict(uv=[list(k) for k in pixels], axis_unsigned=axes[0].tolist(),
                span_m=span, max_residual_m=residual)


def observe_boundary(frame, mask, lower_m, upper_m, *, tolerance_m, relative_step=None,
                     depth_range=DEFAULT_DEPTH_RANGE):
    """D0 (or optional D1) on the original full instance mask; ROI is in base metres."""
    lower, upper = np.asarray(lower_m), np.asarray(upper_m)
    if (lower.shape != (3,) or upper.shape != (3,) or not np.isfinite([lower, upper]).all()
            or not np.all(lower < upper) or not np.isfinite(tolerance_m) or tolerance_m <= 0):
        raise ValueError("expected finite ordered ROI and positive metric tolerance")
    surface = reconstruct(frame, mask, depth_range=depth_range)
    measured, _ = metric_support(frame, None, depth_range)
    labels = None
    if relative_step is not None:
        from .pose_pcl import organized_edges
        labels = organized_edges(frame, measured, relative_step)
    # D0 excludes the outside of the sensor. Record those truncations separately.
    baseline = summarize_boundary(frame, mask, surface, lower, upper, tolerance_m, depth_range)
    rows = {tuple(row["uv"]): row for row in baseline["samples"]}
    u, v = surface.uv.T
    selected = np.all((surface.xyz_m >= lower) & (surface.xyz_m < upper), axis=1)
    h, w = mask.shape
    rim = (u == 0) | (v == 0) | (u == w-1) | (v == h-1)
    contour = mask & ~binary_erosion(mask, border_value=0)
    for (x, y), xyz in zip(surface.uv[selected & rim], surface.xyz_m[selected & rim]):
        key = int(x), int(y)
        if key not in rows:
            rows[key] = dict(uv=list(key), xyz_m=xyz.tolist(), exterior_depth="unmeasured",
                             local_normal=None, unmeasured_exterior_neighbors=int(x in (0, w-1)) +
                             int(y in (0, h-1)))
    for (x, y), row in rows.items():
        if x in (0, w-1) or y in (0, h-1):
            kind = "fov_truncation"
        else:
            kind = {"nearer": "foreground_occlusion", "unmeasured": "missing_depth"}.get(
                row["exterior_depth"], "unknown_contour")
        row["boundary_type"] = kind
        if labels is not None:
            row["pcl_label_bits"] = int(labels[y, x])
    for key, row in rows.items():
        row["tangent_segment"] = _tangent_segment(key, rows, tolerance_m, frame.T_base_optical[:3, 2])
    return dict(schema="instance-boundary-diagnostics-v1", frame_digest=observation_digest(frame),
                normal_convention="camera_facing", physical_free_edge_status="unverified",
                missing_observable="material_termination_across_visible_layers",
                requested_observation="oblique_view_resolving_material_layers",
                mask_digest=array_digest(mask), camera=frame.camera, base=frame.base,
                samples=list(rows.values()), curvature_samples=_curvature_samples(
                    surface, mask.shape, selected, tolerance_m),
                unmeasured_mask_pixels=int((mask & ~measured).sum()),
                unmeasured_contour_pixels=int((contour & ~measured).sum()),
                roi_excluded_contour_pixels=int((contour[v, u] & ~selected).sum()))


def compare_boundary_views(pair, fixed_mask, wrist_mask, lower_m, upper_m, *, tolerance_m,
                           fixed_range=DEFAULT_DEPTH_RANGE, wrist_range=DEFAULT_DEPTH_RANGE):
    """D2 diagnostic on an already associated pair. Reproject in the sampled optical frame."""
    fixed, wrist = pair.fixed, pair.wrist
    first = observe_boundary(fixed, fixed_mask, lower_m, upper_m, tolerance_m=tolerance_m,
                             depth_range=fixed_range)
    second = observe_boundary(wrist, wrist_mask, lower_m, upper_m, tolerance_m=tolerance_m,
                              depth_range=wrist_range)
    by_uv = {tuple(row["uv"]): row for row in second["samples"]}
    measured, _ = metric_support(wrist, None, wrist_range)
    origin = wrist.T_base_optical[:3, 3]
    baseline = np.linalg.norm(origin - fixed.T_base_optical[:3, 3])
    h, w = wrist.depth_m.shape
    for row in first["samples"]:
        point = np.array(row["xyz_m"])
        optical = (point - origin) @ wrist.T_base_optical[:3, :3]
        row["cross_view"] = "outside_view"
        if baseline <= tolerance_m:
            row["cross_view"] = "same_viewpoint"
            continue
        if optical[2] <= 0:
            continue
        pixel = wrist.K @ optical
        x, y = np.floor(pixel[:2] / pixel[2] + .5).astype(int)
        if not (0 <= x < w and 0 <= y < h):
            continue
        row["wrist_uv"] = [int(x), int(y)]
        if not measured[y, x]:
            row["cross_view"] = "missing_depth"
            continue
        dz = float(wrist.depth_m[y, x] - optical[2])
        row["depth_difference_m"] = dz
        if abs(dz) > tolerance_m:
            row["cross_view"] = "foreground_depth" if dz < 0 else "background_depth"
            continue
        if not wrist_mask[y, x]:
            row["cross_view"] = "outside_instance_mask"
            continue
        other = by_uv.get((x, y))
        if other is None:
            row["cross_view"] = "inside_instance"
            continue
        distance = float(np.linalg.norm(point - other["xyz_m"]))
        row["correspondence_distance_m"] = distance
        a, b = row["local_normal"], other["local_normal"]
        if distance > tolerance_m:
            row["cross_view"] = "metric_mismatch"
        elif a is None or b is None:
            row["cross_view"] = "normal_unmeasured"
        elif abs(np.dot(a, b)) < np.cos(np.deg2rad(15.)):
            row["cross_view"] = "normal_mismatch"
        elif row["exterior_depth"] != other["exterior_depth"]:
            row["cross_view"] = "exterior_conflict"
        else:
            row["cross_view"] = "corresponding_contour"
    first["other_frame_digest"] = second["frame_digest"]
    first["other_mask_digest"] = second["mask_digest"]
    first["camera_separation_m"] = float(baseline)
    return first
