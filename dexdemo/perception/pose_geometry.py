"""Metric geometric candidates for visible metric point sets in a common frame.

Directions are unoriented. Lengths and the independent distance check use metres.
The caller owns segmentation, observation provenance and task selection.
"""

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.sparse.csgraph import connected_components


@dataclass
class Candidate:
    origin: np.ndarray
    direction: np.ndarray
    distance: np.ndarray
    method: str
    radius: float | None = None
    parameters: dict = field(default_factory=dict)


class Unobservable(ValueError):
    pass


def _unit(v):
    norm = np.linalg.norm(v)
    if norm < 1e-12:
        raise Unobservable("degenerate_direction")
    v = v / norm
    return v if v[np.argmax(np.abs(v))] >= 0 else -v


def _pca(p):
    c = p.mean(axis=0)
    _, s, axes = np.linalg.svd(p - c, full_matrices=False)
    return c, s / np.sqrt(len(p)), axes


def _basis(n):
    u = _unit(np.cross(n, np.eye(3)[np.argmin(np.abs(n))]))
    return np.array([u, np.cross(n, u)])


def _radial(p, c, n):
    q = p - c
    axial = q @ n
    return np.linalg.norm(q - axial[:, None] * n, axis=1), axial


def _circle_seed(p, n):
    center = p.mean(axis=0)
    basis = _basis(n)
    uv = (p - center) @ basis.T
    fit, _, rank, _ = np.linalg.lstsq(
        np.c_[2 * uv, np.ones(len(p))], (uv * uv).sum(axis=1), rcond=None
    )
    if rank < 3:
        raise Unobservable("degenerate_radial_samples")
    origin = center + fit[:2] @ basis
    return origin, n, np.median(_radial(p, origin, n)[0])


def _distances(p, c, n, radius, task):
    rho, axial = _radial(p, c, n)
    if task == "circle":
        return np.hypot(rho - radius, axial)
    if task == "cylinder":
        return np.abs(rho - radius)
    if task == "line":
        return rho
    return np.abs(axial)


def _cloud(p):
    import open3d as o3d

    return o3d.geometry.PointCloud(o3d.utility.Vector3dVector(p))


def _o3d_plane(p, tol):
    import open3d as o3d

    o3d.utility.random.seed(46)
    model, ids = _cloud(p).segment_plane(tol, 3, 150)
    if len(ids) < 3:
        raise Unobservable("insufficient_plane_support")
    c = p[ids].mean(axis=0)
    n = _unit(np.asarray(model[:3]))
    return c, n


def _seed(p, task, baseline, tol):
    c, _, axes = _pca(p)
    n = _unit(axes[0] if task in ("line", "cylinder") else axes[-1])
    radius = None
    method = "numpy.centroid_pca"
    native_tasks = {"circle", "cylinder", "line"}
    if baseline in ("B2", "B3", "B4") and task in native_tasks:
        from . import pose_pcl

        try:
            fit = pose_pcl.fit(p, task, tol)
        except pose_pcl.PCLUnavailable:
            if baseline == "B2":
                raise Unobservable("pcl_unavailable")
            method = "numpy.pca_pcl_unavailable"
        else:
            v = np.asarray(fit["coefficients"])
            if len(v) >= (6 if task == "line" else 7):
                c = v[:3]
                if task == "circle":
                    n, radius = _unit(v[4:7]), float(v[3])
                else:
                    n = _unit(v[3:6])
                    radius = float(v[6]) if task == "cylinder" else None
                    c = c + np.median((p - c) @ n) * n
                return c, n, radius, "pcl." + task
            if baseline == "B2":
                raise Unobservable("pcl_no_consensus")
            method = "numpy.pca_pcl_no_consensus"
    if baseline == "B2":
        raise Unobservable("unsupported_pcl_model")
    if baseline != "B0" and task == "plane":
        c, n = _o3d_plane(p, tol)
        method = "open3d.segment_plane"
    if baseline == "B1" and task == "circle":
        c, n = _o3d_plane(p, tol)
        method = "open3d.segment_plane+numpy.circle"
    if baseline == "B1" and task in ("line", "cylinder"):
        c, covariance = _cloud(p).compute_mean_and_covariance()
        _, columns = np.linalg.eigh(covariance)
        axes = columns[:, ::-1].T
        n = _unit(axes[0])
        method = "open3d.covariance"
    if task in ("circle", "cylinder"):
        if baseline == "B0":
            radius = np.median(_radial(p, c, n)[0])
        else:
            directions = [n] if task == "circle" else axes
            seeds = [_circle_seed(p, _unit(a)) for a in directions]
            c, n, radius = min(seeds, key=lambda s: np.median(_distances(p, *s, task)))
    return c, n, radius, method


def _primitive(p, task, baseline, tol):
    c, n, r, method = _seed(p, task, baseline, tol)
    if baseline in ("B3", "B4"):
        basis = _basis(n)
        # Centre the axial gauge for lines and cylinders. A translation along
        # their axis does not change the likelihood.
        offsets = (
            basis
            if task in ("line", "cylinder")
            else (n[None] if task == "plane" else np.eye(3))
        )
        count = len(offsets)

        def parameters(x):
            d = n + x[count : count + 2] @ basis
            return (
                c + x[:count] @ offsets,
                d / np.linalg.norm(d),
                None if r is None else r + x[-1],
            )

        # Refine the consensus identified by the seed, then score against all raw points.
        initial_distances = _distances(p, c, n, r, task)
        near = initial_distances <= 2 * tol
        samples = p[near] if near.sum() >= max(9, 0.2 * len(p)) else p

        def objective(x):
            center, axis, radius = parameters(x)
            rho, height = _radial(samples, center, axis)
            if task == "plane":
                return height
            if task == "line":
                return ((samples - center) - height[:, None] * axis).ravel()
            if task == "circle":
                return np.r_[rho - radius, height]
            return rho - radius

        fit = least_squares(
            objective,
            np.zeros(count + 2 + int(r is not None)),
            loss="soft_l1",
            f_scale=tol,
            max_nfev=60,
        )
        if not fit.success:
            raise Unobservable("refinement_did_not_converge")
        c, n, r = parameters(fit.x)
        method += "+scipy.soft_l1"
    return Candidate(c, _unit(n), _distances(p, c, n, r, task), method, r)


def _mixed_layers(p, n, tol):
    heights = np.sort(p @ n)
    gaps = np.diff(heights)
    for i in np.flatnonzero(gaps > tol):
        if min(i + 1, len(p) - i - 1) < 0.23 * len(p):
            continue
        left, right = heights[: i + 1], heights[i + 1 :]
        spread = max(np.quantile(v, 0.9) - np.quantile(v, 0.1) for v in (left, right))
        if spread < 2 * tol and np.median(right) - np.median(left) < 12 * tol:
            return True
    return False


def _parallel_patches(p, tol):
    # A narrow seam can connect two planar layers and erase the gap in a
    # histogram. Fit both patches independently at higher spatial precision.
    c, first = _o3d_plane(p, tol / 4)
    near = np.abs((p - c) @ first) <= tol / 4
    if min(near.sum(), (~near).sum()) < max(8, 0.22 * len(p)):
        return False
    other, second = _o3d_plane(p[~near], tol / 4)
    support = np.abs((p[~near] - other) @ second) <= tol / 4
    separation = abs((other - c) @ first)
    return (
        support.sum() >= 0.22 * len(p)
        and abs(first @ second) > 0.997
        and 1.25 * tol < separation < 12 * tol
    )


def _finite_corner_support(points, vertex, normals, planes, tol):
    # An observation near a shared edge cannot independently support both faces.
    signed = (points - vertex) @ normals.T
    near = np.abs(signed) <= tol
    exclusive = near.sum(axis=1) == 1
    radius = np.linalg.norm(points - vertex, axis=1)
    for i, plane in enumerate(planes):
        support = near[:, i] & exclusive
        face = np.unique(points[support], axis=0)
        if len(face) < 3:
            raise Unobservable("unsupported_plane_intersection")
        spacing = np.median(cKDTree(face).query(face, k=2)[0][:, 1])
        # Allow for finite pixel spacing, including in the independent
        # subsample, but never bridge a gap larger than seven tolerances.
        spacing = min(spacing, 3 * tol)
        local_radius = 8 * tol + 2 * spacing
        local = np.unique(points[support & (radius <= local_radius)], axis=0)
        if len(local) < 3 or _pca(local)[1][1] < 0.35 * tol:
            raise Unobservable("unsupported_plane_intersection")
        nearest = float(radius[support].min())
        if nearest > 4 * tol + spacing:
            raise Unobservable("unsupported_plane_intersection")
        # Two intersecting sheets can continue on both sides of a candidate
        # vertex. A finite face of this convex corner must end at each fold.
        other = signed[support][:, np.arange(3) != i]
        low, high = np.quantile(other, [0.05, 0.95], axis=0)
        if np.any((low < -2 * tol) & (high > 2 * tol)):
            raise Unobservable("unsupported_plane_intersection")
        plane.update(
            local_inliers=len(local),
            local_radius_m=float(local_radius),
            nearest_face_sample_m=nearest,
        )


def _surface(p, task, baseline, tol):
    c, scale, axes = _pca(p)
    if task == "edge" and (scale[1] < tol or baseline == "B0"):
        return _primitive(p, "line", baseline, tol)
    if task == "corner" and baseline == "B0":
        return _primitive(p, "plane", baseline, tol)
    if task == "box" and baseline == "B2":
        raise Unobservable("unsupported_pcl_model")
    base = _primitive(p, "plane", "B0" if baseline == "B2" else baseline, tol)
    mask = base.distance <= tol
    if mask.sum() < 8:
        raise Unobservable("insufficient_plane_support")
    patch = p[mask]
    c, scale, axes = _pca(patch)
    if scale[1] < tol:
        raise Unobservable("degenerate_plane_support")
    base.origin = c
    base.direction = _unit(axes[-1])
    uv = (patch - c) @ axes[:2].T
    base.parameters.update(
        normal=base.direction.tolist(), visible_extents_m=np.ptp(uv, axis=0).tolist()
    )
    if task in ("box", "corner") and baseline != "B2":
        remaining = p[~mask]
        planes = [
            dict(
                origin_m=c.tolist(), normal=base.direction.tolist(), inliers=len(patch)
            )
        ]
        distances = base.distance
        for _ in range(2):
            if baseline == "B0" or len(remaining) < max(12, 0.12 * len(p)):
                break
            other, normal = _o3d_plane(remaining, tol)
            d = np.abs((remaining - other) @ normal)
            if (d <= tol).sum() < 0.12 * len(p) or any(
                abs(normal @ f["normal"]) > 0.3 for f in planes
            ):
                break
            planes.append(
                dict(
                    origin_m=other.tolist(),
                    normal=normal.tolist(),
                    inliers=int((d <= tol).sum()),
                )
            )
            distances = np.minimum(distances, np.abs((p - other) @ normal))
            remaining = remaining[d > tol]
        if task == "corner" and baseline == "B4" and len(planes) < 3:
            # An ROI/mask cut and a physical silhouette can have identical
            # measured points. This interface receives no silhouette provenance.
            raise Unobservable("insufficient_physical_corner_evidence")
        if task == "corner" and len(planes) == 3:
            normals = np.array([f["normal"] for f in planes])
            origins = np.array([f["origin_m"] for f in planes])
            if baseline == "B4":
                condition = float(np.linalg.cond(normals))
                if condition > 2:
                    raise Unobservable("ill_conditioned_plane_intersection")
                base.parameters["intersection_condition"] = condition
            vertex = np.linalg.solve(normals, np.sum(origins * normals, axis=1))
            if baseline == "B4":
                _finite_corner_support(p, vertex, normals, planes, tol)
            elif np.linalg.norm(p - vertex, axis=1).min() > 4 * tol:
                raise Unobservable("unsupported_plane_intersection")
            base.origin = vertex
            # Consistent presentation of one member of the unordered normal set.
            base.direction = max(normals, key=lambda v: tuple(np.round(abs(v), 2)))
            base.parameters["normal"] = base.direction.tolist()
            base.parameters["visible_planes"] = planes
            base.distance = distances
            base.method += "+three_plane_intersection"
            return base
        if task == "box":
            base.distance = distances
            base.parameters["visible_planes"] = planes
        if task == "box" and len(planes) > 1:
            supported = p[distances <= tol]
            obb = _cloud(supported).get_oriented_bounding_box()
            base.parameters.update(
                visible_obb_origin_m=np.asarray(obb.center).tolist(),
                visible_obb_axes=np.asarray(obb.R).tolist(),
                visible_extents_m=np.asarray(obb.extent).tolist(),
            )
            base.method += "+open3d.obb"
        if task == "box":
            return base
    import cv2

    if baseline in ("B2", "B3", "B4"):
        from . import pose_pcl

        spacing = np.median(cKDTree(patch).query(patch, k=2)[0][:, 1])
        try:
            boundary = pose_pcl.fit(patch, "boundary", max(3 * tol, 3 * spacing))
        except pose_pcl.PCLUnavailable:
            if baseline == "B2":
                raise Unobservable("pcl_unavailable")
        else:
            ids = boundary["indices"]
            if len(ids) >= 6:
                uv = uv[ids]
                base.method += "+pcl.boundary"
            elif baseline == "B2":
                raise Unobservable("insufficient_boundary_support")
    hull = cv2.convexHull(uv.astype(np.float32))
    vertices = cv2.approxPolyDP(
        hull, max(tol, 0.012 * cv2.arcLength(hull, True)), True
    ).reshape(-1, 2)
    if len(vertices) < 3:
        raise Unobservable("insufficient_contour")
    vertices = c + vertices @ axes[:2]
    ends = np.roll(vertices, -1, axis=0)
    lengths = np.linalg.norm(ends - vertices, axis=1)
    if task == "edge":
        scores = lengths
        centers = (vertices + ends) / 2
    else:
        incoming = (np.roll(vertices, 1, axis=0) - vertices) / np.roll(lengths, 1)[
            :, None
        ]
        outgoing = (ends - vertices) / lengths[:, None]
        scores = np.minimum(lengths, np.roll(lengths, 1))
        scores[np.abs(np.sum(incoming * outgoing, axis=1)) > 0.75] = 0.0
        centers = vertices
    if scores.max() < 4 * tol:
        raise Unobservable("insufficient_boundary_extent")
    ties = np.flatnonzero(scores >= scores.max() - tol)
    i = min(ties, key=lambda j: tuple(np.round(centers[j] / tol)))
    if task == "edge" and baseline == "B4":
        directions = (ends - vertices) / lengths[:, None]
        rivals = np.flatnonzero(
            (lengths >= 0.75 * lengths[i]) & (abs(directions @ directions[i]) > 0.97)
        )
        if len(rivals) > 1:
            # Cropping a planar strip creates a second apparent contour. A
            # resolved cross-edge depth change distinguishes a physical fold.
            relief = []
            for j in rivals:
                relative = p - centers[j]
                along = relative @ directions[j]
                across = relative @ np.cross(base.direction, directions[j])
                strip = (abs(along) < 0.4 * lengths[j]) & (abs(across) <= 1.5 * tol)
                heights = relative[strip] @ base.direction
                relief.append(
                    np.ptp(np.quantile(heights, [0.1, 0.9]))
                    if len(heights) >= 6
                    else 0.0
                )
            order = np.argsort(relief)
            if relief[order[-1]] - relief[order[-2]] < tol:
                raise Unobservable("ambiguous_parallel_edges")
            i = rivals[order[-1]]
    base.origin = centers[i]
    base.direction = _unit(ends[i] - vertices[i]) if task == "edge" else base.direction
    base.method += "+opencv.approxPolyDP"
    base.parameters["boundary_points_m"] = [vertices[i].tolist(), ends[i].tolist()]
    if task == "edge":
        along = (p - base.origin) @ base.direction
        d = _radial(p, base.origin, base.direction)[0]
        base.distance = np.hypot(d, np.maximum(0, np.abs(along) - lengths[i] / 2))
    else:
        # Support is on the two adjoining contour segments.
        ds = []
        for endpoint in (ends[i], vertices[i - 1]):
            delta = endpoint - base.origin
            frac = np.clip((p - base.origin) @ delta / (delta @ delta), 0, 1)
            ds.append(np.linalg.norm(p - base.origin - frac[:, None] * delta, axis=1))
        base.distance = np.minimum(*ds)
    return base


def _candidate(p, task, baseline, tol):
    if task in ("box", "edge", "corner"):
        return _surface(p, task, baseline, tol)
    return _primitive(p, task, baseline, tol)


def _disconnected(p, tol):
    # Bound neighbour graph size with occupied tolerance-sized cells. Weight
    # components by original samples so isolated outliers cannot veto a fit.
    bins, counts = np.unique(
        np.floor((p - p.min(axis=0)) / tol).astype(np.int64), axis=0, return_counts=True
    )
    if len(bins) < 2:
        return False
    tree = cKDTree(bins)
    spacing = np.median(tree.query(bins, k=2)[0][:, 1])
    graph = tree.sparse_distance_matrix(
        tree, max(4.0, 3 * spacing), output_type="coo_matrix"
    )
    _, labels = connected_components(graph, directed=False)
    return np.count_nonzero(np.bincount(labels, weights=counts) >= 0.18 * len(p)) >= 2


def _quality(p, task, fit, tol):
    support = p[fit.distance <= tol]
    _, scale, _ = _pca(p)
    if task in ("plane", "box", "edge", "corner") and _mixed_layers(
        p, np.asarray(fit.parameters.get("normal", fit.direction)), tol
    ):
        return "mixed_parallel_surfaces"
    if task == "line":
        if scale[0] < 2.2 * max(scale[1], tol):
            return "ambiguous_long_axis"
        # An elongated surface can support its PCA long axis, but a line
        # primitive additionally requires near-axis observations.
    if len(support) < 6 or (
        task not in ("edge", "corner") and len(support) < 0.45 * len(p)
    ):
        return "insufficient_metric_support"
    if task in ("plane", "box") and _pca(support)[1][1] < 1.5 * tol:
        return "degenerate_plane_support"
    if task in ("circle", "cylinder"):
        if fit.radius is None or fit.radius < 2 * tol:
            return "unresolved_radius"
        uv = (support - fit.origin) @ _basis(fit.direction).T
        angles = np.sort(np.arctan2(uv[:, 1], uv[:, 0]))
        span = 2 * np.pi - np.max(np.diff(np.r_[angles, angles[0] + 2 * np.pi]))
        fit.parameters["angular_coverage_rad"] = float(span)
        if span < 1.45:
            return "short_arc"
        if task == "cylinder" and np.ptp((support - fit.origin) @ fit.direction) < max(
            5 * tol, 0.2 * fit.radius
        ):
            return "insufficient_axial_extent"
    return None


def estimate(points, task, baseline, tolerance_m):
    """Estimate an unoriented observable reference from finite Nx3 points."""
    tasks = {"plane", "line", "circle", "cylinder", "box", "edge", "corner"}
    if task not in tasks or baseline not in {"B0", "B1", "B2", "B3", "B4"}:
        raise ValueError("unknown pose task or baseline")
    tol = float(tolerance_m)
    if not np.isfinite(tol) or tol <= 0:
        raise ValueError("invalid tolerance_m")
    p = np.asarray(points, dtype=float)
    if p.ndim != 2 or p.shape[1] != 3:
        raise ValueError("expected Nx3 points")
    p = p[np.isfinite(p).all(axis=1)]
    result = dict(
        origin_m=None,
        direction=None,
        radius_m=None,
        status="unknown",
        reason=None,
        method=baseline,
        inliers=0,
        residual_m=None,
        stability={},
        observable=[],
        model_scope="visible_surface",
        finite_points=len(p),
    )
    if len(p) < 12:
        return dict(result, reason="insufficient_finite_points")
    try:
        fit = _candidate(p, task, baseline, tol)
        valid = fit.distance <= tol
        result.update(
            method=fit.method,
            inliers=int(valid.sum()),
            residual_m=float(np.sqrt(np.mean(fit.distance[valid] ** 2)))
            if valid.any()
            else None,
        )
        if baseline == "B4" and task == "plane" and _parallel_patches(p, tol):
            return dict(result, reason="mixed_parallel_surfaces")
        if baseline == "B4" and _disconnected(p, tol):
            return dict(result, reason="disconnected_support")
        reason = _quality(p, task, fit, tol)
        if reason:
            return dict(result, reason=reason)
        # Repeat on a deterministic random subsample. Unlike solver convergence
        # this measures how much fitted parameters depend on point selection.
        subset = np.random.default_rng(103).choice(
            len(p), max(9, 3 * len(p) // 4), replace=False
        )
        repeat = _candidate(p[subset], task, baseline, tol)
        delta = repeat.origin - fit.origin
        if task == "plane":
            delta = (delta @ fit.direction) * fit.direction
        elif task in ("line", "cylinder"):
            delta = delta - (delta @ fit.direction) * fit.direction
        angle = np.degrees(
            np.arccos(np.clip(abs(fit.direction @ repeat.direction), 0, 1))
        )
        shift = float(np.linalg.norm(delta))
        radius_shift = (
            None if fit.radius is None else float(abs(fit.radius - repeat.radius))
        )
        result["stability"] = dict(
            subsample_points=len(subset),
            direction_deg=float(angle),
            origin_m=shift,
            radius_m=radius_shift,
        )
        if baseline == "B4" and (
            angle > 15
            or (radius_shift or 0) > max(3 * tol, 0.12 * (fit.radius or 0))
            or shift > max(5 * tol, 0.12 * np.linalg.norm(np.ptp(p, axis=0)))
        ):
            return dict(result, reason="unstable_subsample")
    except (Unobservable, np.linalg.LinAlgError) as exc:
        return dict(result, reason=str(exc))
    observables = dict(
        circle=["circle_center", "radius", "unoriented_normal"],
        cylinder=["axis_line", "radius"],
        line=["visible_origin", "unoriented_axis"],
        plane=["visible_origin", "unoriented_normal"],
        box=["visible_origin", "visible_normals", "visible_extents"],
        edge=["edge_origin", "unoriented_tangent", "unoriented_normal"],
        corner=["corner_origin", "unoriented_normal"],
    )
    if task == "edge" and "normal" not in fit.parameters:
        observables["edge"] = ["edge_origin", "unoriented_tangent"]
    return dict(
        result,
        origin_m=fit.origin.tolist(),
        direction=fit.direction.tolist(),
        radius_m=None if fit.radius is None else float(fit.radius),
        status="symmetric" if task in ("circle", "cylinder") else "partial",
        observable=observables[task],
        **fit.parameters,
    )
