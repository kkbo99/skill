"""Full pose of a registered rigid object from masked RGB-D. Reports unknown unless the fit is well supported."""
from dataclasses import dataclass
from itertools import product

import numpy as np
from scipy.ndimage import binary_erosion
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .geometry import MetricDepthError, reconstruct
from .rgbd import measured_depth_at


@dataclass(frozen=True)
class PosePolicy:
    """Acceptance limits. Freeze these before looking at a held-out layout."""
    min_points: int = 80
    inlier_m: float = .005
    min_inliers: float = .85
    free_space_m: float = .010
    max_free_space: float = .05
    min_coverage: float = .50
    pair_m: float = .045
    distinct_m: float = .010
    distinct_deg: float = 20.
    ambiguity: float = 1.25


class KnownShape:
    """Surface samples of one registered asset in its body frame, with declared symmetries."""

    def __init__(self, vertices, faces, symmetries=(), samples=12000):
        triangles = np.asarray(vertices, float)[np.asarray(faces)]
        cross = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
        area = np.linalg.norm(cross, axis=1)
        keep = area > 1e-12
        triangles, cross, area = triangles[keep], cross[keep], area[keep]
        rng = np.random.default_rng(0)
        pick = rng.choice(len(area), samples, p=area / area.sum())
        u, v = rng.random((2, samples))
        flip = u + v > 1
        u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
        a, b, c = triangles[pick].transpose(1, 0, 2)
        self.points = a + u[:, None] * (b - a) + v[:, None] * (c - a)
        self.normals = cross[pick] / area[pick, None]
        self.tree = cKDTree(self.points)
        self.lower, self.upper = triangles.reshape(-1, 3).min(0), triangles.reshape(-1, 3).max(0)
        self.symmetries = [np.eye(4), *map(np.asarray, symmetries)]


def transform(rotation, translation):
    result = np.eye(4)
    result[:3, :3], result[:3, 3] = rotation, translation
    return result


def pose_difference(first, second, symmetries=(np.eye(4),)):
    """Smallest translation and rotation between two poses over equivalent poses."""
    rows = []
    for symmetry in symmetries:
        other = second @ symmetry
        angle = np.degrees(Rotation.from_matrix(first[:3, :3].T @ other[:3, :3]).magnitude())
        rows.append((float(np.linalg.norm(first[:3, 3] - other[:3, 3])), float(angle)))
    return min(rows, key=lambda row: row[0] * 1000 + row[1])


def observed_points(frame, mask, policy):
    """Masked surface without the one-pixel rim, reduced to its largest connected cluster."""
    mask = binary_erosion(mask)
    if not mask.any():
        return np.empty((0, 3))
    try:
        surface = reconstruct(frame, mask)
    except MetricDepthError:
        return np.empty((0, 3))
    points = surface.xyz_m[np.isfinite(surface.normals).all(axis=1)]
    if len(points) < policy.min_points // 2:
        return np.empty((0, 3))
    tree, todo, best = cKDTree(points), set(range(len(points))), []
    while todo:
        front, group = [todo.pop()], []
        while front:
            group += front
            near = {j for row in tree.query_ball_point(points[front], .008) for j in row} & todo
            todo -= near
            front = list(near)
        if len(group) > len(best):
            best = group
    return points[best]


def refine(points, pose, shape, gates):
    """Point-to-plane registration of observed points onto the known surface."""
    pose = pose.copy()
    for gate in gates:
        local = (points - pose[:3, 3]) @ pose[:3, :3]
        distance, index = shape.tree.query(local)
        use = distance < gate
        if use.sum() < 12:
            break
        q, normal = local[use], shape.normals[index[use]]
        residual = np.einsum("ij,ij->i", normal, q - shape.points[index[use]])
        centre = q.mean(0)
        jacobian = np.hstack((np.cross(q - centre, normal) / .03, normal))
        step = np.linalg.solve(jacobian.T @ jacobian + 1e-2 * use.sum() / 100 * np.eye(6),
                               -jacobian.T @ residual)
        turn = Rotation.from_rotvec(step[:3] / .03).as_matrix()
        delta = transform(turn, centre - turn @ centre + step[3:])
        pose = pose @ np.linalg.inv(delta)
    return pose


def visibility(pose, shape, frames, policy):
    """How the cameras see a hypothesised object.

    Violation: share of its camera-facing surface with a measurement clearly behind it, where it would
    have blocked the view. Coverage: share actually measured in place, in the camera that sees it best.
    """
    seen = broken = 0
    coverage = 0.
    world = shape.points @ pose[:3, :3].T + pose[:3, 3]
    normals = shape.normals @ pose[:3, :3].T
    for frame in frames:
        ray = world - frame.T_base_optical[:3, 3]
        facing = np.einsum("ij,ij->i", normals, ray) < -.3 * np.linalg.norm(ray, axis=1)
        expected, measured = measured_depth_at(frame, np.where(frame.valid, frame.depth_m, np.nan), world[facing])
        known = np.isfinite(measured)
        if known.sum() < 100:
            continue
        gap = measured[known] - expected[known]
        seen += len(gap)
        broken += (gap > policy.free_space_m).sum()
        coverage = max(coverage, float((np.abs(gap) < policy.free_space_m).mean()))
    return (float(broken / seen) if seen else 1.), coverage


def hypotheses(points, shape):
    top, centre = np.quantile(points[:, 2], .98), (points.min(0) + points.max(0)) / 2
    corners = np.array(list(product(*zip(shape.lower, shape.upper))))
    for tilt in ((0, 0), (90, 0), (-90, 0), (180, 0), (0, 90), (0, -90)):
        for yaw in range(0, 360, 15):
            rotation = (Rotation.from_euler("z", yaw, degrees=True)
                        * Rotation.from_euler("xy", tilt, degrees=True)).as_matrix()
            box = corners @ rotation.T
            middle = (box.min(0) + box.max(0)) / 2
            yield transform(rotation, [*(centre - middle)[:2], top - box[:, 2].max()])


def fit(points, frames, shape, policy):
    """Best supported pose, or a reason. A distinct pose that explains the data as well means unknown."""
    if len(points) < policy.min_points:
        return dict(status="unknown", reason="insufficient_points", points=len(points))
    rng = np.random.default_rng(0)
    coarse = points[rng.choice(len(points), min(250, len(points)), replace=False)]
    fine = points[rng.choice(len(points), min(1500, len(points)), replace=False)]

    def grade(pose, sample):
        local = (sample - pose[:3, 3]) @ pose[:3, :3]
        distance = shape.tree.query(local)[0]
        return np.minimum(distance, .015).mean() * 1000, (distance < policy.inlier_m).mean()

    starts = []
    for start in hypotheses(points, shape):
        pose = refine(coarse, start, shape, [.03] * 5 + [.015] * 5)
        starts.append((grade(pose, coarse)[0] + 20 * visibility(pose, shape, frames, policy)[0], pose))
    starts.sort(key=lambda row: row[0])
    rows = []
    for _, start in starts[:24]:
        pose = refine(fine, start, shape, [.015] * 5 + [.008] * 15)
        distance, inliers = grade(pose, fine)
        violation, coverage = visibility(pose, shape, frames, policy)
        rows.append((distance + 20 * violation, pose, distance, inliers, violation, coverage))
    rows.sort(key=lambda row: row[0])
    cost, pose, distance, inliers, violation, coverage = rows[0]
    rival = next((row for row in rows[1:] if (gap := pose_difference(pose, row[1], shape.symmetries))[0]
                  > policy.distinct_m or gap[1] > policy.distinct_deg), None)
    result = dict(points=len(points), mean_distance_mm=float(distance), inliers=float(inliers),
                  free_space_violation=violation, coverage=coverage, cost=float(cost),
                  rival_cost=None if rival is None else float(rival[0]), pose=pose.tolist())
    reason = ("poor_shape_match" if inliers < policy.min_inliers else
              "contradicts_free_space" if violation > policy.max_free_space else
              "surface_not_seen" if coverage < policy.min_coverage else
              "ambiguous_pose" if rival is not None and rival[0] < policy.ambiguity * cost else None)
    if reason:
        return dict(result, status="unknown", reason=reason, rejected_pose=result.pop("pose"))
    return dict(result, status="estimated", reason=None)


def locate(views, shape, policy=PosePolicy()):
    """Locate one instance. views holds (RGBDFrame, [Boolean mask, ...]) for each camera."""
    frames = [frame for frame, _ in views]
    if len({(f.base, f.clock, f.scene_version) for f in frames}) != 1:
        raise ValueError("views belong to different scenes")
    seen = [[p for p in (observed_points(f, m, policy) for m in masks) if len(p)] for f, masks in views]
    if not any(masks for _, masks in views):
        return dict(status="unknown", reason="not_detected", views=0)
    groups, used = [], set()
    if len(seen) == 2:
        for i, j in product(range(len(seen[0])), range(len(seen[1]))):
            middle = [(p.min(0) + p.max(0)) / 2 for p in (seen[0][i], seen[1][j])]
            if np.linalg.norm(middle[0] - middle[1]) < policy.pair_m:
                groups.append((2, np.vstack((seen[0][i], seen[1][j]))))
                used |= {(0, i), (1, j)}
    groups += [(1, p) for v, row in enumerate(seen) for i, p in enumerate(row) if (v, i) not in used]
    if not groups:
        return dict(status="unknown", reason="insufficient_points", views=0)
    # Largest support first. A patch that lies on an accepted object is part of it, not a second one.
    accepted, rejected = [], []
    for views_seen, points in sorted(groups, key=lambda g: (-g[0], -len(g[1]))):
        if any(_explains(np.array(done["pose"]), points, shape, policy) for done in accepted):
            continue
        result = dict(fit(points, frames, shape, policy), views=views_seen)
        (accepted if result["status"] == "estimated" else rejected).append(result)
    if not accepted:
        return rejected[0]
    if len(accepted) > 1:
        return dict(status="unknown", reason="ambiguous_instance", views=accepted[0]["views"])
    return accepted[0]


def _explains(pose, points, shape, policy):
    local = (points - pose[:3, 3]) @ pose[:3, :3]
    return (shape.tree.query(local)[0] < policy.inlier_m).mean() > .8
