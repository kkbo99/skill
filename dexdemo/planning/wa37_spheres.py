"""Conservative convex-hull sphere covers for offline arm mesh exports."""
from itertools import combinations

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.distance import cdist


def enclosing_ball(vertices):
    center = (vertices.min(axis=0) + vertices.max(axis=0))/2
    return center, float(np.max(np.linalg.norm(vertices-center, axis=1)) + 1e-7)


def split_hull(vertices):
    """Bisect a solid hull. Each child includes all edge/plane intersections.

    A clipped convex polytope's extreme points are retained original vertices
    or edge intersections. A sphere containing its vertices contains its solid.
    """
    hull = ConvexHull(vertices)
    axis = np.argmax(np.ptp(vertices, axis=0))
    coordinate = vertices[:, axis]
    mid = (coordinate.min()+coordinate.max())/2
    faces = hull.simplices
    edges = np.vstack([faces[:, [0,1]], faces[:, [1,2]], faces[:, [2,0]]])
    i, j = edges.T
    crossing = ((coordinate[i] < mid) & (coordinate[j] > mid)) | ((coordinate[j] < mid) & (coordinate[i] > mid))
    a, b = vertices[i[crossing]], vertices[j[crossing]]
    u = (mid-a[:, axis])/(b[:, axis]-a[:, axis])
    cuts = a + (b-a)*u[:, None]
    return [np.unique(np.vstack([vertices[mask], cuts]), axis=0)
            for mask in (coordinate <= mid, coordinate >= mid)]


def reposition(cells, balls, transforms, pairs, margin):
    """Move centers away from interfering neighbors, enclosing every cell vertex."""
    for name, parts in cells.items():
        neighbors = [b if a == name else a for a, b in pairs if name in (a, b)]
        if not neighbors:
            continue
        centers, radii = [], []
        for tf in transforms:
            origin, rotation = tf[name]
            for other in neighbors:
                offset, axes = tf[other]
                centers.extend([(c @ axes.T + offset - origin) @ rotation for c, r in balls[other]])
                radii.extend([r for c, r in balls[other]])
        centers, radii = np.array(centers), np.array(radii)
        for i, points in enumerate(parts):
            center, radius = balls[name][i]
            gaps = np.linalg.norm(centers-center, axis=1) - radii - radius
            nearest = gaps.argmin()
            if gaps[nearest] >= margin:
                continue
            away = center - centers[nearest]
            axes = np.vstack([np.eye(3), -np.eye(3), away / max(np.linalg.norm(away), 1e-12)])
            shifts = radius * np.array([.25, .5, 1., 2.])
            candidates = center + (axes[:, None, :] * shifts[None, :, None]).reshape(-1, 3)
            sizes = cdist(candidates, points).max(axis=1) + 1e-7
            clearance = (cdist(candidates, centers) - radii).min(axis=1) - sizes
            # Prefer a small ball when multiple centers achieve the requested gap.
            feasible = np.flatnonzero(clearance >= margin)
            best = feasible[sizes[feasible].argmin()] if len(feasible) else clearance.argmax()
            if clearance[best] > gaps[nearest]:
                balls[name][i] = candidates[best], sizes[best]


def cover_at_configurations(rig, links, ignored, configurations, *, depth, margin=.002, reposition_centers=False, max_spheres=None):
    """Refine overlapping balls only. Coverage is valid at every configuration.

    Depth controls approximation quality. The returned distances apply only
    at the supplied reference configurations.
    """
    import mujoco as mj
    model = rig.model
    cells = {}
    transforms = []
    for q in configurations:
        data = mj.MjData(model)
        data.qpos[:7] = q
        mj.mj_kinematics(model, data)
        transforms.append({name: (data.body(name).xpos.copy(), data.body(name).xmat.reshape(3,3).copy())
                           for name in links})
    for name in links:
        cells[name] = []
        for g in sorted(rig.robot):
            if model.geom_bodyid[g] != model.body(name).id:
                continue
            if model.geom_type[g] != mj.mjtGeom.mjGEOM_MESH:
                raise ValueError("mesh-only cover")
            mesh = model.geom_dataid[g]
            first = model.mesh_vertadr[mesh]
            verts = model.mesh_vert[first:first+model.mesh_vertnum[mesh]].astype(float)
            rotation = np.empty(9)
            mj.mju_quat2Mat(rotation, model.geom_quat[g])
            points = np.unique(verts @ rotation.reshape(3,3).T + model.geom_pos[g], axis=0)
            cells[name].append(points[ConvexHull(points).vertices])
        if not cells[name]:
            raise ValueError("link without a collision mesh")

    if max_spheres is not None and sum(map(len, cells.values())) > max_spheres:
        raise ValueError("initial cover exceeds sphere budget")
    pairs = [(a,b) for a,b in combinations(links, 2) if b not in ignored[a] and a not in ignored[b]]
    for level in range(depth+1):
        balls = {name: [enclosing_ball(p) for p in cells[name]] for name in links}
        if reposition_centers:
            reposition(cells, balls, transforms, pairs, margin)
        todo = {name: set() for name in links}
        gaps = {}
        for tf in transforms:
            centers = {name: np.array([c for c,r in balls[name]]) @ tf[name][1].T + tf[name][0]
                       for name in links}
            radii = {name: np.array([r for c,r in balls[name]]) for name in links}
            for a,b in pairs:
                distances = cdist(centers[a], centers[b])-radii[a][:,None]-radii[b]
                gaps[a,b] = min(gaps.get((a,b), float("inf")), float(distances.min()))
                ia, ib = np.nonzero(distances < margin)
                todo[a].update(ia)
                todo[b].update(ib)
        if not any(todo.values()) or level == depth:
            break
        if max_spheres is not None and sum(map(len, balls.values())) + sum(map(len, todo.values())) > max_spheres:
            raise ValueError("refined cover exceeds sphere budget")
        cells = {name: [child for i, points in enumerate(parts)
                        for child in (split_hull(points) if i in todo[name] else [points])]
                 for name, parts in cells.items()}
    spheres = {name: [dict(center=c.tolist(), radius=r) for c,r in values]
               for name, values in balls.items()}
    return spheres, gaps
