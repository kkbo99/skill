"""Evidence for functional surface support and local approach clearance."""

import numpy as np
from scipy.spatial import cKDTree

from .occupancy import clearance_m, ray_keys


def _keys(points, spacing):
    return np.floor(points / spacing).astype(np.int64)


def _representatives(points, spacing):
    _, index = np.unique(_keys(points, spacing), axis=0, return_index=True)
    return points[index]


def _clear_approach(point, direction, occupancy, values):
    # Occupancy publishes free only beyond its depth/voxel guard. Check the
    # approach outside that guard, and still veto blockers inside it.
    resolution = occupancy.resolution_m
    guard = clearance_m(occupancy)
    start = point + direction * (guard + 2 * resolution)
    verified = False
    for key in ray_keys(start, point, resolution):
        state = values.get(key)
        if state in {"occupied", "conflict", "pending", "expired"}:
            return False
        center = (np.asarray(key) + .5) * resolution
        if (center - point) @ direction > guard:
            if state != "free":
                return False
            verified = True
    return verified


def _corroborated_surface(views, spacing, parallax_deg):
    samples = _representatives(np.concatenate([points for points, _ in views]), spacing)
    visible = []
    for points, origin in views:
        distance, _ = cKDTree(points).query(samples)
        offset = origin - samples
        length = np.linalg.norm(offset, axis=1)
        direction = np.divide(offset, length[:, None], out=np.zeros_like(offset), where=length[:, None] > 0)
        visible.append(((distance <= spacing) & (length > 0), direction))
    cosine = np.cos(np.deg2rad(parallax_deg))
    confirmed = np.zeros(len(samples), dtype=bool)
    for index, (present, direction) in enumerate(visible):
        for earlier, ray in visible[:index]:
            confirmed |= present & earlier & (np.sum(direction * ray, axis=1) <= cosine)
    return float(np.mean(confirmed))


def fixture_surface(patches, origins, occupancy, values, config):
    """Surface-discovery and locally surveyed clearance proxies for test ROIs."""
    views = [(points, origin) for points, origin in zip(patches, origins) if len(points)]
    if not views:
        return False, False, dict(functional_views=0, surface_novelty=None,
                                       surface_corroboration=0., clearance_fraction=0., clear_corridors=0)
    newest, _ = views[-1]
    representatives = _representatives(newest, config.surface_spacing_m)
    novelty = None
    if len(views) > 1:
        earlier = np.concatenate([points for points, _ in views[:-1]])
        distances, _ = cKDTree(earlier).query(representatives)
        novelty = float(np.mean(distances > config.surface_spacing_m))
    resolution = occupancy.resolution_m
    anchors = set()
    surveyed = set()
    for points, origin in views:
        for point in _representatives(points, resolution):
            anchor = tuple(_keys(point, resolution))
            anchors.add(anchor)
            direction = origin - point
            distance = np.linalg.norm(direction)
            if (values.get(anchor) == "occupied" and anchor not in surveyed
                    and distance > clearance_m(occupancy) + 2 * resolution
                    and _clear_approach(point, direction / distance, occupancy, values)):
                surveyed.add(anchor)
    clearance = len(surveyed) / len(anchors)
    corroboration = _corroborated_surface(views, config.surface_spacing_m, config.min_surface_parallax_deg)
    target_hit = any(values.get(key) == "occupied" for key in anchors)
    confirmed = (target_hit and len(views) >= config.min_surface_views
                 and novelty is not None and novelty <= config.max_surface_novelty
                 and corroboration >= config.min_surface_corroboration)
    # A test AABB has no required AFF contact locations. Report the share
    # of surveyed anchors, and require distinct local corridors for the proxy.
    return confirmed, len(surveyed) >= config.min_fixture_clear_corridors, dict(
        functional_views=len(views), surface_novelty=novelty, surface_corroboration=corroboration,
        clearance_fraction=clearance, clear_corridors=len(surveyed))


def semantic_surface(affordance, surfaces, occupancy, values, config):
    """Compare AFF-01 contact samples with oriented measurements and free approach rays."""
    points = np.asarray(affordance.points_m)
    normals = np.asarray(affordance.normals)
    observed = np.concatenate([surface.xyz_m for surface in surfaces])
    directions = np.concatenate([surface.normals for surface in surfaces])
    neighborhoods = cKDTree(observed).query_ball_point(points, config.surface_spacing_m)
    supported = [bool(np.any(directions[neighbors] @ normal >= .5))
                 for normal, neighbors in zip(normals, neighborhoods)]
    clearance = [_clear_approach(point, normal, occupancy, values)
                 for point, normal in zip(points, normals)]
    fraction = float(np.mean(supported))
    return fraction >= config.min_measured_coverage, all(clearance), dict(
        functional_contact_support=fraction, clearance_fraction=float(np.mean(clearance)))
