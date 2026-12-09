"""Optional Open3D 0.19 CPU geometry. RGBDFrame remains the metric authority."""
from dataclasses import dataclass, replace

import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree

from .geometry import DEFAULT_DEPTH_RANGE, Surface, metric_support, reconstruct
from .rgbd import RGBDFrame


def metric_depth(frame, mask, max_skew_ns=20_000_000, *, depth_range=DEFAULT_DEPTH_RANGE):
    use, fraction = metric_support(frame, mask, depth_range, max_skew_ns)
    if not np.isclose(frame.K[0, 1], 0., atol=1e-10, rtol=0):
        raise ValueError("Open3D pinhole requires zero skew")
    depth = np.zeros(frame.valid.shape, dtype=np.float32)
    depth[use] = frame.depth_m[use]
    return depth, use, fraction


def backproject(frame: RGBDFrame, mask=None, *, depth_range=DEFAULT_DEPTH_RANGE) -> Surface:
    """Open3D legacy factory uses world-to-optical extrinsic and Float32 metres."""
    depth, use, fraction = metric_depth(frame, mask, depth_range=depth_range)
    height, width = depth.shape
    k = frame.K
    pinhole = o3d.camera.PinholeCameraIntrinsic(width, height, k[0, 0], k[1, 1], k[0, 2], k[1, 2])
    cloud = o3d.geometry.PointCloud.create_from_depth_image(
        o3d.geometry.Image(depth), pinhole, np.linalg.inv(frame.T_base_optical),
        depth_scale=1., depth_trunc=open3d_depth_limit(depth_range), project_valid_depth_only=True)
    y, x = np.nonzero(use)
    xyz = np.asarray(cloud.points).copy()
    if len(xyz) != len(x):
        raise RuntimeError("Open3D point count differs from validated depth pixels")
    return Surface(xyz, np.full_like(xyz, np.nan), np.column_stack((x, y)), fraction,
                   frame.base, frame.clock, frame.scene_version, frame.depth_time_ns)


def open3d_depth_limit(depth_range):
    # The shared filter uses an inclusive upper bound. Leave one Float32 step
    # for the native routines' cutoff after the depth image conversion.
    return float(np.nextafter(np.float32(depth_range.max_m), np.float32(np.inf)))


def _cloud(points, normals=None):
    result = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
    if normals is not None:
        result.normals = o3d.utility.Vector3dVector(normals)
    return result


def filtered_surface(frame, mask=None, *, depth_range=DEFAULT_DEPTH_RANGE):
    """Reject normals at depth edges or where the 3D neighborhood mixes layers."""
    surface = backproject(frame, mask, depth_range=depth_range)
    if not len(surface.xyz_m):
        return surface
    support = np.zeros(frame.valid.shape, dtype=bool)
    x, y = surface.uv.T
    support[y, x] = True
    reference = reconstruct(frame, support, max_depth_step_m=.003, depth_range=depth_range)
    if not np.array_equal(surface.uv, reference.uv):
        raise RuntimeError("Open3D and organized normal pixels differ")
    filtered, indices = _cloud(surface.xyz_m).remove_radius_outlier(nb_points=3, radius=.022)
    idx = np.asarray(indices, dtype=int)
    xyz, uv = surface.xyz_m[idx], surface.uv[idx]
    normals = np.full_like(xyz, np.nan)
    if not len(xyz):
        return replace(surface, xyz_m=xyz, normals=normals, uv=uv)
    filtered.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=.012, max_nn=24),
                              fast_normal_computation=False)
    filtered.orient_normals_towards_camera_location(frame.T_base_optical[:3, 3])
    normals[:] = np.asarray(filtered.normals)
    expected = reference.normals[idx]
    distance, neighbors = cKDTree(xyz).query(xyz, k=8, distance_upper_bound=.012)
    safe = np.minimum(neighbors, len(xyz) - 1)
    layer = np.abs(np.einsum("nki,ni->nk", xyz[safe] - xyz[:, None], expected))
    layer[~np.isfinite(distance)] = 0.
    supported = (np.isfinite(expected).all(axis=1)
                 & (np.einsum("ij,ij->i", normals, expected) >= np.cos(np.deg2rad(30.)))
                 & ((np.isfinite(distance)).sum(axis=1) >= 5)
                 & (np.max(layer, axis=1) <= .0025))
    normals[~supported] = np.nan
    return replace(surface, xyz_m=xyz, normals=normals, uv=uv)


@dataclass(frozen=True)
class ICPResult:
    transform: np.ndarray | None
    overlap: float
    condition: float | None
    rmse_m: float | None
    reason: str | None


def register_local(source: Surface, target: Surface, *, radius_m=.02) -> ICPResult:
    """Point-to-plane ICP as a local diagnostic around the shared calibrated frame."""
    if not np.isfinite(radius_m) or radius_m <= 0:
        raise ValueError("invalid ICP neighborhood")
    if ((source.base, source.clock, source.scene_version) != (target.base, target.clock, target.scene_version)
            or abs(source.stamp_ns - target.stamp_ns) > 20_000_000):
        return ICPResult(None, 0., None, None, "incompatible_observation")
    points = source.xyz_m
    good = np.isfinite(target.normals).all(axis=1)
    expected, normals = target.xyz_m[good], target.normals[good]
    if min(len(points), len(expected)) < 12:
        return ICPResult(None, 0., None, None, "insufficient_surface")
    tree = cKDTree(expected)
    center = points.mean(axis=0)

    def support(values):
        distance, neighbors = tree.query(values)
        keep = distance <= radius_m
        reverse = cKDTree(values).query(expected)[0] <= radius_m
        overlap = float(min(np.mean(keep), np.mean(reverse)))
        xyz, unit = values[keep], normals[neighbors[keep]]
        if len(xyz) < 12 or overlap < .35:
            return overlap, None
        length = max(np.linalg.norm(np.ptp(xyz, axis=0)), .01)
        jacobian = np.column_stack((np.cross((xyz - xyz.mean(axis=0)) / length, unit), unit))
        spectrum = np.linalg.svd(jacobian, compute_uv=False)
        return overlap, float(spectrum[-1] / spectrum[0]) if spectrum[0] else 0.

    overlap, condition = support(points)
    if condition is None:
        return ICPResult(None, overlap, None, None, "insufficient_overlap")
    if condition < .025:
        return ICPResult(None, overlap, condition, None, "degenerate_geometry")
    registration = o3d.pipelines.registration
    result = registration.registration_icp(
        _cloud(points), _cloud(expected, normals), radius_m, np.eye(4),
        registration.TransformationEstimationPointToPlane(),
        registration.ICPConvergenceCriteria(max_iteration=25))
    transform = result.transformation
    rotation = transform[:3, :3]
    if (not np.isfinite(transform).all() or not np.allclose(transform[3], [0, 0, 0, 1])
            or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6)
            or not np.isclose(np.linalg.det(rotation), 1.)):
        return ICPResult(None, overlap, condition, None, "invalid_registration")
    moved = points @ transform[:3, :3].T + transform[:3, 3]
    overlap, final_condition = support(moved)
    angle = np.arccos(np.clip((np.trace(transform[:3, :3]) - 1.) / 2., -1., 1.))
    shift = np.linalg.norm((transform[:3, :3] - np.eye(3)) @ center + transform[:3, 3])
    rmse = float(result.inlier_rmse)
    if not np.isfinite(rmse):
        return ICPResult(None, overlap, final_condition, None, "invalid_registration")
    reason = None
    if final_condition is None or final_condition < .025:
        reason = "refined_geometry_unobservable"
    elif shift > .005 or angle > np.deg2rad(3):
        reason = "calibration_prior_disagreement"
    elif rmse > .006:
        reason = "excess_residual"
    return ICPResult(transform if reason is None else None, overlap, final_condition, rmse, reason)


class TSDFVolume:
    """Bounded, persistent CPU integration using Open3D's native VoxelBlockGrid."""

    def __init__(self, voxel_m, truncation_m, weight_threshold, max_blocks):
        if (not np.isfinite((voxel_m, truncation_m, weight_threshold)).all()
                or not .001 <= voxel_m <= .03 or not 1 <= truncation_m / voxel_m <= 8
                or weight_threshold <= 0 or type(max_blocks) is not int or max_blocks < 1):
            raise ValueError("invalid TSDF resolution, truncation, weight or block budget")
        self.grid = o3d.t.geometry.VoxelBlockGrid(("tsdf", "weight", "color"),
                                                 (o3d.core.float32, o3d.core.float32, o3d.core.float32),
                                                 ((1,), (1,), (3,)), voxel_m, 8, max_blocks)
        self.blocks = set()
        self.max_blocks = max_blocks
        self.truncation_voxels = truncation_m / voxel_m
        self.weight_threshold = weight_threshold

    def integrate(self, frame, mask, depth_range=DEFAULT_DEPTH_RANGE):
        depth, _, _ = metric_depth(frame, mask, depth_range=depth_range)
        if not depth.any():
            return "no_valid_depth"
        depth_limit = open3d_depth_limit(depth_range)
        image = o3d.t.geometry.Image(o3d.core.Tensor(depth))
        intrinsic = o3d.core.Tensor(frame.K.copy(), dtype=o3d.core.float64)
        extrinsic = o3d.core.Tensor(np.linalg.inv(frame.T_base_optical), dtype=o3d.core.float64)
        blocks = self.grid.compute_unique_block_coordinates(
            image, intrinsic, extrinsic, 1., depth_limit, self.truncation_voxels)
        if not blocks.shape[0]:
            return "no_tsdf_blocks"
        proposed = self.blocks | {tuple(key) for key in blocks.numpy()}
        if len(proposed) > self.max_blocks:
            return "capacity_exceeded"
        color = o3d.t.geometry.Image(o3d.core.Tensor(frame.rgb.astype(np.float32) / 255.))
        self.grid.integrate(blocks, image, color, intrinsic, extrinsic, 1., depth_limit, self.truncation_voxels)
        self.blocks = proposed
        return None

    def points(self):
        if not self.blocks:
            return np.empty((0, 3))
        cloud = self.grid.extract_point_cloud(weight_threshold=self.weight_threshold)
        return cloud.point.positions.numpy()


def tsdf_points(samples, *, stationary_scene=False, voxel_m=.01, depth_ranges=None):
    """Legacy batch wrapper for stationary, calibrated visible depth."""
    if stationary_scene is not True:
        raise ValueError("local TSDF requires declared stationary scene")
    if not np.isfinite(voxel_m) or not .003 <= voxel_m <= .03:
        raise ValueError("invalid local TSDF voxel size")
    volume = TSDFVolume(voxel_m, 3. * voxel_m, .5, 512)
    depth_ranges = {} if depth_ranges is None else depth_ranges
    binding = None
    for frame, mask in samples:
        identity = (frame.base, frame.clock, frame.scene_version)
        if binding is not None and identity != binding:
            raise ValueError("TSDF scene, frame or clock changed")
        binding = identity
        reason = volume.integrate(frame, mask, depth_ranges.get(frame.camera, DEFAULT_DEPTH_RANGE))
        if reason == "capacity_exceeded":
            raise ValueError("TSDF block capacity exceeded")
    return volume.points()
