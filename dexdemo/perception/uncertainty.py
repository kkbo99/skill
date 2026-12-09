"""First-order base-frame covariance of measured RGB-D points."""
from dataclasses import dataclass, fields

import numpy as np

from .rgbd import RGBDFrame


@dataclass(frozen=True)
class NoiseModel:
    """Independent, zero-mean measurement and pose errors.

    Pixel coordinates follow (u, v). Depth is optical-axis depth in metres.
    Extrinsic translation and rotation use optical axes about the optical
    origin. Effective kinematic translation and rotation use base axes about
    the base origin. A caller with a joint covariance can derive effective
    pose covariance with J(q) @ covariance_q @ J(q).T, expressing J in this
    perturbation convention. This model consumes its translation and rotation
    blocks under the assumption that their cross-covariance is negligible.

    Each None denotes an unknown component. Pass explicit zeros for sources
    absent from a given camera or modeled as exact. A model is per camera or
    operating condition and describes each returned point's marginal only.
    """

    pixel_cov_px2: np.ndarray | None = None
    depth_variance_m2: float | None = None
    extrinsic_translation_cov_m2: np.ndarray | None = None
    extrinsic_rotation_cov_rad2: np.ndarray | None = None
    kinematic_translation_cov_m2: np.ndarray | None = None
    kinematic_rotation_cov_rad2: np.ndarray | None = None

    def __post_init__(self):
        for field in fields(self):
            value = getattr(self, field.name)
            if value is None:
                continue
            if field.name == "depth_variance_m2":
                variance = np.asarray(value)
                if (variance.ndim != 0 or variance.dtype.kind not in "iuf"
                        or not np.isfinite(float(variance)) or variance < 0):
                    raise ValueError("depth_variance_m2 must be a finite nonnegative scalar")
                value = float(variance)
            else:
                size = 2 if field.name == "pixel_cov_px2" else 3
                value = _covariance(value, size, field.name)
            object.__setattr__(self, field.name, value)

    @property
    def known(self) -> bool:
        return all(getattr(self, field.name) is not None for field in fields(self))


def _covariance(value, size, name):
    array = np.asarray(value)
    error = f"{name} must be a finite symmetric positive semidefinite {size}x{size} covariance"
    if array.shape != (size, size) or array.dtype.kind not in "iuf":
        raise ValueError(error)
    matrix = array.astype(float)
    if not np.isfinite(matrix).all():
        raise ValueError(error)
    scale = np.abs(matrix).max()
    if scale:
        normalized = matrix / scale
        if np.max(np.abs(normalized - normalized.T)) > 1e-12:
            raise ValueError(error)
        symmetric = (normalized + normalized.T) * 0.5
        eigenvalues, axes = np.linalg.eigh(symmetric)
        if eigenvalues[0] < -1e-12:
            raise ValueError(error)
        if eigenvalues[0] < 0:
            symmetric = (axes * np.maximum(eigenvalues, 0)) @ axes.T
        matrix = symmetric * scale
        if not np.isfinite(matrix).all():
            raise ValueError(error)
    matrix.flags.writeable = False
    return matrix


def projection_jacobian(K, uv, depth_m) -> np.ndarray:
    """Jacobian of optical XYZ with respect to (u, v, optical depth)."""
    inverse = np.linalg.inv(K)
    return _projection_jacobian(inverse, _rays(inverse, uv), np.asarray(depth_m))


def _rays(inverse, uv):
    pixels = np.column_stack((uv, np.ones(len(uv))))
    return pixels @ inverse.T


def _projection_jacobian(inverse, rays, depths):
    jacobian = np.empty((len(rays), 3, 3), dtype=float)
    jacobian[:, :, :2] = depths[:, None, None] * inverse[:, :2]
    jacobian[:, :, 2] = rays
    return jacobian


def _rotation_jacobian(points):
    """Derivative of rotating each point about the origin, -[point]_cross."""
    return np.cross(np.eye(3)[None, :, :], points[:, None, :]).transpose(0, 2, 1)


def pose_jacobians(T_base_optical, optical_xyz) -> tuple[np.ndarray, ...]:
    """Return extrinsic translation/rotation and kinematic translation/rotation Jacobians.

    For nominal p_base = R @ p_optical + t, the perturbed point is
    R_kin @ (R @ (R_ext @ p_optical + dt_ext) + t) + dt_kin.
    R_ext and R_kin are small rotations about the optical and base origins,
    respectively. Both angular derivatives are evaluated at zero radians.
    """
    rotation = T_base_optical[:3, :3]
    base_xyz = optical_xyz @ rotation.T + T_base_optical[:3, 3]
    shape = (len(optical_xyz), 3, 3)
    return (
        np.broadcast_to(rotation, shape),
        rotation @ _rotation_jacobian(optical_xyz),
        np.broadcast_to(np.eye(3), shape),
        _rotation_jacobian(base_xyz),
    )


def propagate(frame: RGBDFrame, uv, model: NoiseModel) -> np.ndarray:
    """Return (N, 3, 3) marginal point covariances in base axes, in m².

    Supply an (N, 2) array of integer (u, v) pixel indices. Out-of-image
    coordinates, invalid depth and unknown noise produce all-NaN rows.
    Covariances describe valid depth samples under the supplied small-noise
    model. The caller validates time alignment and any application-specific
    range, and must account for shared pose error when aggregating points.
    """
    uv = np.asarray(uv)
    if uv.ndim != 2 or uv.shape[1] != 2 or uv.dtype.kind not in "iu":
        raise ValueError("expected an (N, 2) array of integer (u, v) pixels")
    result = np.full((len(uv), 3, 3), np.nan)
    if not model.known:
        return result
    height, width = frame.depth_m.shape
    rows = np.flatnonzero(np.all((uv >= 0) & (uv < (width, height)), axis=1))
    u, v = uv[rows].T
    rows = rows[frame.valid[v, u]]
    u, v = uv[rows].T
    depths = frame.depth_m[v, u].astype(float)

    inverse = np.linalg.inv(frame.K)
    rays = _rays(inverse, uv[rows])
    transform = frame.T_base_optical
    measurement = transform[:3, :3] @ _projection_jacobian(inverse, rays, depths)
    pixel = measurement[:, :, :2]
    depth = measurement[:, :, 2:]
    marginal = (pixel @ model.pixel_cov_px2 @ pixel.transpose(0, 2, 1)
                + model.depth_variance_m2 * (depth @ depth.transpose(0, 2, 1)))
    pose_covariances = (
        model.extrinsic_translation_cov_m2,
        model.extrinsic_rotation_cov_rad2,
        model.kinematic_translation_cov_m2,
        model.kinematic_rotation_cov_rad2,
    )
    for jacobian, covariance in zip(pose_jacobians(transform, rays * depths[:, None]), pose_covariances):
        marginal += jacobian @ covariance @ jacobian.transpose(0, 2, 1)
    result[rows] = (marginal + marginal.transpose(0, 2, 1)) * 0.5
    return result
