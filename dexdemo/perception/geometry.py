"""Visible-surface geometry from RGB-D and task-scoped incremental reconstruction."""
from dataclasses import dataclass, field

import numpy as np

from dexdemo.core.task_spec import TaskSpec
from .rgbd import RGBDFrame


class MetricDepthError(ValueError):
    """Selected depths have no support in the camera's metric range."""


@dataclass(frozen=True)
class DepthRange:
    min_m: float = .04
    max_m: float = 3.

    def __post_init__(self):
        if (not all(type(value) in (int, float) for value in (self.min_m, self.max_m))
                or not np.isfinite((self.min_m, self.max_m)).all()
                or not 0 < self.min_m < self.max_m):
            raise ValueError("expected a positive finite camera depth interval in metres")


DEFAULT_DEPTH_RANGE = DepthRange()


def metric_support(frame, mask, depth_range=DEFAULT_DEPTH_RANGE, max_skew_ns=20_000_000):
    if max(frame.times_ns) - min(frame.times_ns) > max_skew_ns:
        raise ValueError("asynchronous RGB, depth or pose")
    region = np.ones_like(frame.valid) if mask is None else np.asarray(mask)
    if region.shape != frame.valid.shape or region.dtype != bool:
        raise ValueError("expected a Boolean instance mask aligned with depth")
    selected = frame.valid & region
    valid = selected & (frame.depth_m >= depth_range.min_m) & (frame.depth_m <= depth_range.max_m)
    if selected.any() and not valid.any():
        raise MetricDepthError(f"selected depth outside metric range "
                               f"[{depth_range.min_m:g}, {depth_range.max_m:g}] m")
    return valid, np.count_nonzero(valid) / max(1, np.count_nonzero(region))


@dataclass(frozen=True)
class Surface:
    xyz_m: np.ndarray
    normals: np.ndarray
    uv: np.ndarray
    valid_fraction: float
    base: str
    clock: str
    scene_version: str
    stamp_ns: int


def reconstruct(frame: RGBDFrame, mask=None, *, max_depth_step_m=.025,
                max_skew_ns=20_000_000, depth_range=DEFAULT_DEPTH_RANGE) -> Surface:
    """Back-project a rectified image. Estimate camera-facing normals only across valid neighbours."""
    if not np.isfinite(max_depth_step_m) or max_depth_step_m <= 0:
        raise ValueError("depth discontinuity threshold must be positive")
    valid, fraction = metric_support(frame, mask, depth_range, max_skew_ns)
    y, x = np.nonzero(valid)
    pixels = np.column_stack((x, y, np.ones(len(x))))
    points = ((pixels @ np.linalg.inv(frame.K).T) * frame.depth_m[y, x, None])
    organized = np.full((*valid.shape, 3), np.nan)
    organized[y, x] = points
    normals = np.full_like(organized, np.nan)
    mid = organized[1:-1, 1:-1]
    left, right = organized[1:-1, :-2], organized[1:-1, 2:]
    upper, lower = organized[:-2, 1:-1], organized[2:, 1:-1]
    cross = np.cross(lower - upper, right - left)
    lengths = np.linalg.norm(cross, axis=-1)
    supported = lengths > 1e-12
    for neighbor in (left, right, upper, lower):
        supported &= np.abs(neighbor[..., 2] - mid[..., 2]) <= max_depth_step_m
    normals[1:-1, 1:-1][supported] = cross[supported] / lengths[supported, None]
    rotation = frame.T_base_optical[:3, :3]
    return Surface(points @ rotation.T + frame.T_base_optical[:3, 3], normals[y, x] @ rotation.T,
                   pixels[:, :2].astype(int), fraction,
                   frame.base, frame.clock, frame.scene_version, frame.depth_time_ns)


@dataclass(frozen=True)
class FusionResult:
    xyz_m: np.ndarray
    reason: str | None = None


@dataclass
class TaskReconstruction:
    """Session-local visible voxels. The caller assigns observation-derived instance identities."""
    task: TaskSpec
    voxel_m: float = .01
    max_points: int = 100_000
    method: str = "first_hit"
    max_samples: int = 500_000
    _samples: dict = field(default_factory=dict, init=False, repr=False)
    _voxel_counts: dict = field(default_factory=dict, init=False, repr=False)
    _surfaces: dict = field(default_factory=dict, init=False, repr=False)
    _binding: tuple | None = field(default=None, init=False, repr=False)
    _first_ns: int | None = field(default=None, init=False, repr=False)
    _last_ns: int | None = field(default=None, init=False, repr=False)

    def __post_init__(self):
        if not np.isfinite(self.voxel_m) or self.voxel_m <= 0 or self.max_points < 1:
            raise ValueError("invalid fusion resolution or capacity")
        if self.method not in {"first_hit", "centroid", "representative"} or self.max_samples < 1:
            raise ValueError("invalid voxel fusion method or sample capacity")

    def integrate(self, surface: Surface, instance: str) -> FusionResult:
        empty = np.empty((0, 3))
        if instance not in {p.subject for p in self.task.goals}:
            return FusionResult(empty, "outside_task")
        if not len(surface.xyz_m):
            return FusionResult(empty, "no_valid_depth")
        binding = (surface.base, surface.clock, surface.scene_version)
        if self._binding is not None and binding != self._binding:
            return FusionResult(empty, "scene_changed")
        if self._last_ns is not None and (surface.stamp_ns < self._last_ns or
                surface.stamp_ns - self._first_ns > self.task.timeout_s * 1e9):
            return FusionResult(empty, "stale_observation")
        if self.method == "first_hit":
            current = self._surfaces.get(instance, {})
            keys = np.floor(surface.xyz_m / self.voxel_m).astype(np.int64)
            unique, indices = np.unique(keys, axis=0, return_index=True)
            additional = {tuple(key): surface.xyz_m[i].copy() for key, i in zip(unique, indices)
                          if tuple(key) not in current}
            if sum(map(len, self._surfaces.values())) + len(additional) > self.max_points:
                return FusionResult(empty, "capacity_exceeded")
            self._surfaces.setdefault(instance, current).update(additional)
            points = np.array(list(current.values()))
        else:
            total = sum(map(len, self._samples.values())) + len(surface.xyz_m)
            if total > self.max_samples:
                return FusionResult(empty, "sample_capacity_exceeded")
            old = self._samples.get(instance, empty)
            observations = np.concatenate((old, surface.xyz_m))
            # Canonical observation order makes the mean and ties reproducible.
            observations = observations[np.lexsort(observations.T[::-1])]
            keys = np.floor(observations / self.voxel_m).astype(np.int64)
            voxels, inverse, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
            if sum(self._voxel_counts.values()) - self._voxel_counts.get(instance, 0) + len(voxels) > self.max_points:
                return FusionResult(empty, "capacity_exceeded")
            centers = np.zeros((len(voxels), 3))
            np.add.at(centers, inverse, observations)
            centers /= counts[:, None]
            if self.method == "representative":
                distance = np.sum((observations - centers[inverse]) ** 2, axis=1)
                ranked = np.lexsort((np.arange(len(inverse)), distance, inverse))
                points = observations[ranked[np.r_[0, np.cumsum(counts)[:-1]]]]
            else:
                points = centers
            self._samples[instance] = observations
            self._voxel_counts[instance] = len(voxels)
        self._binding = binding
        if self._first_ns is None:
            self._first_ns = surface.stamp_ns
        self._last_ns = surface.stamp_ns
        return FusionResult(points)
