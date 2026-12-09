"""Aligned RGB and metric optical-axis depth with explicit camera timing."""
from dataclasses import dataclass, fields
from hashlib import sha256
import json

import numpy as np


_ARRAYS = {"rgb", "depth_m", "valid", "K", "T_base_optical"}
_TIMES = ("rgb_time_ns", "depth_time_ns", "pose_time_ns")


@dataclass(frozen=True)
class RGBDFrame:
    rgb: np.ndarray
    depth_m: np.ndarray
    valid: np.ndarray
    K: np.ndarray
    T_base_optical: np.ndarray
    camera: str
    base: str
    clock: str
    rgb_time_ns: int
    depth_time_ns: int
    pose_time_ns: int
    scene_version: str

    def __post_init__(self):
        for name in _ARRAYS:
            value = np.array(getattr(self, name), copy=True, order="C")
            value.flags.writeable = False
            object.__setattr__(self, name, value)
        if (self.depth_m.ndim != 2 or min(self.depth_m.shape) < 1
                or self.rgb.shape != (*self.depth_m.shape, 3)
                or self.rgb.dtype != np.uint8 or self.depth_m.dtype.kind != "f"
                or self.valid.shape != self.depth_m.shape or self.valid.dtype != bool):
            raise ValueError("expected aligned uint8 RGB, floating metre depth and Boolean validity")
        if not np.all(np.isfinite(self.depth_m[self.valid]) & (self.depth_m[self.valid] > 0)):
            raise ValueError("valid pixels require positive finite depth")
        if (self.K.shape != (3, 3) or not np.isfinite(self.K).all()
                or not np.allclose(self.K[2], [0, 0, 1])
                or not np.isclose(self.K[1, 0], 0) or min(self.K[0, 0], self.K[1, 1]) <= 0):
            raise ValueError("invalid rectified camera intrinsics")
        transform = self.T_base_optical
        if transform.shape != (4, 4) or not np.isfinite(transform).all():
            raise ValueError("invalid rigid optical-to-base transform")
        rotation = transform[:3, :3]
        if (not np.allclose(transform[3], [0, 0, 0, 1])
                or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-7)
                or not np.isclose(np.linalg.det(rotation), 1, atol=1e-7)):
            raise ValueError("invalid rigid optical-to-base transform")
        if any(type(getattr(self, n)) is not int or getattr(self, n) < 0 for n in _TIMES):
            raise ValueError("timestamps must be nonnegative nanosecond integers")
        if any(type(value) is not str or not value.strip()
               for value in (self.camera, self.base, self.clock, self.scene_version)):
            raise ValueError("camera, base, clock and scene identifiers are required")

    @property
    def times_ns(self):
        return tuple(getattr(self, name) for name in _TIMES)


@dataclass(frozen=True)
class RGBDPair:
    fixed: RGBDFrame
    wrist: RGBDFrame
    max_skew_ns: int

    def __post_init__(self):
        fixed, wrist = self.fixed, self.wrist
        if fixed.camera == wrist.camera:
            raise ValueError("a pair requires distinct camera frames")
        if (fixed.base, fixed.clock, fixed.scene_version) != (wrist.base, wrist.clock, wrist.scene_version):
            raise ValueError("pair geometry frame, clock or scene mismatch")
        times = fixed.times_ns + wrist.times_ns
        if type(self.max_skew_ns) is not int or not 0 <= max(times) - min(times) <= self.max_skew_ns:
            raise ValueError("asynchronous RGB, depth or pose")


def array_digest(value):
    """Fingerprint shape, numeric representation and content, independent of strides."""
    array = np.ascontiguousarray(value)
    digest = sha256(json.dumps([array.dtype.str, array.shape]).encode("ascii"))
    digest.update(array.tobytes())
    return digest.hexdigest()


def observation_digest(frame: RGBDFrame):
    """Fingerprint the actual delivered frame, independent of its file/container ID."""
    metadata = ["rgbd-content-1", frame.camera, frame.base, frame.clock,
                frame.scene_version, frame.times_ns]
    parts = [array_digest(getattr(frame, field)) for field in sorted(_ARRAYS)]
    return sha256(json.dumps([metadata, parts], ensure_ascii=True).encode("ascii")).hexdigest()


def measured_depth_at(frame: RGBDFrame, depth, world_points):
    """Return projected-point and nearest-pixel optical depths; NaN is unknown."""
    optical = (world_points - frame.T_base_optical[:3, 3]) @ frame.T_base_optical[:3, :3]
    z = optical[:, 2]
    indices = np.flatnonzero(z > 0.)
    projected = optical[indices] @ frame.K.T
    pixels = projected[:, :2] / projected[:, 2, None]
    size = np.asarray(depth.shape[::-1])
    inside = np.all((pixels >= -.5) & (pixels < size - .5), axis=1)
    u, v = np.floor(pixels[inside] + .5).astype(int).T
    measured = np.full(len(z), np.nan)
    measured[indices[inside]] = depth[v, u]
    return z, measured


def save_observation(path, frame: RGBDFrame):
    np.savez_compressed(path, schema_version="rgbd-1",
                        **{field.name: getattr(frame, field.name) for field in fields(RGBDFrame)})


def load_observation(path) -> RGBDFrame:
    names = {field.name for field in fields(RGBDFrame)}
    with np.load(path, allow_pickle=False) as data:
        if set(data.files) != names | {"schema_version"} or data["schema_version"].item() != "rgbd-1":
            raise ValueError("unexpected RGB-D observation fields or schema")
        return RGBDFrame(**{name: data[name] if name in _ARRAYS else data[name].item() for name in names})
