"""Offline Python interface to the pinned, optional CPU OctoMap bridge."""

from __future__ import annotations

import ctypes
from functools import lru_cache
from operator import index
import os
from pathlib import Path
import sys
from threading import Lock
from weakref import finalize

import numpy as np

WorldKey = tuple[int, int, int]

_DOUBLE_PTR = ctypes.POINTER(ctypes.c_double)
_KEY_PTR = ctypes.POINTER(ctypes.c_int32)
_SIZE_PTR = ctypes.POINTER(ctypes.c_size_t)
_HANDLE = ctypes.c_void_p
_KEY_OFFSET = 32768
_OCTOMAP_VERSION = "1.10.0"


class OctomapUnavailableError(RuntimeError):
    """The requested real OctoMap build could not be loaded."""

    def __init__(self, library: Path, detail: str):
        self.library = library
        super().__init__(
            f"OctoMap CPU bridge unavailable at {library}. "
            f"Build it with scripts/perception/octomap/build.sh. {detail}"
        )


def _library_path(library: str | os.PathLike[str] | None) -> Path:
    configured = library if library is not None else os.environ.get("DEXDEMO_OCTOMAP_LIBRARY")
    if configured is not None:
        return Path(configured).expanduser().resolve()
    suffix = "dylib" if sys.platform == "darwin" else "so"
    return (Path(__file__).resolve().parents[2] / "logs" / "perception-v1" / "issue38" /
            "native" / f"libdexdemo_octomap.{suffix}")


@lru_cache
def _load_library(path: Path) -> ctypes.CDLL:
    declarations = {
        "abi": (ctypes.c_uint,),
        "create": (_HANDLE, ctypes.c_double),
        "delete": (None, _HANDLE),
        "scan": (ctypes.c_int, _HANDLE, _DOUBLE_PTR, _DOUBLE_PTR, ctypes.c_size_t,
                 _DOUBLE_PTR, ctypes.c_size_t, ctypes.c_bool, ctypes.POINTER(_HANDLE)),
        "scan_keys": (_KEY_PTR, _HANDLE, ctypes.c_bool, _SIZE_PTR),
        "delete_scan": (None, _HANDLE),
        "updated": (_HANDLE, _HANDLE, _KEY_PTR, ctypes.c_size_t, _KEY_PTR, ctypes.c_size_t),
        "occupied": (ctypes.c_int, _HANDLE, _KEY_PTR),
        "stats": (None, _HANDLE, _SIZE_PTR),
    }
    try:
        library = ctypes.CDLL(str(path))
        for name, (result, *arguments) in declarations.items():
            function = getattr(library, f"dex_octomap_{name}")
            function.argtypes = arguments
            function.restype = result
        if library.dex_octomap_abi() != 1:
            raise OctomapUnavailableError(path, "Unsupported bridge ABI.")
    except (OSError, AttributeError) as error:
        raise OctomapUnavailableError(path, str(error)) from error
    return library


def _coordinates(value, shape: tuple[int, ...] | None, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    valid_shape = array.shape == shape if shape is not None else array.ndim == 2 and array.shape[1] == 3
    if not valid_shape:
        raise ValueError(f"{name} must have shape {'(3,)' if shape else '(N, 3)'}")
    return np.ascontiguousarray(array)


def _world_key(key: WorldKey) -> WorldKey:
    try:
        x, y, z = (index(value) for value in key)
    except (TypeError, ValueError) as error:
        raise ValueError("OctoMap keys require three integer coordinates") from error
    if any(value < -_KEY_OFFSET or value >= _KEY_OFFSET for value in (x, y, z)):
        raise ValueError("voxel key is out of OctoMap bounds")
    return x, y, z


class OctomapBackend:
    """Sparse, immutable-on-update OctoMap snapshots queried at full resolution."""

    name = "octomap"

    def __init__(self, resolution_m: float, library: str | os.PathLike[str] | None = None):
        resolution_m = float(resolution_m)
        if (not np.isfinite(resolution_m) or resolution_m <= 0 or
                not np.isfinite(1.0 / resolution_m) or
                not np.isfinite(_KEY_OFFSET * resolution_m)):
            raise ValueError("OctoMap resolution must be finite and positive within native bounds")
        native = _load_library(_library_path(library))
        self._attach(resolution_m, native, native.dex_octomap_create(resolution_m))

    def _attach(self, resolution_m: float, native: ctypes.CDLL, handle: int | None) -> None:
        if not handle:
            raise RuntimeError("OctoMap could not allocate an occupancy tree")
        self.resolution_m = resolution_m
        self._native = native
        self._handle = handle
        self._finalizer = finalize(self, native.dex_octomap_delete, handle)
        # computeUpdate uses a scratch buffer inside the otherwise read-only tree.
        self._scan_lock = Lock()

    def scan(
        self, origin: np.ndarray, points: np.ndarray, free_points: np.ndarray | None = None
    ) -> tuple[set[WorldKey], set[WorldKey]]:
        """Return disjoint free and occupied keys without updating the tree.

        With free_points supplied, its ray endpoints are exclusive and points
        supplies occupied endpoints independently. The observation layer owns
        depth validity, maximum range and the shortening policy.
        """
        origin = _coordinates(origin, (3,), "origin")
        points = _coordinates(points, None, "points")
        free_data = None
        free_count = 0
        if free_points is not None:
            free_points = _coordinates(free_points, None, "free_points")
            free_data = free_points.ctypes.data_as(_DOUBLE_PTR)
            free_count = len(free_points)
        result = _HANDLE()
        with self._scan_lock:
            status = self._native.dex_octomap_scan(
                self._handle, origin.ctypes.data_as(_DOUBLE_PTR), points.ctypes.data_as(_DOUBLE_PTR),
                len(points), free_data, free_count, free_points is not None, ctypes.byref(result)
            )
        if status == -1:
            raise ValueError("scan contains out-of-bounds or non-representable OctoMap coordinates or rays")
        if status != 0:
            raise RuntimeError("OctoMap failed to compute scan keys")
        try:
            return self._read_keys(result, False), self._read_keys(result, True)
        finally:
            self._native.dex_octomap_delete_scan(result)

    def _read_keys(self, result: _HANDLE, occupied: bool) -> set[WorldKey]:
        count = ctypes.c_size_t()
        data = self._native.dex_octomap_scan_keys(result, occupied, ctypes.byref(count))
        if not count.value:
            return set()
        coordinates = np.ctypeslib.as_array(data, shape=(count.value * 3,)).reshape(-1, 3)
        return {tuple(key) for key in coordinates.tolist()}

    def updated(self, free: set[WorldKey], occupied: set[WorldKey]) -> OctomapBackend:
        """Return an independent tree with this update and its native change count."""
        occupied_keys = {_world_key(key) for key in occupied}
        free_keys = {_world_key(key) for key in free} - occupied_keys
        free_array = np.asarray(list(free_keys), dtype=np.int32).reshape(-1, 3)
        occupied_array = np.asarray(list(occupied_keys), dtype=np.int32).reshape(-1, 3)
        native = self._native
        handle = native.dex_octomap_updated(
            self._handle, free_array.ctypes.data_as(_KEY_PTR), len(free_array),
            occupied_array.ctypes.data_as(_KEY_PTR), len(occupied_array)
        )
        if not handle:
            raise RuntimeError("OctoMap could not clone and update its occupancy tree")
        snapshot = object.__new__(OctomapBackend)
        snapshot._attach(self.resolution_m, native, handle)
        return snapshot

    def occupied(self, key: WorldKey) -> bool | None:
        """Return True, False or None for occupied, free or unobserved."""
        coordinates = (ctypes.c_int32 * 3)(*_world_key(key))
        state = self._native.dex_octomap_occupied(self._handle, coordinates)
        if state == 0:
            return None
        return state == 1

    def stats(self) -> dict[str, str | int]:
        counts = (ctypes.c_size_t * 3)()
        self._native.dex_octomap_stats(self._handle, counts)
        return {
            "backend": self.name,
            "version": _OCTOMAP_VERSION,
            "node_count": counts[0],
            "leaf_count": counts[1],
            "changed_keys": counts[2],
        }
