"""Optional native PCL 1.15.1 fits of metric points in their observation frame."""
import ctypes
import os
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np


class PCLUnavailable(RuntimeError):
    """Missing native bridge, dependency or incompatible ABI."""


@lru_cache
def _load(path):
    try:
        lib = ctypes.CDLL(str(path))
        if lib.dex_pose_pcl_abi() != 1:
            raise PCLUnavailable("Unsupported PCL bridge ABI")
        floats = np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS")
        integers = np.ctypeslib.ndpointer(np.intc, flags="C_CONTIGUOUS")
        lib.dex_pose_pcl_fit.argtypes = [
            floats, ctypes.c_int, ctypes.c_int, ctypes.c_double,
            floats, ctypes.POINTER(ctypes.c_int), integers,
        ]
        lib.dex_pose_pcl_fit.restype = ctypes.c_int
    except (OSError, AttributeError) as exc:
        raise PCLUnavailable(f"Cannot load PCL bridge at {path}: {exc}") from exc
    return lib


def library():
    suffix = "dylib" if sys.platform == "darwin" else "so"
    default = (Path(__file__).resolve().parents[2] / "logs/perception-v1/issue46/native"
               / f"libdexdemo_pose_pcl.{suffix}")
    return _load(Path(os.environ.get("DEXDEMO_PCL_LIBRARY", default)).resolve())


def fit(points, kind, tolerance_m):
    """Return PCL model coefficients and input-row indices. Boundary uses a metric search radius."""
    kinds = {"line": 0, "circle": 1, "cylinder": 2, "boundary": 3}
    if kind not in kinds or not np.isfinite(tolerance_m) or tolerance_m <= 0:
        raise ValueError("Expected a supported kind and positive finite tolerance in metres")
    rows = np.ascontiguousarray(points, dtype=np.float32)
    if rows.ndim != 2 or rows.shape[1] != 3 or not np.isfinite(rows).all():
        raise ValueError("Expected finite Nx3 points")
    if len(rows) > np.iinfo(np.intc).max:
        raise ValueError("Too many points for PCL indices")
    lib = library()
    if len(rows) < (2 if kind == "line" else 3):
        return {"coefficients": [], "indices": []}
    coefficients = np.empty(7, dtype=np.float32)
    indices = np.empty(len(rows), dtype=np.intc)
    size = ctypes.c_int()
    count = lib.dex_pose_pcl_fit(rows, len(rows), kinds[kind], tolerance_m,
                                 coefficients, ctypes.byref(size), indices)
    if count < 0 or count > len(rows) or not 0 <= size.value <= len(coefficients):
        raise RuntimeError(f"Native PCL {kind} fit failed")
    return {"coefficients": coefficients[:size.value].tolist(), "indices": indices[:count].tolist()}


def organized_edges(frame, measured, relative_step):
    """Run native OrganizedEdgeBase on an H×W optical cloud including NaNs."""
    if not np.isfinite(relative_step) or relative_step <= 0:
        raise ValueError("relative depth step must be positive")
    h, w = frame.depth_m.shape
    if min(h, w) < 2 or w * h > np.iinfo(np.intc).max:
        raise ValueError("invalid organized cloud dimensions")
    if measured.dtype != bool or measured.shape != (h, w):
        raise ValueError("expected aligned validity mask")
    y, x = np.indices((h, w))
    rays = np.stack((x, y, np.ones_like(x)), axis=-1) @ np.linalg.inv(frame.K).T
    xyz = np.ascontiguousarray(rays * np.where(measured, frame.depth_m, np.nan)[..., None], np.float32)
    try:
        compute = library().dex_pcl_organized_edges
    except AttributeError as exc:
        raise PCLUnavailable("Rebuild the PCL bridge for OrganizedEdge support") from exc
    compute.argtypes = [np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS"),
                        ctypes.c_int, ctypes.c_int, ctypes.c_float,
                        np.ctypeslib.ndpointer(np.uintc, flags="C_CONTIGUOUS")]
    compute.restype = ctypes.c_int
    labels = np.empty((h, w), np.uintc)
    if compute(xyz, w, h, relative_step, labels) != 0:
        raise RuntimeError("native organized edge classification failed")
    return labels
