"""Visible-surface support from an associated, synchronized RGB-D instance pair."""
from dataclasses import replace

import numpy as np

from .geometry import metric_support
from .rgbd import measured_depth_at


def cross_view_support(surface, other, other_mask, tolerance_m):
    """#50 D2 depth/instance test, sampled in the other original optical image."""
    if not np.isfinite(tolerance_m) or tolerance_m <= 0:
        raise ValueError("expected a positive metric depth tolerance")
    if (surface.base, surface.clock, surface.scene_version) != (other.base, other.clock, other.scene_version):
        raise ValueError("surface and comparison frame belong to different scenes")
    if other_mask.shape != other.valid.shape or other_mask.dtype != bool:
        raise ValueError("comparison mask is not aligned to the optical frame")
    valid, _ = metric_support(other, None)
    z, depth = measured_depth_at(other, np.where(valid, other.depth_m, np.nan), surface.xyz_m)
    _, inside = measured_depth_at(other, other_mask, surface.xyz_m)
    delta = depth - z
    reason = np.full(len(z), "outside_or_no_depth", dtype="U24")
    reason[delta < -tolerance_m] = "foreground_occluded"
    reason[delta > tolerance_m] = "behind_sample"
    consistent = np.abs(delta) <= tolerance_m
    reason[consistent] = "other_instance"
    keep = consistent & (inside == 1)
    reason[keep] = "supported"
    return replace(surface, uv=surface.uv[keep], xyz_m=surface.xyz_m[keep],
                   normals=surface.normals[keep]), reason, delta
