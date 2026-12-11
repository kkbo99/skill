"""World-frame joint references and bounded planar wipe/collection paths."""
from functools import wraps

import numpy as np


class Rejected(ValueError):
    def __init__(self, code, **details):
        super().__init__(code)
        self.code = code
        self.details = details


def tool(fn):
    @wraps(fn)
    def checked(**kwargs):
        try:
            return dict(fn(**kwargs), ok=True, status="ok", reason_code=None)
        except Rejected as exc:
            return dict(exc.details, ok=False, status="rejected", reason_code=exc.code)
        except (ImportError, FileNotFoundError) as exc:
            return dict(ok=False, status="rejected", reason_code="model_unavailable",
                        detail=type(exc).__name__)
        except (ValueError, TypeError, KeyError, ArithmeticError, IndexError, AttributeError) as exc:
            return dict(ok=False, status="rejected", reason_code="invalid_request", detail=str(exc))
    return checked


def vector(value, length):
    array = np.asarray(value, dtype=float)
    if array.shape != (length,) or not np.isfinite(array).all():
        raise ValueError("invalid vector")
    return array


def integer(value, maximum):
    if type(value) is not int or not 1 <= value <= maximum:
        raise ValueError("invalid bounded count")
    return value


def quaternion(value):
    quat = vector(value, 4)
    if not np.isclose(np.linalg.norm(quat), 1., atol=1e-6, rtol=0):
        raise ValueError("expected normalized xyzw")
    return quat


@tool
def plan_articulation(*, part_ref, grasp_id, steps=20):
    """MolmoSpaces 1718261 step_circular_path, generalized to a rigid O6 palm.

    Apply the signed current-to-target joint displacement. No parallel-jaw
    offset or near-target reversal applies to the O6 grasp transform.
    """
    if not grasp_id or part_ref["frame"] != "world":
        raise ValueError("world-frame part and bound grasp required")
    count = integer(steps, 512)
    axis = vector(part_ref["axis"], 3)
    if not np.isclose(np.linalg.norm(axis), 1., atol=1e-6):
        raise ValueError("joint axis must be known and normalized")
    anchor = vector(part_ref["anchor"], 3)
    lo, hi = vector(part_ref["limits"], 2)
    current, target = vector([part_ref["current"], part_ref["target"]], 2)
    if not lo <= min(current, target) <= max(current, target) <= hi or lo == hi:
        raise Rejected("joint_limit")
    palm = part_ref["palm_pose"]
    if palm.get("frame", "world") != "world":
        raise ValueError("invalid palm frame")
    start = vector(palm["position"], 3)
    quat = quaternion(palm["xyzw"])
    values = np.linspace(current, target, count+1)
    joint = part_ref["joint_type"]
    backend = "numpy_slide" if joint == "slide" else "numpy_signed_hinge"
    if joint not in {"hinge", "slide"}:
        raise ValueError("unknown articulation joint")

    # Upstream reverses displacements below 0.1 rad and flattens tilted
    # near-vertical axes. Use our exact signed rigid transform in those cases.
    axial = axis[0] == 0 and axis[1] == 0
    if joint == "hinge" and abs(target-current) >= .1 and (abs(axis[2]) <= .9 or axial):
        try:
            from .molmospaces import step_circular_path
        except ModuleNotFoundError as exc:
            if exc.name != "scipy":
                raise
        else:
            # Upstream accepts wxyz and describes the hinge in its body's
            # local frame. Our inputs are world-frame, so use the identity body.
            info = dict(joint_body_position=anchor, joint_axis=axis,
                        joint_body_orientation=np.eye(3), joint_position=np.zeros(3),
                        joint_pos=current)
            path = step_circular_path(start, np.roll(quat, 1), info, target,
                                      n_waypoints=count, gripper_length=0)
            poses = [dict(position=p.tolist(), xyzw=np.roll(q, -1).tolist(), frame="world")
                     for p, q in zip(path["mocap_pos"], path["mocap_quat"], strict=True)]
            return dict(grasp_id=grasp_id, joint_positions=values.tolist(), palm_targets=poses,
                        geometry_backend="molmospaces_step_circular_path",
                        evidence_level="geometric_reference")

    relative = start-anchor
    poses = []
    for value in values:
        delta = value-current
        if joint == "hinge":
            cosine, sine = np.cos(delta), np.sin(delta)
            pos = anchor + cosine*relative + sine*np.cross(axis, relative)
            pos += (1-cosine)*np.dot(axis, relative)*axis
            v, w = axis*np.sin(delta/2), np.cos(delta/2)
            orientation = np.r_[w*quat[:3] + quat[3]*v + np.cross(v, quat[:3]),
                                w*quat[3] - np.dot(v, quat[:3])]
        else:
            pos, orientation = start + delta * axis, quat
        poses.append(dict(position=pos.tolist(), xyzw=orientation.tolist(), frame="world"))
    return dict(grasp_id=grasp_id, joint_positions=values.tolist(), palm_targets=poses,
                geometry_backend=backend, evidence_level="geometric_reference")


def rectangle(value):
    box = vector(value, 4)
    if np.any(box[:2] >= box[2:]):
        raise ValueError("empty rectangle")
    return box


def swept_fraction(segments, dirt, radius):
    """Union area of swept square footprints clipped to contamination bounds."""
    events = []
    for i, segment in enumerate(segments):
        x0, x1 = sorted((segment["start"][0], segment["end"][0]))
        interval = (max(x0-radius, dirt[0]), min(x1+radius, dirt[2]))
        y = segment["start"][1]
        bottom, top = max(dirt[1], y-radius), min(dirt[3], y+radius)
        if interval[0] < interval[1] and bottom < top:
            events.extend(((bottom, i, interval), (top, i, None)))
    active = {}
    area, previous = 0., dirt[1]
    for y, i, interval in sorted(events, key=lambda event: event[0]):
        if y > previous and active:
            right, length = dirt[0], 0.
            for a, b in sorted(active.values()):
                length += max(0., b-max(a, right))
                right = max(right, b)
            area += length*(y-previous)
        if interval is None:
            del active[i]
        else:
            active[i] = interval
        previous = y
    return float(np.clip(area/np.prod(dirt[2:]-dirt[:2]), 0., 1.))


@tool
def plan_coverage(*, surface_ref, contamination_ref, contact_width, budget, collection_ref=None,
                  min_coverage_fraction=0.):
    """Raster on a world XY plane. Lift/reobserve between independent strokes.

    Collection requires a mouth spanning each affected scanline. A blocked or
    unreachable mouth rejects the request even if another row is clear.
    """
    limit = integer(budget, 4096)
    table = rectangle(surface_ref["bounds_xy"])
    dirt = rectangle(contamination_ref["bounds_xy"])
    z, width = vector([surface_ref["z_m"], contact_width], 2)
    if not 0 <= min_coverage_fraction <= 1:
        raise ValueError("invalid minimum coverage fraction")
    if width <= 0:
        raise ValueError("positive contact width required")
    radius = width/2
    bounds = np.r_[np.maximum(table[:2]+radius, dirt[:2]),
                   np.minimum(table[2:]-radius, dirt[2:])]
    if np.any(bounds[:2] >= bounds[2:]):
        raise Rejected("insufficient_observation")
    obstacles = [rectangle(b) + [-radius, -radius, radius, radius]
                 for b in surface_ref.get("obstacles_xy", [])]
    mouth = rectangle(collection_ref["opening_xy"]) if collection_ref is not None else None
    if mouth is not None and (np.any(mouth[:2] < table[:2]) or np.any(mouth[2:] > table[2:])):
        raise ValueError("collection mouth outside surface")
    rows = int(np.ceil((bounds[3]-bounds[1])/width)) + 1
    if rows > limit:
        raise Rejected("timeout")
    segments = []
    for i, y in enumerate(np.linspace(bounds[1], bounds[3], rows)):
        intervals = [(table[0]+radius, table[2]-radius)]
        for x0, y0, x1, y1 in obstacles:
            if y0 <= y <= y1:
                intervals = [(l, r) for a, b in intervals
                             for l, r in ((a, min(b, x0)), (max(a, x1), b)) if l < r]
        for a, b in intervals:
            left, right = max(a, bounds[0]), min(b, bounds[2])
            if left >= right:
                continue
            if mouth is None:
                strokes = [(left, right) if i % 2 == 0 else (right, left)]
            else:
                dest = (mouth[0]+mouth[2])/2
                if not (a <= dest <= b and mouth[1]+radius <= y <= mouth[3]-radius
                        and mouth[2]-mouth[0] >= width):
                    raise Rejected("support_collision")
                strokes = [(x, dest) for x in (left, right) if abs(x-dest) > 1e-9]
            for start, end in strokes:
                segments.append(dict(start=[start, y, z], end=[end, y, z],
                                     contact_mode="tangential", reobserve_after=True))
                if len(segments) > limit:
                    raise Rejected("timeout")
    if not segments:
        raise Rejected("insufficient_observation")
    fraction = swept_fraction(segments, dirt, radius)
    if fraction + 1e-9 < min_coverage_fraction:
        raise Rejected("insufficient_observation", covered_fraction=fraction)
    return dict(segments=segments, covered_fraction=fraction, target_bounds_xy=bounds.tolist(), contact_width=width,
                evidence_level="geometric_reference")
