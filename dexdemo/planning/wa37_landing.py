"""Finite terminal-pose search in an explicit C1 receiver; scratch kinematics only."""

from types import SimpleNamespace

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from dexdemo.simulation.grasp_validation import bottom_height


def receiver_envelope(m, data, interior, object_geoms):
    # Exact axis support of each collision shape in site coordinates.
    axes = data.site_xmat[interior].reshape(3, 3)
    lower, upper = np.full(3, np.inf), np.full(3, -np.inf)
    for g in object_geoms:
        local = axes.T @ (data.geom_xpos[g] - data.site_xpos[interior])
        r = axes.T @ data.geom_xmat[g].reshape(3, 3)
        size = m.geom_size[g]
        k = m.geom_type[g]
        if k == mj.mjtGeom.mjGEOM_BOX:
            extent = abs(r) @ size
        elif k == mj.mjtGeom.mjGEOM_CYLINDER:
            extent = np.linalg.norm(r[:, :2], axis=1) * size[0] + abs(r[:, 2]) * size[1]
        elif k == mj.mjtGeom.mjGEOM_ELLIPSOID:
            extent = np.linalg.norm(r * size, axis=1)
        elif k == mj.mjtGeom.mjGEOM_SPHERE:
            extent = np.full(3, size[0])
        elif k == mj.mjtGeom.mjGEOM_CAPSULE:
            extent = abs(r[:, 2]) * size[1] + size[0]
        elif k == mj.mjtGeom.mjGEOM_MESH:
            mesh = m.geom_dataid[g]
            start, count = m.mesh_vertadr[mesh], m.mesh_vertnum[mesh]
            points = local + m.mesh_vert[start : start + count] @ r.T
            lower = np.minimum(lower, points.min(axis=0))
            upper = np.maximum(upper, points.max(axis=0))
            continue
        else:
            raise ValueError("UnsupportedDishGeometry")
        lower, upper = (
            np.minimum(lower, local - extent),
            np.maximum(upper, local + extent),
        )
    return lower, upper


def allowed_angles(angles):
    """Yaw and tilt in degrees, relative to the pickup orientation in world axes."""
    if angles is None:
        angles = [
            (0, 0),
            (90, 0),
            (-90, 0),
            (180, 0),
            (0, 30),
            (0, -30),
            (90, 45),
            (-90, -45),
            (0, 75),
            (90, -75),
        ]
    values = np.asarray(angles, dtype=float)
    if (
        values.ndim != 2
        or values.shape[1] != 2
        or not 1 <= len(values) <= 12
        or not np.isfinite(values).all()
        or (abs(values) > [180, 90]).any()
    ):
        raise ValueError("InvalidPlacementAngles")
    return values


def receiver_goals(rig, object_palm, ik, angles, diagnostics):
    m = rig.model
    data = mj.MjData(m)
    data.qpos[:] = rig.data.qpos
    j = rig.object_start
    origin = rig.data.xpos[rig.tool].copy()
    initial_rotation = Rotation.from_matrix(rig.data.xmat[rig.tool].reshape(3, 3))
    floor = rig.data.geom_xpos[rig.receiver, 2] + m.geom_size[rig.receiver, 2]
    centre = rig.data.site_xpos[rig.interior].copy()
    axes = rig.data.site_xmat[rig.interior].reshape(3, 3)
    width, depth = m.site_size[rig.interior, :2]
    seeds = [
        rig.data.qpos[rig.arm_q],
        *np.random.default_rng(3).uniform(*rig.limits.T, (3, 7)),
    ]
    anchors = np.array(
        [rig.data.joint(f"right_j{i}").xanchor.copy() for i in range(1, 8)]
    )
    reach = float(np.linalg.norm(np.diff(anchors, axis=0), axis=1).sum())
    palm_rotation = rig.data.xmat[rig.palm].reshape(3, 3)
    last_in_palm = palm_rotation.T @ (anchors[-1] - rig.data.xpos[rig.palm])
    diagnostics["shoulder_to_joint7_upper_bound_m"] = reach
    trace = diagnostics["receiver_goals"] = []
    diagnostics.update(receiver_ik=False, receiver_fit_at_requested_pose=False)
    for location in ("centre", "nearest", "near_edge", "far_edge", "left", "right"):
        for yaw, tilt in allowed_angles(angles):
            rot = (
                Rotation.from_euler("ZY", [yaw, tilt], degrees=True) * initial_rotation
            )
            data.qpos[j : j + 3] = centre
            data.qpos[j + 3 : j + 7] = np.roll(rot.as_quat(), 1)
            mj.mj_kinematics(m, data)
            lo, hi = receiver_envelope(m, data, rig.interior, rig.object_geoms)
            # Derive the admissible XY translation interval of the entire object.
            half = np.array([width, depth])
            low, high = -half - lo[:2] + 0.001, half - hi[:2] - 0.001
            if (low <= high).all():
                near = np.clip((axes.T @ (anchors[0] - centre))[:2], low, high)
                midpoint = (low + high) / 2
                offset = {
                    "centre": midpoint,
                    "nearest": near,
                    "near_edge": [midpoint[0], low[1]],
                    "far_edge": [midpoint[0], high[1]],
                    "left": [low[0], midpoint[1]],
                    "right": [high[0], midpoint[1]],
                }[location]
                data.qpos[j : j + 3] += axes[:, :2] @ offset
            data.qpos[j + 2] += floor - bottom_height(
                SimpleNamespace(model=m, data=data, object_geoms=rig.object_geoms)
            )
            mj.mj_kinematics(m, data)
            target = data.qpos[j : j + 3].copy()
            fits = bool(rig.fits(data))
            row = dict(
                location=location,
                target=target.tolist(),
                yaw_tilt_deg=[yaw, tilt],
                fits=fits,
                ik=False,
                seeds=0,
            )
            trace.append(row)
            if not fits:
                continue
            diagnostics["receiver_fit_at_requested_pose"] = True
            obj = np.eye(4)
            obj[:3, :3], obj[:3, 3] = rot.as_matrix(), target
            target_palm = obj @ object_palm
            wrist = target_palm[:3, 3] + target_palm[:3, :3] @ last_in_palm
            row["required_shoulder_to_joint7_m"] = float(
                np.linalg.norm(wrist - anchors[0])
            )
            row["outside_link_length_bound"] = (
                row["required_shoulder_to_joint7_m"] > reach + 1e-5
            )
            # A triangle-inequality rejection is independent of IK initialisation.
            if row["outside_link_length_bound"]:
                continue
            for seed in seeds:
                row["seeds"] += 1
                try:
                    q = ik.solve(target_palm, seed)
                except ValueError:
                    continue
                row["ik"] = diagnostics["receiver_ik"] = True
                row["joints_rad"] = q.tolist()
                yield (
                    target,
                    target - origin,
                    (rot * initial_rotation.inv()).as_rotvec(),
                )
                break
