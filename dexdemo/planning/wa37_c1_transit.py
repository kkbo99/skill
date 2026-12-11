"""Convert C1 SDK radians to the existing cuRobo arm proposal coordinates."""

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from .arm_grasp import edge_free


def joint_mapping(native, proxy):
    """Use the two immutable model frames at joint reference instead of a fitted sign convention."""
    signs, offsets = [], []
    for i in range(7):
        j = native.joint(f"right_j{i + 1}")
        k = proxy.joint(int(proxy.actuator_trnid[i, 0]))
        b = native.body(int(native.jnt_bodyid[j.id]))
        a = proxy.body(int(proxy.jnt_bodyid[k.id]))
        axis_dot = float(j.axis @ k.axis)
        if abs(abs(axis_dot) - 1) > 1e-5 or np.max(abs(a.pos - b.pos)) > 1e-5:
            raise ValueError("IncompatibleArmFrame")
        sign = np.sign(axis_dot)
        frame = Rotation.from_quat(np.roll(a.quat, -1)).inv() * Rotation.from_quat(
            np.roll(b.quat, -1)
        )
        rv = frame.as_rotvec()
        theta = rv @ k.axis
        if np.linalg.norm(rv - theta * k.axis) > 2e-5:
            raise ValueError("IncompatibleJointReference")
        offsets.append(
            theta + proxy.qpos0[k.qposadr[0]] - sign * native.qpos0[j.qposadr[0]]
        )
        signs.append(sign)
    return np.asarray(signs), np.asarray(offsets)


def curobo_transit(rig, start, end, clear):
    from .wa37_motion import gpu_budget, gpu_proposal
    from scripts.v04_arm_gpu_benchmark import model

    gpu_budget()
    proxy = model()
    signs, offsets = joint_mapping(rig.model, proxy.model)
    d = proxy.data
    d.qpos[:7] = signs * end + offsets
    mj.mj_kinematics(proxy.model, d)
    pose = dict(
        frame="world",
        position=d.xpos[proxy.palm].tolist(),
        xyzw=np.roll(d.xquat[proxy.palm], -1).tolist(),
    )
    path, _ = gpu_proposal(proxy, signs * start + offsets, pose)
    path = (np.asarray(path) - offsets) * signs
    if (
        path.ndim != 2
        or path.shape[1] != 7
        or not 2 <= len(path) <= 1024
        or not np.isfinite(path).all()
        or np.max(abs(path[0] - start)) > 1e-4
    ):
        raise ValueError("InvalidGPUTransit")
    path = np.vstack((start, path, end))
    if (
        np.any(path < rig.limits[:, 0])
        or np.any(path > rig.limits[:, 1])
        or not all(edge_free(a, b, clear) for a, b in zip(path, path[1:]))
    ):
        raise ValueError("FullSceneTransitRejected")
    return path
