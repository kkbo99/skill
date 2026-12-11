"""Additional wrist-rig release gate, continuing from the live lift/hold state."""
import mujoco as mj
import numpy as np

from .grasp_scene import APPROACH, LIFT
from .grasp_validation import contact_sample, ramp


def release(rig, candidate):
    opening = np.array(candidate.opening)
    squeeze = rig.data.ctrl[rig.drives].copy()
    states = {name: [] for name in ("qpos", "qvel", "ctrl")}
    samples = []
    for index in range(2400):
        height = LIFT*(1-ramp(index, 0, 650)) + APPROACH*ramp(index, 1250, 650)
        controls = squeeze + (opening - squeeze)*ramp(index, 650, 550)
        rig.command(controls, height)
        mj.mj_step(rig.model, rig.data)
        mj.mj_forward(rig.model, rig.data)
        for name, rows in states.items():
            rows.append(getattr(rig.data, name).copy())
        digits, support, load, depth, forbidden, _ = contact_sample(rig, index)
        samples.append([rig.data.time, support, load, depth, forbidden, digits,
                        *rig.data.xpos[rig.tool], np.linalg.norm(rig.data.qvel[-6:]),
                        rig.data.warning.number.sum()])
    samples = np.asarray(samples)
    return {"result": evaluate_release(samples, rig.model.qpos0[-7:-4]),
            "trace": {"release_samples": samples, **{"release_" + k: np.asarray(v) for k, v in states.items()},
                      "release_columns": np.array(["time_s", "support_N", "hand_N", "depth_m", "forbidden",
                                                   "digits", "x", "y", "z", "free_speed_norm", "warnings"])}}


def evaluate_release(samples, original_center):
    if samples.shape != (2400, 11) or not np.allclose(np.diff(samples[:, 0]), .001):
        raise ValueError("IncompleteReleaseTrace")
    tail = samples[-300:]
    failures = []
    if not np.isfinite(samples).all() or samples[:, -1].any():
        failures.append("UnstableSimulation")
    if samples[:, 4].any() or samples[:, 3].max() > .002:
        failures.append("CollisionDetected")
    if tail[:, 1].min() < .01 or tail[:, 2].max() > .0001 or tail[:, 9].max() > .01:
        failures.append("ReleaseUnsettled")
    if np.linalg.norm(tail[:, 6:9] - original_center, axis=1).max() > .005:
        failures.append("ReleaseOutsideSupportTarget")
    return {"success": not failures, "failures": failures,
            "final_support_N": float(tail[-1, 1]), "max_final_hand_N": float(tail[:, 2].max())}
