"""Verify a measured opposed cloth pinch by lifting it against gravity on the live rig."""

from copy import copy

import mujoco as mj
import numpy as np

from .wa37_cleaning import CleaningScene


def _unexpected_support(rig, data):
    wrench = np.zeros(6)
    for i, c in enumerate(data.contact):
        if rig.flex not in c.flex:
            continue
        rigid = set(c.geom) - {-1} - rig.hand_geoms - {rig.table}
        if rigid:
            mj.mj_contactForce(rig.m, data, i, wrench)
            if wrench[0] > 0.0001:
                return True
    return False


def _drive(rig, data, path, dest, *, descending=False):
    m = rig.m
    controls, positions, readings = [], [], []
    stage = int(np.ceil(path.duration / m.opt.timestep))
    hold = int(np.ceil(0.3 / m.opt.timestep))
    failure = None
    for k in range(stage + hold):
        command = path.at(min(path.duration, (k + 1) * m.opt.timestep))
        if (
            abs(command - data.ctrl[rig.arm_ctrl]) / m.opt.timestep
            > rig.hardware_velocity + 0.0001
        ).any():
            failure = "ArmCommandVelocity"
            break
        data.ctrl[rig.arm_ctrl] = command
        mj.mj_step(m, data)
        mj.mj_forward(m, data)
        obs = rig.contact(data)
        centre = data.flexvert_xpos[rig.vertices].mean(axis=0)
        readings.append(
            [
                data.time,
                obs["table_N"],
                obs["hand_N"],
                int(obs["opposed"]),
                *centre,
                *data.xpos[rig.palm],
            ]
        )
        controls.append(data.ctrl.copy())
        positions.append(data.qpos.copy())
        failure = obs["collision"] or rig.limit_error(data)
        if not failure and not obs["opposed"]:
            failure = "LostClothPinch"
        if not failure and (
            obs["penetration_m"] > 0.002 or _unexpected_support(rig, data)
        ):
            failure = "UnexpectedClothSupportOrPenetration"
        if failure:
            break
        if descending and obs["table_N"] >= 0.01:
            break

    samples = np.asarray(readings).reshape(-1, 10)
    np.savez_compressed(
        dest,
        ctrl=controls,
        qpos=positions,
        samples=samples,
        columns=[
            "time_s",
            "table_N",
            "hand_N",
            "opposed",
            "cloth_x",
            "cloth_y",
            "cloth_z",
            "palm_x",
            "palm_y",
            "palm_z",
        ],
    )
    return failure, samples, hold


def verify_cloth(model, data, output):
    rig = CleaningScene(model)
    obs = rig.contact(data)
    diag = dict(
        contact=obs,
        scope="verify_and_lift_existing_opposed_pinch",
        approach_backend=None,
    )
    if not obs["opposed"]:
        return "NoVerifiedClothGrasp", diag
    reason = rig.limit_error(data) or obs["collision"]
    if reason or obs["penetration_m"] > 0.002:
        return reason or "PenetrationLimit", diag
    if obs["table_N"] < 0.01:
        return "ClothSupportBaselineRequired", diag
    if not np.all(model.actuator_forcelimited[rig.hctrl]) or np.any(
        abs(model.actuator_forcerange[rig.hctrl]) > 4.000001
    ):
        return "HandTorqueCapRequired", diag
    offsets = np.linspace([0.0, 0.0, 0.005], [0.0, 0.0, 0.030], 6)
    try:
        path = rig.path(data, offsets)
    except ValueError as exc:
        return str(exc), diag
    initial = data.flexvert_xpos[rig.vertices].mean(axis=0)
    diag["start_palm_m"] = data.xpos[rig.palm].tolist()
    negative = copy(data)
    reason, samples, hold = _drive(rig, data, path, output / "cloth-lift.npz")
    passive = []
    for _ in samples:
        mj.mj_step(model, negative)
        mj.mj_forward(model, negative)
        passive.append(negative.flexvert_xpos[rig.vertices].mean(axis=0))
    np.save(output / "cloth-no-lift.npy", passive, allow_pickle=False)
    diag.update(
        samples=len(samples), trace="cloth-lift.npz", negative_trace="cloth-no-lift.npy"
    )
    if reason:
        return reason, diag
    tail = samples[-hold:]
    relative = tail[:, 4:7] - tail[:, 7:10]
    diag.update(
        min_held_rise_m=float(np.min(tail[:, 6]) - initial[2]),
        max_hold_drift_m=float(np.linalg.norm(relative - relative[0], axis=1).max()),
        negative_peak_rise_m=float(np.max(np.asarray(passive)[:, 2]) - initial[2]),
    )
    if (
        len(tail) != hold
        or np.any(tail[:, 1] > 0.0001)
        or diag["min_held_rise_m"] < 0.020
        or diag["max_hold_drift_m"] > 0.005
        or diag["negative_peak_rise_m"] >= 0.020
    ):
        return "DynamicClothHoldFailed", diag
    return None, diag


def lower_cloth(model, data, output, start_palm):
    rig = CleaningScene(model)
    obs = rig.contact(data)
    if not obs["opposed"]:
        return "LostClothPinch", {}
    if obs["table_N"] >= 0.01:
        return None, {}
    delta = np.asarray(start_palm) - data.xpos[rig.palm]
    if delta[2] >= 0 or np.linalg.norm(delta) > 0.04:
        return "ClothReturnPathUnverified", {}
    try:
        path = rig.path(data, np.linspace(0.2 * delta, delta, 5))
    except ValueError as exc:
        return str(exc), {}
    failure, samples, _ = _drive(
        rig, data, path, output / "cloth-lower.npz", descending=True
    )
    if not failure and samples[-1, 1] < 0.01:
        failure = "ClothTableContactRequired"
    return failure, dict(samples=len(samples), trace="cloth-lower.npz")
