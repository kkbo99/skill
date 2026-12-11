"""Bounded carton release on the isolated O6 wrist, with measured support before opening."""
import mujoco as mj
import numpy as np

from .grasp_scene import APPROACH, LIFT
from .grasp_validation import contact_sample, ramp
from .wa37_release import evaluate_release


PROFILE = "carton_supported_thumb_first_v1"
OPEN_THUMB = 610


def check(samples, reference):
    gate = evaluate_release(samples, reference)
    support = float(np.min(samples[OPEN_THUMB-10:OPEN_THUMB, 1]))
    if support < .01:
        gate["success"] = False
        gate["failures"].append("SupportBeforeReleaseMissing")
    return dict(gate, support_before_open_min_N=support)


def release(rig, candidate):
    opening = np.asarray(candidate.opening)
    goal = rig.data.ctrl[rig.drives].copy()
    thumb = np.array(["thumb" in name for name in rig.hand.names])
    samples = []
    states = {name: [] for name in ("qpos", "qvel", "ctrl")}
    support_ok = True
    for i in range(2400):
        touchdown = .0005
        height = LIFT + (touchdown-LIFT)*ramp(i, 0, 650)
        height += (APPROACH-touchdown)*ramp(i, 1600, 550)
        if i == OPEN_THUMB:
            support_ok = min(row[1] for row in samples[-10:]) >= .01
        alpha = np.where(thumb, ramp(i, OPEN_THUMB, 650), ramp(i, 820, 650))
        rig.command(goal + (opening-goal)*alpha if support_ok else goal,
                    height if support_ok else touchdown)
        mj.mj_step(rig.model, rig.data)
        mj.mj_forward(rig.model, rig.data)
        digits, support, load, depth, forbidden, _ = contact_sample(rig, i)
        d = rig.data
        samples.append([d.time, support, load, depth, forbidden, digits, *d.xpos[rig.tool],
                        np.linalg.norm(d.qvel[-6:]), d.warning.number.sum()])
        for name, rows in states.items():
            rows.append(getattr(d, name).copy())
    samples = np.asarray(samples)
    return dict(result=check(samples, rig.model.qpos0[-7:-4]),
                trace=dict(release_samples=samples, **{"release_"+k: np.asarray(v) for k, v in states.items()}))
