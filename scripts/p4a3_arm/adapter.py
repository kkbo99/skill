"""Offline MDH hypotheses. No device operations or commands."""
import json
from itertools import product
from zipfile import ZipFile
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from dexdemo.simulation.arm_o6 import SDK_ARCHIVE, URDF

def _sdk_config(name):
    with ZipFile(SDK_ARCHIVE) as archive:
        return json.loads(archive.read(f"{SDK_ARCHIVE.stem}/config/{name}.json"))


def _sdk_limits_deg():
    joints = _sdk_config("parameter")["shared"]["joints"]
    limits = np.array([
        [joint["limits"]["soft_min_deg"], joint["limits"]["soft_max_deg"]]
        for joint in joints
    ], dtype=float)
    if limits.shape != (7, 2) or not np.isfinite(limits).all() or np.any(limits[:, 0] >= limits[:, 1]):
        raise ValueError("invalid SDK joint limits")
    return limits


# Sign hypothesis for the offline URDF comparison.
SIGN = np.array([-1, 1, 1, -1, 1, 1, -1])
SDK_DEG = _sdk_limits_deg()
LIMITS = np.array([[float(j.find("limit").get(k)) for k in ("lower", "upper")]
                   for j in ET.parse(URDF).findall("joint")])


def candidate_rad(q_deg):
    """Read-only SDK-like degrees to simulation radians. No silent clipping."""
    raw = np.asarray(q_deg, dtype=object)
    if raw.shape != (7,) or any(isinstance(v, (bool, np.bool_)) or
                                not isinstance(v, (int, float, np.integer, np.floating))
                                for v in raw):
        raise ValueError("expected seven real numbers")
    q = raw.astype(float)
    if not np.isfinite(q).all() or (q < SDK_DEG[:, 0]).any() or (q > SDK_DEG[:, 1]).any():
        raise ValueError("outside SDK soft limits")
    u = SIGN*np.deg2rad(q)
    if (u < LIMITS[:, 0]).any() or (u > LIMITS[:, 1]).any():
        raise ValueError("outside URDF limits")
    return u


def config():
    arms = _sdk_config("mdh")["arms"]
    if arms[0] != arms[1]:
        raise ValueError("MDH differs by side")
    return arms[0]


def homogeneous(r, p):
    t = np.eye(4)
    t[:3, :3], t[:3, 3] = r, p
    return t


def mdh(q, cfg):
    t = np.eye(4)
    for angle, row in zip(q, cfg["mdh"]):
        c, s = np.cos(row["alpha_rad"]), np.sin(row["alpha_rad"])
        a = angle+row["theta_offset_rad"]
        u, v = np.cos(a), np.sin(a)
        t = t @ homogeneous([[u, -v, 0], [c*v, c*u, -s], [s*v, s*u, c]],
                            [row["a_m"], -s*row["d_m"], c*row["d_m"]])
    for key in ("tool", "tcp"):
        t = t @ homogeneous(cfg[key]["rotation"], cfg[key]["translation_m"])
    return t


def compare(m):
    d, cfg = mj.MjData(m), config()

    def urdf(q):
        d.qpos[:7] = q
        mj.mj_kinematics(m, d)
        b = d.body("joint7_Link")
        return homogeneous(b.xmat.reshape(3, 3), b.xpos)

    # Compare in local base coordinates. Anchor only the terminal transform at q=0.
    mount = np.linalg.inv(urdf(np.zeros(7))) @ mdh(np.zeros(7), cfg)

    def errors(qs, signs):
        ref = np.array([mdh(q, cfg) for q in qs])
        actual = np.array([urdf(q*signs) @ mount for q in qs])
        delta = np.linalg.norm(actual[:, :3, 3]-ref[:, :3, 3], axis=1)*1000
        cos = (np.sum(actual[:, :3, :3]*ref[:, :3, :3], axis=(1, 2))-1)/2
        return delta, np.rad2deg(np.arccos(np.clip(cos, -1, 1)))

    # Both signs for symmetric joints, positive only for SDK J4.
    probe = np.vstack([np.eye(7)*.2, -np.delete(np.eye(7), 3, axis=0)*.2])
    ranking = []
    for s in product((-1, 1), repeat=7):
        p, r = errors(probe, s)
        ranking.append(dict(sign=s, mean_deg=float(r.mean()), mean_mm=float(p.mean())))
    ranking.sort(key=lambda x: x["mean_deg"])
    if tuple(SIGN) != ranking[0]["sign"]:
        raise ValueError("direction hypothesis rejected")
    lower, upper = np.sort(LIMITS*SIGN[:, None], axis=1).T
    qs = np.random.default_rng(310).uniform(np.maximum(lower, np.deg2rad(SDK_DEG[:, 0])),
                                           np.minimum(upper, np.deg2rad(SDK_DEG[:, 1])), (512, 7))
    p, r = errors(qs, SIGN)
    return dict(probes=len(probe), hypotheses=len(ranking), best_two=ranking[:2],
                sampled_range_deg=np.rad2deg(np.stack([qs.min(0), qs.max(0)], axis=1)).tolist(),
                terminal_alignment=mount.tolist(), held_out=len(qs),
                position_mm_median_p95_max=np.percentile(p, [50, 95, 100]).tolist(),
                rotation_deg_median_p95_max=np.percentile(r, [50, 95, 100]).tolist(),
                hardware_calibrated=False)
