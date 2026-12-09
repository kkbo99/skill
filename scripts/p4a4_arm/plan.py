"""Tool-relative targets, free seven-axis IK implementation and assembled model."""
import json
from pathlib import Path
from typing import Protocol
from xml.etree import ElementTree as ET
from tempfile import NamedTemporaryFile
import mujoco as mj
import numpy as np

from scripts.p4a3_arm.adapter import SDK_DEG, SIGN, LIMITS
from scripts.p4a3_arm.collision import build as arm_model
from scripts.p4a3_tool.grasp import OUT as SOURCE, P, R, Z, scene, H, OPEN_DELTA

OUT = Path("docs/evidence/p4a4_arm")
X = np.array(json.loads((SOURCE/"search.json").read_text())[4]["x"])
LO, HI = np.sort(np.deg2rad(SDK_DEG)*SIGN[:, None], axis=1).T
LO, HI = np.maximum(LO, LIMITS[:, 0]), np.minimum(HI, LIMITS[:, 1])
BASE = [-.273197, -.674377, 0.]
SEED = np.array([-1.336789, -1.341315, 2.354493, -1.194652, 2.79394, -.347435, -.632446])


def target(height):
    t = np.eye(4)
    t[:3, :3] = R
    # The heel rests at (0, 0, Z) after the initial 2 mm drop onto both rails.
    t[:3, 3] = [X[0]/1000, -X[1]/1000, Z+X[2]/1000+height]
    return t


def build(kp=150, kv=15):
    arm = arm_model()
    with NamedTemporaryFile(suffix=".xml") as f:
        mj.mj_saveLastXML(f.name, arm)
        root = ET.parse(f.name).getroot()
    root.find('option').set('timestep', '.001')
    world = root.find("worldbody")
    world.find("body[@name='base_link']").set("pos", " ".join(map(str, BASE)))
    world.extend(ET.fromstring(scene(P)).find("worldbody"))
    # Infinite plane, with a larger rendered patch covering the arm base.
    world.find("geom[@type='plane']").set("size", "1 1 .01")
    # Physical simulation proxy for the uncalibrated 100 mm mounting offset.
    flange = world.find(".//body[@name='joint7_Link']")
    spacer = ET.SubElement(flange, "body", name="arm_spacer")
    ET.SubElement(spacer, "geom", name="mount_proxy", type="cylinder",
                  size=".018 .05", pos="0 0 -.05", mass=".08", rgba=".32 .40 .48 1")
    m = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    assert (m.nu, m.nq, m.neq, m.ngeom-arm.ngeom) == (13, 27, 5, 10)
    m.actuator_gainprm[:7, 0] = kp
    m.actuator_biasprm[:7, 1:3] = [-kp, -kv]
    return m


class IK(Protocol):
    def solve(self, pose: np.ndarray, seed: np.ndarray) -> np.ndarray: ...


class DampedJacobian:
    def __init__(self, m):
        self.m, self.d = m, mj.MjData(m)
        self.p = m.body("rh_hand_base_link").id

    def solve(self, pose, seed):
        m, d, p = self.m, self.d, self.p
        q = seed.copy()
        j = np.zeros((6, m.nv))
        for _ in range(80):
            d.qpos[:7] = q
            mj.mj_kinematics(m, d)
            mj.mj_comPos(m, d)
            err = pose_error(d, p, pose)
            if np.max(abs(err)) < 1e-8:
                return q
            mj.mj_jacBody(m, d, j[:3], j[3:], p)
            a = j[:, :7]
            delta = a.T @ np.linalg.solve(a@a.T+np.eye(6)*1e-6, err)
            q = np.clip(q+delta/max(1, np.max(abs(delta))/.08), LO, HI)
        raise ValueError(f"IK did not converge: {err}, {q}")


def pose_error(d, p, pose):
    quat, rv = np.empty(4), np.empty(3)
    mj.mju_mat2Quat(quat, (pose[:3, :3]@d.xmat[p].reshape(3, 3).T).flatten())
    mj.mju_quat2Vel(rv, quat, 1.)
    return np.r_[pose[:3, 3]-d.xpos[p], rv]


def solve(m, backend=None):
    backend = backend or DampedJacobian(m)
    d = mj.MjData(m)
    d.qpos[7:18] = H.expand(X[3:]-OPEN_DELTA)
    q, path, errors, contacts = SEED, [], [], []
    for height in np.linspace(0, .06, 61):
        pose = target(height)
        q = backend.solve(pose, q)
        if not np.isfinite(q).all() or (q < LO).any() or (q > HI).any():
            raise ValueError("invalid IK result")
        d.qpos[:7] = q
        mj.mj_forward(m, d)
        err = pose_error(d, m.body("rh_hand_base_link").id, pose)
        if np.linalg.norm(err[:3]) > 1e-5 or np.linalg.norm(err[3:]) > 1e-4:
            raise ValueError("backend returned an inaccurate pose")
        errors.append([np.linalg.norm(err[:3]), np.linalg.norm(err[3:])])
        path.append(q.tolist())
        for c in d.contact:
            contacts.append([height, *[m.body(m.geom_bodyid[g]).name for g in c.geom], c.dist])
    return dict(path=path, max_translation_m=max(e[0] for e in errors),
                max_rotation_rad=max(e[1] for e in errors), contacts=contacts)


if __name__ == "__main__":
    result = solve(build())
    print(result["path"][0],result["path"][-1],result["contacts"][:10])
