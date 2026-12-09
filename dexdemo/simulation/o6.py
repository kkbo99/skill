"""Standalone right-hand MuJoCo simulation. No Control or device imports."""
import json
from pathlib import Path
from xml.etree import ElementTree

import mujoco as mj
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2] / "assets/linker-sim-assets/hands/o6"


class O6Simulation:
    def __init__(self, root=ROOT):
        root = Path(root)
        self.model = m = mj.MjModel.from_xml_path(str(root / "o6_right.xml"))
        self.data = mj.MjData(m)
        cfg = yaml.safe_load((root / "sdk_channels.yaml").read_text())
        if cfg["convention"] != "linear-fit-v0" or cfg["clip_overrides"]:
            raise ValueError("unsupported channel convention")
        self.channels = tuple(n.replace("{S}", "r") for n in cfg["channels"])
        self.joints = ElementTree.parse(root / "o6_right.urdf").findall("joint")
        drivers = [m.joint(int(i)).name for i in m.actuator_trnid[:, 0]]
        if len(set(self.channels)) != 6 or sorted(drivers) != sorted(self.channels):
            raise ValueError("actuator mapping mismatch")
        self.indices = [drivers.index(name) for name in self.channels]
        for j in self.joints:
            name = j.get("name")
            limits = [float(j.find("limit").get(k)) for k in ("lower", "upper")]
            np.testing.assert_allclose(m.joint(name).range, limits, atol=1e-9)
            mimic = j.find("mimic")
            if mimic is not None:
                i, = np.flatnonzero(m.eq_obj1id == m.joint(name).id)
                if m.eq_obj2id[i] != m.joint(mimic.get("joint")).id:
                    raise ValueError("wrong coupled joint")
                np.testing.assert_allclose(m.eq_data[i, :5], [float(mimic.get("offset")),
                                           float(mimic.get("multiplier")), 0, 0, 0])
        self.reset()

    def reset(self):
        mj.mj_resetData(self.model, self.data)
        mj.mj_forward(self.model, self.data)

    def positions(self):
        return {j.get("name"): float(self.data.joint(j.get("name")).qpos[0]) for j in self.joints}

    def step(self, percentages):
        """Simulation linear-fit-v0 percentages only. Never accepts SDK raw telemetry."""
        a = np.asarray(percentages, dtype=object)
        if a.shape != (6,) or any(isinstance(v, bool) or not isinstance(v, (float, int, np.integer, np.floating))
                                  or not 0 <= v <= 100 for v in a):
            raise ValueError("expected six finite simulation percentages")
        limits = self.model.jnt_range[self.model.actuator_trnid[self.indices, 0]]
        self.data.ctrl[self.indices] = limits[:, 1] - np.ptp(limits, axis=1) * a.astype(float) / 100
        mj.mj_step(self.model, self.data)
        if not np.isfinite(self.data.qpos).all() or any(w.number for w in self.data.warning):
            raise RuntimeError("MuJoCo warning or nonfinite state")

    def check_fk(self):
        """Compare URDF parent-child transforms at the current simulated joint angles."""
        mj.mj_forward(self.model, self.data)
        transforms = {"rh_hand_base_link": np.eye(4)}
        error = 0.
        for joint in self.joints:
            origin = joint.find("origin")
            roll, pitch, yaw = np.fromstring(origin.get("rpy"), sep=" ")
            local = np.eye(4)
            local[:3, 3] = np.fromstring(origin.get("xyz"), sep=" ")
            axis = np.fromstring(joint.find("axis").get("xyz"), sep=" ")
            angle = self.data.joint(joint.get("name")).qpos[0]
            for ax, theta in [(np.eye(3)[2], yaw), (np.eye(3)[1], pitch), (np.eye(3)[0], roll), (axis, angle)]:
                x, y, z = ax
                k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
                local[:3, :3] = local[:3, :3] @ (np.eye(3) + np.sin(theta)*k + (1-np.cos(theta))*k@k)
            child = joint.find("child").get("link")
            t = transforms[child] = transforms[joint.find("parent").get("link")] @ local
            body = self.data.body(child)
            error = max(error, np.max(abs(body.xpos - t[:3, 3])), np.max(abs(body.xmat.reshape(3, 3) - t[:3, :3])))
        return float(error)


if __name__ == "__main__":
    sim = O6Simulation()
    errors = [sim.check_fk()]
    for amount in (80, 100):
        for _ in range(240):
            sim.step([amount] * 6)
        errors.append(sim.check_fk())
        print(json.dumps(dict(mujoco=mj.__version__, time=sim.data.time, channels=sim.channels,
                              positions=sim.positions(), contacts=sim.data.ncon, fk_max_abs=errors[-1])))
    if max(errors) >= 1e-6:
        raise SystemExit("FK mismatch")
