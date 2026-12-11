"""Ideal O6 simulation linkage and upstream object-wrench conversion in SI units."""
import mujoco as mj
import numpy as np

from dexdemo.simulation.o6_grasp import O6Grasp


class O6Linkage:
    def __init__(self, hand=None):
        self.hand = hand if hand is not None else O6Grasp()
        h = self.hand
        self.matrix = np.zeros((11, 6))
        self.matrix[h.drivers] = np.eye(6)
        self.matrix[h.passive] = self.matrix[h.parents] * h.ratios[:, None]

    def squeeze(self, controls, contacts, center, *, base_rotation=None):
        """Contacts are (link, world point, wrench exerted on object ABOUT its center).

        Return simulated drive targets for exerting the requested object wrench.
        Reaction on the hand has opposite sign. The drive must oppose that reaction.
        """
        h = self.hand
        controls = np.asarray(controls, dtype=float)
        h.d.qpos[:11] = h.expand(controls)
        mj.mj_forward(h.m, h.d)
        # Rotate world vectors to the palm-aligned simulation axes. Translation
        # cancels in moment shifts; each point below is relative to palm origin.
        rotation = np.eye(3) if base_rotation is None else np.asarray(base_rotation)
        torque = np.zeros(6)
        for link, point, wrench in contacts:
            point, wrench = np.asarray(point), np.asarray(wrench)
            if point.shape != (3,) or wrench.shape != (6,) or not np.isfinite([*point, *wrench]).all():
                raise ValueError("invalid contact wrench")
            force = wrench[:3]
            local_moment = wrench[3:] - np.cross(point - center, force)
            jacp, jacr = np.zeros((3, h.m.nv)), np.zeros((3, h.m.nv))
            mj.mj_jac(h.m, h.d, jacp, jacr, rotation.T @ point, h.m.body(link).id)
            torque += self.matrix.T @ (jacp[:, :11].T @ (rotation.T @ force)
                                       + jacr[:, :11].T @ (rotation.T @ local_moment))
        gains = [h.m.actuator_gainprm[h.m.actuator(n + "_drive").id, 0] for n in h.names]
        return np.clip(controls + torque / gains, *h.bounds.T), torque


def install_squeeze_adapter(center):
    """Patch only the private upstream stage subprocess, before its worker starts."""
    from dexonomy.sim import MuJoCo_OptEnv
    from scipy.spatial.transform import Rotation

    adapter = O6Linkage()

    def squeeze(env, pose, bodies, points, wrenches):
        # Obtain the same object reference used by upstream GraspFilter / ContactQP.
        # This single-box run computes its mass center from the same scene mesh.
        base = pose[:3]
        rotation = Rotation.from_quat(np.roll(pose[3:7], -1)).as_matrix()
        controls = np.asarray(pose[7:])[adapter.hand.drivers]
        controls = np.clip(controls, *adapter.hand.bounds.T)
        contacts = [(name, point - base, wrench) for name, point, wrench in zip(bodies, points, wrenches, strict=True)]
        target, _ = adapter.squeeze(controls, contacts, center - base, base_rotation=rotation)
        return np.r_[pose[:7], adapter.hand.expand(target)]

    MuJoCo_OptEnv.get_squeeze_qpos = squeeze
