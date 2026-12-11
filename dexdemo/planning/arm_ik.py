"""Arm inverse kinematics for a full robot state, such as a parked mobile base.

This is a separate module because grasp validations are bound to the hash of `arm_grasp.py`.
"""
import numpy as np

from .arm_grasp import ArmIK as FixedBaseIK

# A joint planned on its hard limit leaves it by about a milliradian once the hand takes load.
LIMIT_MARGIN = 0.01


def inset(limits, margin=LIMIT_MARGIN):
    """Joint limits a plan may use, so that loaded execution stays inside the hard limits."""
    return np.asarray(limits) + [margin, -margin]


class ArmIK(FixedBaseIK):
    def __init__(self, *args, state=None, **kwargs):
        super().__init__(*args, **kwargs)
        if state is not None:
            self.data.qpos[:] = state
