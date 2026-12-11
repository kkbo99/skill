"""Arm inverse kinematics that starts from a full robot state, such as a parked mobile base.

This is a separate module because grasp validations are bound to the hash of `arm_grasp.py`.
"""
from .arm_grasp import ArmIK as FixedBaseIK


class ArmIK(FixedBaseIK):
    def __init__(self, *args, state=None, **kwargs):
        super().__init__(*args, **kwargs)
        if state is not None:
            self.data.qpos[:] = state
