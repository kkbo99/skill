"""Kitchen-independent Worker A dual-pedestal box fixture on a Control-owned timeline."""
from copy import copy
from pathlib import Path
from uuid import uuid4

import mujoco as mj
import numpy as np

from dexdemo.planning.wa37_grasp import PHY_PROFILE, checked_entry, index_data, wrist_inputs
from dexdemo.simulation.wa37_arm_execution import placement_paths, trial
from dexdemo.simulation.wa37_session import SimulationStop
from dexdemo.toolbox import Toolbox
from scripts.wa37_cpu_pickplace import box_rig, pickup_plan
from scripts.wa37_replay import replay


class BoxSession(Toolbox):
    mode = "simulation"
    operations = {"plan_box_transfer", "execute_box_transfer", "verify_box_transfer"}
    moving_operations = {"execute_box_transfer"}

    def __init__(self, output):
        self.output = Path(output)
        self.plans = {}
        self.executions = {}
        self.executed = False
        self.faulted = False
        self.gw = SimulationStop(self)
        super().__init__(self.output / "box.sqlite", [{
            "plan_box_transfer": self.plan,
            "execute_box_transfer": self.execute,
            "verify_box_transfer": self.verify,
        }])

    def is_verified(self, name):
        return name == "verify_box_transfer"

    def plan(self, *, grasp_id):
        """Compute and collision-check a seven-axis box transfer in fixed layout A."""
        if self.executed:
            return dict(ok=False, reason="FixtureAlreadyMoved")
        item = index_data()["entries"].get(grasp_id)
        if not item or not item.get("validation"):
            return dict(ok=False, reason="WristValidationRequired")
        entry = item["record"]
        if entry["asset_id"] != "box" or entry["physics_profile"] != PHY_PROFILE:
            return dict(ok=False, reason="BoxBindingMismatch")
        checked_entry(item)
        _, _, candidate, closure, drive = wrist_inputs(entry)
        if drive.torque_cap_nm != 4.0 or drive.gain_scale != 1.0:
            return dict(ok=False, reason="WristDriveProfileMismatch")
        rig = box_rig((0.30, -0.30, 0.0))
        diagnostics = {}
        try:
            plan = pickup_plan(rig, candidate, closure, diagnostics)
            plan.update(placement_paths(rig, plan))
        except ValueError as exc:
            return dict(ok=False, reason=str(exc), diagnostics=diagnostics)
        if not np.isclose(rig.model.body_subtreemass[rig.tool], 0.05):
            return dict(ok=False, reason="PayloadMassMismatch")
        handle = uuid4().hex
        self.plans[handle] = (rig, plan, grasp_id)
        return dict(ok=True, plan_id=handle, grasp_id=grasp_id, diagnostics=diagnostics)

    def execute(self, *, plan_id):
        """Execute one checked plan and its isolated open-hand negative control."""
        if plan_id not in self.plans or self.executed or self.faulted:
            return dict(ok=False, reason="NoCurrentPlan")
        rig, plan, grasp = self.plans[plan_id]
        self.executed = True
        handle = uuid4().hex
        folder = self.output / handle
        folder.mkdir()
        mj.mj_saveModel(rig.model, str(folder / "arm.mjb"), None)
        negative = copy(rig)
        negative.data = copy(rig.data)
        opened = trial(negative, plan, folder, "box", False)
        actual = trial(rig, plan, folder, "box", True)
        self.executions[handle] = (folder, actual, opened)
        return dict(ok=actual["success"], reason=actual["failure"], execution_id=handle,
                    plan_id=plan_id, grasp_id=grasp, closed=actual, open=opened)

    def verify(self, *, execution_id):
        """Independently integrate both control streams and check stable receiver support."""
        if execution_id not in self.executions or self.faulted:
            return dict(ok=False, reason="NoCurrentExecution")
        folder, actual, opened = self.executions[execution_id]
        closed_gate, open_gate = [replay(folder / "arm.mjb", folder / run["trace"])
                                  for run in (actual, opened)]
        # A contact timeout ends before the replay can measure a landing window.
        with np.load(folder / opened["trace"], allow_pickle=False) as trace:
            phases = trace["phase"]
            open_timeout = (open_gate["samples"] == len(phases) == opened["samples"]
                            and len(phases) > 0 and phases[-1] == "confirm"
                            and not np.any(phases == "settled"))
        passed = (actual["success"] and closed_gate.get("stable_receiver_release") is True
                  and opened["failure"] == "ContactTimeout" and not opened["success"]
                  and open_timeout and "stable_receiver_release" not in open_gate)
        return dict(ok=bool(passed), reason=None if passed else "PairedReplayFailed",
                    execution_id=execution_id, closed=closed_gate, open=open_gate)
