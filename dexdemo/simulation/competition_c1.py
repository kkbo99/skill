"""Control-side final observations from the persistent C1 MuJoCo data."""
import numpy as np

from dexdemo.simulation.grasp_validation import contact_sample
from dexdemo.simulation.wa37_cleaning import CleaningScene
from dexdemo.simulation.wa37_session import SimulationToolbox


class C1ControlSession(SimulationToolbox):
    def physical_goal(self, name, args, prior_hold):
        if name == "OpenLid":
            receiver = args["receiver"]
            joint = self.model.joint(self.rules["bin_lid_joints"][receiver])
            return (receiver in self.verified_open and
                    abs(joint.range[1] - self.data.qpos[joint.qposadr[0]]) <= np.deg2rad(5))
        if name == "PlaceObject":
            if not prior_hold or prior_hold[:2] != (args["instance"], args["receiver"]):
                return False
            rig = prior_hold[2]
            return (self.world.holding == "nothing" and rig.landed(self.data)
                    and np.linalg.norm(self.data.qvel[rig.object_dofs]) <= 0.01)
        if name == "PickObject":
            if self.world.holding != "object":
                return False
            if self.cloth_hold and self.world.tool_id == args["instance"]:
                return bool(CleaningScene(self.model).contact(self.data)["opposed"])
            if not self.held or self.held[0] != args["instance"]:
                return False
            digits, support, load, _, forbidden, _ = contact_sample(self.held[2], 0)
            return digits >= 2 and support <= 0.0001 and load > 0.01 and not forbidden
        if name == "WipeSurface":
            rig = CleaningScene(self.model)
            return bool(rig.collected(self.data).all() and rig.debris_at_rest(self.data))
        return False

    def dispatch(self, req, spec, plugin):
        prior_hold = self.held
        result = super().dispatch(req, spec, plugin)
        if result["ok"] and not self.physical_goal(req.name, req.args, prior_hold):
            result.update(ok=False, reason="IndependentObservationFailed", status="failed")
        return result
