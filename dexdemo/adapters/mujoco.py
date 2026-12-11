"""MuJoCo behind the same adapter interface as a real robot. Simulation only."""
import time

import mujoco as mj
import numpy as np

from dexdemo.adapters.base import AdapterError, BaseRobotAdapter, Joint, RobotState
from dexdemo.config import Config, NotConfigured
from dexdemo.safety import Authorizer, SafetyGateway


class MuJoCoAdapter(BaseRobotAdapter):
    mode = "simulation"

    def __init__(self, model, data, groups, tcp_body):
        """groups maps 'arm', 'hand' or 'base' to {name: actuated joint}. tcp_body None means no tip."""
        self.model, self.data = model, data
        joints = {name: joint for group in groups.values() for name, joint in group.items()}
        self.index = {n: (model.joint(j).qposadr[0], model.joint(j).dofadr[0], model.actuator(j).id)
                      for n, j in joints.items()}     # position, velocity and drive addresses
        self.keep = set(groups.get("hand", ()))
        self.tcp_body = None if tcp_body is None else model.body(tcp_body).id
        self.observers = []                   # called after each step, may return a reason to stop
        self.halted = True

    def connect(self):
        pass

    def close(self):
        pass

    def get_state(self):
        d = self.data
        joints = {name: Joint(float(d.qpos[q]), float(d.qvel[v]), float(d.actuator_force[a]))
                  for name, (q, v, a) in self.index.items()}
        tcp = None if self.tcp_body is None else tuple(map(float, d.xpos[self.tcp_body]))
        return RobotState(time.monotonic(), True, joints, tcp, True)

    def plan_tcp_move(self, xyz, speed):
        raise AdapterError("paths come from the planner")

    def execute(self, group, trajectory, monitor):
        m, d = self.model, self.data
        ctrl = np.array([self.index[n][2] for n in trajectory.joints])
        dofs = np.array([self.index[n][1] for n in trajectory.joints])
        times = np.r_[0.0, trajectory.times]
        points = np.vstack((d.ctrl[ctrl], trajectory.points))
        self.halted = False
        for i in range(int(np.ceil(times[-1] / m.opt.timestep - 1e-9))):
            t = (i + 1) * m.opt.timestep
            d.ctrl[ctrl] = [np.interp(t, times, column) for column in points.T]
            self.step(monitor)
        for _ in range(int(1.5 / m.opt.timestep)):     # as on hardware, wait until the joints come to rest
            if np.max(abs(d.qvel[dofs])) < 1e-3:
                break
            self.step(monitor)

    def step(self, monitor):
        m, d = self.model, self.data
        mj.mj_step(m, d)
        mj.mj_forward(m, d)
        reasons = [observe() for observe in self.observers]
        if d.warning.number.any() or not np.isfinite(d.qpos).all():
            raise AdapterError("UnstableSimulation")
        for reason in filter(None, reasons):
            raise AdapterError(reason)
        monitor()
        if self.halted:
            raise AdapterError("halted")

    def stop(self):
        """Hold the measured position. The hand keeps its command so that it does not let go."""
        self.halted = True
        for name, (q, _, a) in self.index.items():
            if name not in self.keep:
                self.data.ctrl[a] = self.data.qpos[q]


class SimulationConfig(Config):
    """Robot limits held in memory. It cannot describe a real robot."""

    def __init__(self, robot):
        self.dir, self.mode, self.data = "simulation", "simulation", {"robot": robot}

    def digest(self):
        return "simulation"


class SimulationAuthorizer(Authorizer):
    def refusal(self, level, source):
        return None if self.config.mode == "simulation" else super().refusal(level, source)


def simulation_gateway(adapter, config):
    """The normal gateway without human motion grants, which only a simulated robot may skip."""
    if not isinstance(adapter, MuJoCoAdapter) or not isinstance(config, SimulationConfig):
        raise NotConfigured("simulation authorisation is limited to MuJoCo")
    return SafetyGateway(adapter, config, SimulationAuthorizer(config))
