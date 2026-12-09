"""Offline six-coordinate O6 search and free-body validation in SI units."""
from xml.etree import ElementTree as ET
import numpy as np
import mujoco as mj
from .o6 import ROOT, O6Simulation


class O6Grasp:
    def __init__(self):
        verified = O6Simulation()
        xml = ET.parse(ROOT / "o6_right.xml")
        xml.find("compiler").set("assetdir", str(ROOT))
        sample = ET.SubElement(xml.find("worldbody"), "body", name="sample", pos=".035 0 .075")
        ET.SubElement(sample, "freejoint")
        ET.SubElement(sample, "geom", name="probe", type="capsule", size=".022 .045",
                      quat="1 1 0 0", mass=".06", rgba=".95 .45 .07 1", friction=".8 .005 .0001")
        self.m = m = mj.MjModel.from_xml_string(ET.tostring(xml.getroot(), encoding="unicode"))
        self.d = mj.MjData(m)
        self.names = verified.channels
        self.drivers = np.array([m.joint(n).id for n in self.names])
        self.passive, self.parents = m.eq_obj1id.copy(), m.eq_obj2id.copy()
        self.ratios = m.eq_data[:, 1].copy()
        self.bounds = m.jnt_range[self.drivers].copy()
        if (m.nq, m.nu, m.neq) != (18, 6, 5) or set(self.drivers) | set(self.passive) != set(range(11)):
            raise ValueError("unexpected O6 topology")
        for child, parent, ratio in zip(self.passive, self.parents, self.ratios):
            i = self.names.index(m.joint(parent).name)
            lo, hi = m.jnt_range[child] / ratio
            self.bounds[i] = max(lo, self.bounds[i,0]), min(hi, self.bounds[i,1])
        self.probe = m.geom("probe").id
        self.geoms = [int(i) for i in np.flatnonzero(m.geom_contype) if i != self.probe]
        self.targets = [j for j,i in enumerate(self.geoms) if m.body(m.geom_bodyid[i]).name.endswith("distal")]

    def expand(self, u):
        u = np.asarray(u, dtype=float)
        if (u.shape != (6,) or not np.isfinite(u).all() or
                (u < self.bounds[:,0]).any() or (u > self.bounds[:,1]).any()):
            raise ValueError("invalid SDK-ordered radians")
        q = np.empty(11)
        q[self.drivers] = u
        q[self.passive] = q[self.parents] * self.ratios
        return q

    def place(self, x):
        self.d.qpos[:11] = self.expand(x[:6])
        self.d.qpos[11:14] = x[6:]
        mj.mj_forward(self.m, self.d)

    def distances(self, x):
        self.place(x)
        return np.array([mj.mj_geomDistance(self.m, self.d, i, self.probe, .2, None)
                         for i in self.geoms])

    def optimize(self, seed):
        mj.mj_resetData(self.m,self.d)
        # Search six independent angles plus object translation. All values are
        # simulated starting guesses. A positive clearance avoids initial preload.
        def residual(x):
            gap = self.distances(x)
            return np.r_[gap[self.targets] - .0004, 8*np.minimum(gap-.00015, 0),
                         .0005*(x[:6]-seed[:6]), .08*(x[6:]-seed[6:])]
        lo = np.r_[self.bounds[:,0], .022,-.01,.055]
        hi = np.r_[self.bounds[:,1], .057,.01,.095]
        # Projected damped Gauss-Newton in normalized coordinates.
        span = hi-lo
        x = np.clip(seed, lo, hi)
        damping = 1e-5
        r = residual(x)
        for _ in range(65):
            dx = np.where(x < (hi+lo)/2, 1e-5, -1e-5)
            jac = np.column_stack([(residual(x+h)-r)/v for h,v in zip(np.diag(span*dx),dx)])
            step = np.linalg.solve(jac.T@jac + damping*np.eye(len(x)), -jac.T@r)
            proposal = np.clip(x + span*step, lo, hi)
            trial = residual(proposal)
            if trial@trial < r@r:
                x,r = proposal,trial
                damping = max(1e-9,damping/2)
                if np.linalg.norm(step) < 1e-6:
                    break
            else:
                damping *= 4
        return x

    def contacts(self):
        records = []
        for i,c in enumerate(self.d.contact):
            if self.probe not in c.geom:
                continue
            f = np.zeros(6)
            mj.mj_contactForce(self.m, self.d, i, f)
            if f[0] <= 0:
                continue
            sign = 1 if c.geom2 == self.probe else -1
            other = c.geom1 if sign == 1 else c.geom2
            records.append(dict(link=self.m.body(self.m.geom_bodyid[other]).name,
                                point=c.pos.tolist(), inward=(sign*c.frame[:3]).tolist(),
                                depth=-float(c.dist), normal_N=float(f[0])))
        return records

    def rollout(self, x, squeeze, steps=960):
        m,d = self.m,self.d
        mj.mj_resetData(m,d)
        if self.distances(x).min() < 0 or d.ncon:
            raise ValueError("initial collision")
        goal = np.clip(x[:6]+squeeze*np.array([1,0,1,1,1,1]), *self.bounds.T)
        for frame in range(steps):
            u = x[:6] + min(1., (frame+1)/24)*(goal-x[:6])
            d.ctrl[:] = self.expand(u)[m.actuator_trnid[:,0]]
            mj.mj_step(m,d)
            mj.mj_forward(m,d)
            if not np.isfinite(d.qpos).all() or any(w.number for w in d.warning):
                raise RuntimeError("invalid dynamics")
            yield dict(time=d.time, qpos=d.qpos.copy().tolist(), ctrl=d.ctrl.copy().tolist(),
                       coupling=float(abs(d.qpos[self.passive]-d.qpos[self.parents]*self.ratios).max()),
                       self_contact=any(self.probe not in c.geom for c in d.contact),
                       contacts=self.contacts())
