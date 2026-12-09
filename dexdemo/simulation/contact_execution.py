"""Bounded contact-aware transitions for the offline wrist fixture."""
from dataclasses import dataclass

import mujoco as mj
import numpy as np
from scipy.optimize import linprog

from .arm_grasp import fixed_closure_clear

FINGERS = ("thumb", "index", "middle", "ring", "pinky")
WAIT = 500
WINDOW = 50
MIN_NORMAL_N = .02


@dataclass
class Observation:
    loads: np.ndarray
    normals: np.ndarray
    gaps: np.ndarray
    relative: np.ndarray
    rotation: np.ndarray
    tracking: np.ndarray
    torque: np.ndarray
    weight: float
    coupling: float
    forbidden: bool
    sliding: np.ndarray


def finger_id(rig, geom):
    name = rig.model.body(rig.model.geom_bodyid[geom]).name.split("_")
    return FINGERS.index(name[1]) if len(name)>1 and name[1] in FINGERS else None


def oracle(rig, records, relative, rotation, coupling, forbidden):
    m, d = rig.model, rig.data
    loads, normals, gaps = np.zeros(5), np.zeros((5, 3)), np.full(5, .1)
    for g in rig.hand_geoms:
        digit = finger_id(rig, g)
        if digit is not None:
            gaps[digit] = min(gaps[digit], *(mj.mj_geomDistance(m,d,g,b,.1,None) for b in rig.allowed))
    sliding = np.zeros(5)
    for row, contact in zip(records, d.contact, strict=True):
        a,b = map(int,row[1:3])
        if a in rig.hand_geoms and b in rig.allowed:
            digit, sign = finger_id(rig,a), 1
        elif b in rig.hand_geoms and a in rig.allowed:
            digit, sign = finger_id(rig,b), -1
        else:
            continue
        if digit is not None and row[9]>0:
            mu = min(contact.friction[:2]) if contact.dim >= 3 else 0.
            sliding[digit] = min(sliding[digit], mu) if loads[digit] else mu
            loads[digit] += row[9]
            normals[digit] += sign*row[9]*np.asarray(row[6:9])
    return Observation(loads,normals,gaps,relative,rotation,d.ctrl[rig.drives]-d.actuator_length[rig.drives],
                       d.actuator_force[rig.drives].copy(),m.body_subtreemass[rig.tool]*9.81,coupling,bool(forbidden),sliding)


class ContactExecution:
    def __init__(self, arm):
        if arm not in "ABCD" or len(arm)!=1:
            raise ValueError("unknown experiment arm")
        self.arm = arm
        self.events = []
        self.phase = None
        self.lift = None
        self.abort = None
        self.streak = self.loss = 0
        self.reference = None
        self.adjustments = []
        self.offset = np.zeros(6)
        self.samples = []

    def enter(self, phase, step, reason=None):
        if self.phase != phase:
            self.phase = phase
            self.events.append(dict(phase=phase,step=step,reason=reason))
        if phase == "Abort":
            self.abort = reason

    def observe(self, step, obs, close_end=1400):
        active = self.arm in ("C","D")
        if self.abort:
            return
        if obs is None or not all(np.isfinite(v).all() for v in vars(obs).values()):
            self.enter("Abort",step,"InvalidObservation")
            return
        if active and (obs.forbidden or obs.coupling>.020 or max(abs(obs.torque))>4.000001):
            self.enter("Abort",step,"ForbiddenCollision" if obs.forbidden else "DriveOrCouplingLimit")
            return
        if step<850:
            self.enter("Approach",step)
        elif step<close_end:
            self.enter("Close",step)
        elif self.lift is None:
            self.enter("ContactEstablish",step) if self.phase not in ("ContactEstablish","StableConfirm") else None
            count = np.count_nonzero(obs.loads >= MIN_NORMAL_N)
            upward = obs.normals[:,2].sum()+np.dot(obs.sliding, np.linalg.norm(obs.normals[:,:2],axis=1))
            qualified = (count>=2 and upward>=obs.weight and max(abs(obs.tracking))<=.12
                         and max(abs(obs.torque))<3.999)
            if qualified and self.reference is None:
                self.reference = (obs.relative.copy(),obs.rotation.copy())
            if qualified:
                xyz,quat = self.reference
                qualified = (np.linalg.norm(obs.relative-xyz)<=.002 and
                             abs(np.dot(obs.rotation,quat))>=np.cos(np.deg2rad(5)/2))
            if qualified:
                self.streak += 1
            else:
                self.reference = None
                self.streak = 0
            self.enter("StableConfirm" if self.streak else "ContactEstablish",step)
            if ((active and self.streak>=WINDOW) or
                    (not active and step>=close_end+(100 if self.arm=="A" else WAIT))):
                self.lift = step
                self.enter("Lift",step)
            elif step>=close_end+WAIT:
                self.enter("Abort",step,"ContactTimeout")
        else:
            self.loss = self.loss+1 if np.count_nonzero(obs.loads>=MIN_NORMAL_N)<2 else 0
            if active and self.loss>=WINDOW:
                self.enter("Abort",step,"ContactLost")
            elif step>=self.lift+700:
                self.enter("Hold",step)
        self.samples.append(np.r_[step,obs.loads,obs.gaps,obs.normals.ravel(),self.streak])

    def adjust(self, step, obs, rig, opening, goal, preload, closure):
        if self.arm!="D" or self.lift is not None or self.abort or step not in (1450,1650):
            return
        drive_digits = np.array([FINGERS.index(n.split("_")[1]) for n in rig.hand.names])
        span = goal-opening
        eligible = ((abs(span)>1e-8) & (abs(obs.torque)<3.95) & (abs(obs.tracking)<.12)
                    & (obs.loads[drive_digits]<MIN_NORMAL_N))
        for excluded in getattr(self,"failed_channels",()):
            eligible[excluded]=False
        remaining = np.minimum(.016,.025-preload)-abs(self.offset)
        eligible &= remaining>1e-8
        if not eligible.any():
            self.adjustments.append(dict(step=step,reason="NoEligibleDrive"))
            return
        score = np.where(eligible,1/(.001+np.abs(obs.gaps[drive_digits]))/(1+abs(obs.tracking)/.03),-1)
        i = int(score.argmax())
        maximum = min(.008, remaining[i], abs(span[i])*.08)
        delta = np.zeros(6)
        delta[i] = np.sign(span[i])*maximum
        start = goal+self.offset
        end = np.clip(start+delta,*rig.hand.bounds.T)
        scratch = mj.MjData(rig.model)
        scratch.qpos[:] = rig.data.qpos
        def blocked(data):
            return any(c.dist < -1e-5 and any(g in rig.hand_geoms for g in c.geom)
                       and not any(g in rig.allowed for g in c.geom) for c in data.contact)
        actual = rig.data.qpos[rig.qadr][rig.hand.drivers]
        if (np.any(actual<rig.hand.bounds[:,0]) or np.any(actual>rig.hand.bounds[:,1])
                or not all(fixed_closure_clear(rig,scratch,a,end,blocked,query_budget=[512]) for a in (actual,start))):
            reason = "SweepRejected"
        else:
            reason = None if endpoint_feasible(rig,scratch,end) else "EndpointLoadRejected"
            if reason is None and hasattr(self,"failed_channels") and support_margin(rig,scratch)["margin"]<.01:
                reason="EndpointMarginRejected"
        self.adjustments.append(dict(step=step,drive=i,requested=(end-start).tolist(),reason=reason))
        if reason:
            if hasattr(self,"failed_channels"):
                self.failed_channels.add(i)
                return
            self.enter("Abort",step,reason)
            return
        self.previous_offset = self.offset.copy()
        self.offset = end-goal
        self.change_step = step
        rates = np.max(1.5*abs(np.diff(closure.positions,axis=0))/np.diff(closure.times)[:,None]/.55,axis=0)
        self.change_duration = max(1,int(np.ceil(1500*abs(self.offset[i]-self.previous_offset[i])/rates[i])))
        self.reference = None
        self.streak = 0

    def command_offset(self, step):
        if not hasattr(self,"change_step"):
            return self.offset
        u=np.clip((step-self.change_step)/self.change_duration,0.,1.)
        return self.previous_offset+(self.offset-self.previous_offset)*u*u*(3-2*u)


def endpoint_feasible(rig,data,target):
    """Gravity wrench feasibility at the updated endpoint and current object pose."""
    m,hand = rig.model,rig.hand
    data.qpos[rig.qadr] = hand.expand(target)
    mj.mj_forward(m,data)
    mapping=np.zeros((11,6))
    mapping[hand.drivers]=np.eye(6)
    mapping[hand.passive]=mapping[hand.parents]*hand.ratios[:,None]
    rays,torques,digits=[],[],set()
    for c in data.contact:
        a,b=map(int,c.geom)
        if b in rig.hand_geoms:
            a,b,sign=b,a,-1
        else:
            sign=1
        if a not in rig.hand_geoms or b not in rig.allowed or finger_id(rig,a) is None:
            continue
        digits.add(finger_id(rig,a))
        n,t,v=c.frame.reshape(3,3)*sign
        jac=np.zeros((3,m.nv))
        mj.mj_jac(m,data,jac,None,c.pos,m.geom_bodyid[a])
        for tangent in (c.friction[0]*t,-c.friction[0]*t,c.friction[1]*v,-c.friction[1]*v):
            f=n+tangent if c.dim >= 3 else n
            rays.append(np.r_[f,np.cross(c.pos-data.subtree_com[rig.tool],f)])
            torques.append((jac[:,rig.qadr]@mapping).T@f)
    if len(digits)<2:
        return False
    bias=mapping.T@(data.qfrc_bias-data.qfrc_passive)[rig.qadr]
    loads=np.asarray(torques).T
    return linprog(np.ones(len(rays)),A_eq=np.asarray(rays).T,
                   b_eq=np.r_[-m.body_subtreemass[rig.tool]*m.opt.gravity,np.zeros(3)],
                   A_ub=np.vstack([loads,-loads]),b_ub=np.r_[4-bias,4+bias],method="highs").success


def support_margin(rig, data, *, capacity=None, spin=False, normal_loads=None):
    """Worst of 12 signed COM wrench directions, with no supporting surface."""
    m, hand = rig.model, rig.hand
    mapping = np.zeros((11,6))
    mapping[hand.drivers] = np.eye(6)
    mapping[hand.passive] = mapping[hand.parents]*hand.ratios[:,None]
    wrench, loads, caps, digits, coefficients = [], [], [], set(), []
    for number,c in enumerate(data.contact):
        a,b = map(int,c.geom)
        sign=1.
        if b in rig.hand_geoms:
            a,b,sign=b,a,-1.
        if a not in rig.hand_geoms or b not in rig.allowed or finger_id(rig,a) is None:
            continue
        measured=np.zeros(6)
        mj.mj_contactForce(m,data,number,measured)
        observed = measured[0] if normal_loads is None else normal_loads[number]
        measured_limit = 2*max(0., observed)
        limit = measured_limit if capacity is None else capacity
        if (measured_limit if capacity == np.inf else limit) < MIN_NORMAL_N:
            continue
        digits.add(finger_id(rig,a))
        caps.append(limit)
        n,t,v=sign*c.frame.reshape(3,3)
        jac = np.zeros((3, m.nv))
        angular = np.zeros_like(jac)
        mj.mj_jac(m, data, jac, angular, c.pos, m.geom_bodyid[a])
        mu_t, mu_v, mu_spin = c.friction[:3] if c.dim >= 3 else (0., 0., 0.)
        coefficients.append(min(mu_t, mu_v))
        directions = [(mu_t*t, 0.), (-mu_t*t, 0.), (mu_v*v, 0.), (-mu_v*v, 0.)]
        if spin:
            twist = mu_spin if c.dim >= 4 else 0.
            directions.extend([(np.zeros(3), twist), (np.zeros(3), -twist)])
        for tangent, twist in directions:
            force = n + tangent
            moment = twist*n
            wrench.append(np.r_[force, np.cross(c.pos-data.xipos[rig.tool], force)+moment])
            loads.append((jac[:,rig.qadr]@mapping).T@force + (angular[:,rig.qadr]@mapping).T@moment)
    if len(digits)<2:
        return dict(feasible=False,margin=0.,reason="InsufficientLoadedGeometry")
    w=np.asarray(wrench).T
    j=np.asarray(loads).T
    bias=mapping.T@(data.qfrc_bias-data.qfrc_passive)[rig.qadr]
    gravity=-m.body_mass[rig.tool]*m.opt.gravity
    desired=np.r_[gravity,np.zeros(3)]
    size=np.linalg.norm(gravity)*np.r_[np.ones(3),np.full(3,.02)]
    ray_count = 6 if spin else 4
    limit = np.r_[4-bias, 4+bias]
    inequalities = np.vstack([j, -j])
    if capacity != np.inf:
        limit = np.r_[limit, caps]
        inequalities = np.vstack([inequalities, np.repeat(np.eye(len(caps)), ray_count, axis=1)])
    inequalities=np.c_[inequalities,np.zeros(len(limit))]
    margins=[]
    base=linprog(np.ones(w.shape[1]),A_eq=w,b_eq=desired,A_ub=inequalities[:,:-1],b_ub=limit,method="highs")
    if not base.success:
        return dict(feasible=False,margin=0.,reason="GravityWrenchRejected")
    torques=j@base.x+bias
    rays=base.x.reshape(-1,ray_count)
    cone_margin=np.asarray(coefficients)*(rays.sum(axis=1)-np.hypot(rays[:,0]-rays[:,1],rays[:,2]-rays[:,3]))
    for direction in np.r_[np.diag(size),-np.diag(size)]:
        sol=linprog(np.r_[np.zeros(w.shape[1]),-1.],A_eq=np.c_[w,-direction],b_eq=desired,
                    A_ub=inequalities,b_ub=limit,method="highs")
        margins.append(float(sol.x[-1]) if sol.success else np.inf if sol.status == 3 else 0.)
    unbounded = [i for i, value in enumerate(margins) if np.isinf(value)]
    return dict(feasible=True, margin=min(margins) if len(unbounded) < len(margins) else 0.,
                directions=[value if np.isfinite(value) else None for value in margins],
                unbounded_directions=unbounded,
                wrench_rank=int(np.linalg.matrix_rank(w)),
                friction_margin_N=float(min(cone_margin)),drive_margin_Nm=float(min(4-abs(torques))),
                force_residual_N=float(np.linalg.norm((w@base.x-desired)[:3])),
                torque_residual_Nm=float(np.linalg.norm((w@base.x-desired)[3:])))


class ProgressiveExecution(ContactExecution):
    """Fixed palm closure followed by a measured 3 mm unloading probe."""
    def __init__(self, feedback):
        super().__init__("D" if feedback else "C")
        self.micro = None
        self.separated = None
        self.margin_log = []
        self.failed_channels = set()
        self.independent_steps = 0

    def observe_rig(self, step, obs, rig, support):
        if self.micro is None:
            super().observe(step,obs)
            if self.lift is not None:
                result=support_margin(rig,rig.data)
                self.margin_log.append(dict(step=step,**result))
                self.lift=None
                self.events.pop()
                self.phase="StableConfirm"
                if result["margin"]>=.01:
                    self.micro=step
                    self.enter("MicroLift",step)
                elif step>=1900:
                    self.enter("Abort",step,"NoSupportIndependentWrench")
                else:
                    self.streak=WINDOW-10
            return
        if obs is None or not np.isfinite(support) or obs.forbidden or obs.coupling>.020 or max(abs(obs.torque))>4.000001 or not all(
                np.isfinite(v).all() for v in vars(obs).values()):
            self.enter("Abort",step,"UnsafeProbe")
            return
        self.samples.append(np.r_[step,obs.loads,obs.gaps,obs.normals.ravel(),self.streak])
        loaded=np.count_nonzero(obs.loads>=MIN_NORMAL_N)>=2
        self.loss=0 if loaded else self.loss+1
        if self.loss>=WINDOW or np.linalg.norm(obs.relative-self.reference[0])>.005:
            self.enter("Abort",step,"ProbeContactOrSlip")
            return
        if self.lift is not None:
            if step>=self.lift+700:
                self.enter("Hold",step)
            return
        if support<=1e-4 and loaded:
            if self.separated is None:
                self.separated=step
                self.enter("SupportSeparation",step)
            self.independent_steps+=1
            if self.independent_steps>=2:
                self.enter("IndependentHold",step)
        else:
            self.independent_steps=0
        if step>=self.micro+200 and self.independent_steps>=100:
            result=support_margin(rig,rig.data)
            self.margin_log.append(dict(step=step,**result))
            if result["margin"]>=.01:
                self.lift=step
                self.enter("Lift",step)
                return
        if step>=self.micro+350:
            self.enter("Abort",step,"ProbeTimeout")

    def adjust(self, step, obs, rig, opening, goal, preload, closure):
        if self.micro is None:
            super().adjust(step,obs,rig,opening,goal,preload,closure)
