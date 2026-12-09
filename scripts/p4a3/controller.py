"""Offline event controller. Measurements exclude the object free joint."""
import json
import numpy as np
import mujoco as mj
from scripts.p4a2.experiment import model, RADIUS, DT, ramp
from .freeze import ROOT, BASE

HZ = 480


def retrieve(h,pose):
    x,y,angle = pose
    c,s = np.cos(angle),np.sin(angle)
    rotation = np.array([[c,-s],[s,c]])
    library = json.loads((ROOT/'library.json').read_text())
    reference = json.loads((BASE/'control.json').read_text())['source']
    options = []
    for row in library:
        if not row['accepted']:
            continue
        u = np.array(row['x'][:6])
        xyz = np.r_[np.array([x,y])-rotation@np.array([row['x'][8]+.004,row['x'][7]]),
                    RADIUS+row['x'][6]]
        # Project the upstream wrench into the six independent coordinates.
        torque = sum(np.array(contact['jac']).T@np.array(wrench[:3])
                     for contact,wrench in zip(row['contacts'],row['wrench']))
        gain = h.m.actuator_gainprm[[list(h.m.actuator_trnid[:,0]).index(j)
                                      for j in h.drivers],0]
        target = u + (row['squeeze']+.085)*np.array([1,0,1,1,1,1])+torque/gain
        target = np.clip(target,*h.bounds.T)
        distance = np.linalg.norm(xyz-[-reference['x'][8],0,RADIUS+reference['x'][6]])
        effort = np.linalg.norm(target-u)
        options.append(dict(index=row['index'],palm=xyz.tolist(),yaw=angle,
                            goal=target.tolist(),cost=float(distance+.01*effort)))
    return sorted(options,key=lambda r:r['cost'])


def setup(h,params,plan):
    original = json.loads((BASE/'control.json').read_text())['source']['x']
    m = model(original,params['dx'],params['dy'],params['yaw'])
    palm = m.body('rh_hand_base_link').id
    m.body_pos[palm] = plan['palm']
    half = plan['yaw']/2
    mj.mju_mulQuat(m.body_quat[palm],np.array([np.cos(half),0.,0.,np.sin(half)]),
                   m.body_quat[palm].copy())
    d = mj.MjData(m)
    mj.mj_setConst(m,d)
    mj.mj_resetData(m,d)
    start = np.array(original[:6])
    start[0] = 0
    start[2:] *= params['opening']
    d.qpos[0] = .105
    d.qpos[1:12] = h.expand(start)
    d.ctrl[:] = d.qpos[m.actuator_trnid[:,0]]
    mj.mj_forward(m,d)
    return m,d,start


def sense(m,d,h,probe,palm):
    contacts = []
    depth = support = 0.
    forbidden = False
    for i,c in enumerate(d.contact):
        depth = max(depth,-c.dist)
        if probe not in c.geom:
            forbidden = True
            continue
        f = np.zeros(6)
        mj.mj_contactForce(m,d,i,f)
        sign = 1 if c.geom2==probe else -1
        body = int(m.geom_bodyid[c.geom1 if sign==1 else c.geom2])
        if body==0:
            support += f[0]
        elif f[0]>1e-5:
            contacts.append([body,*c.pos,*(sign*c.frame[:3]),f[0]])
    rot = d.xmat[palm].reshape(3,3)
    # On a cylinder, p+r*n lies on the centerline. Local Y is the long axis.
    radial = None
    if contacts:
        points = np.asarray(contacts)
        centers = points[:,1:4]+RADIUS*points[:,4:7]
        radial = ((centers.mean(axis=0)-d.xpos[palm])@rot)[[0,2]]
    q = d.qpos[1:12]
    coupling = float(np.max(abs(q[h.passive]-q[h.parents]*h.ratios)))
    obs = dict(links=len({c[0] for c in contacts}),force=sum(c[-1] for c in contacts),
               wrist=d.qpos[0],radial=radial,coupling=coupling,
               tracking=float(abs(d.ctrl[:6]-d.qpos[m.actuator_trnid[:6,0]]).max()))
    return obs,contacts,depth,support,forbidden


class Controller:
    def __init__(self,start,goal,mode):
        self.start = start
        self.goal = np.asarray(goal)
        self.mode = mode
        self.events = {'settle':0}
        self.state = 'settle'
        self.streak = 0
        self.progress = 0.
        self.reference = None
        self.reason = ''
        self.wrist = .105
        self.command = start.copy()

    def transition(self,state,i):
        self.events[state] = i
        self.state = state
        self.streak = 0
        self.previous = self.command.copy()

    def update(self,i,obs):
        elapsed = (i-self.events[self.state])*DT
        if self.state=='settle':
            if elapsed>=.1 and obs['tracking']<.001:
                self.transition('approach',i)
        elif self.state=='approach':
            self.wrist = .105*(1-ramp(elapsed,0,.7))
            if obs['force']>1e-5:
                self.reason='early_contact'
                self.transition('abort',i)
            elif abs(obs['wrist']) < .00015 and self.wrist==0:
                self.transition('close',i)
        elif self.state=='close':
            if self.mode=='open':
                self.transition('lift',i)
            else:
                # Limit normalized joint rate, slow on near-boundary linkage error.
                scale = min(1.,.014/max(.00001,obs['coupling']))
                peak = np.max(abs(self.goal-self.start))
                self.progress = min(1.,self.progress+DT*scale/max(.55,peak))
                self.command = self.start+(self.goal-self.start)*ramp(self.progress,0,1)
                ready = (obs['links']>=2 and obs['force']>.05 and obs['tracking']<.002
                         and obs['coupling']<.02 and self.progress>=1.)
                self.streak = self.streak+1 if ready else 0
                if self.streak>=8:
                    self.reference = obs['radial']
                    self.transition('lift',i)
                elif elapsed>1.8:
                    self.reason='no_stable_contacts'
                    self.transition('abort',i)
        elif self.state in ('lift','hold'):
            if self.mode!='open':
                lost = (obs['radial'] is None or obs['force']<=1e-5 or
                        np.linalg.norm(obs['radial']-self.reference)>.005 or
                        obs['coupling']>.02 or obs['tracking']>.01)
                self.streak = self.streak+1 if lost else 0
                if self.streak>=5:
                    self.reason='grip_lost'
                    self.transition('abort',i)
                    return
            if self.state=='lift':
                self.wrist = .065*ramp(elapsed,0,.65)
                if self.wrist==.065 and abs(obs['wrist']-.065)<.0001:
                    self.transition('hold',i)
            elif elapsed>=(.4 if self.mode=='early' else 3.05):
                self.transition('release',i)
        elif self.state in ('release','abort'):
            self.command = self.previous+(self.start-self.previous)*ramp(elapsed,0,.35)
            if elapsed>=.75 and obs['force']<=1e-5 and obs['tracking']<.002:
                self.transition('end',i)
