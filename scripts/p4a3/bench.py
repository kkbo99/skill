"""Event-aligned scoring. The evaluator alone reads the free-body trajectory."""
import json
import cv2
import numpy as np
import mujoco as mj
from .controller import Controller, retrieve, setup, sense, HZ
from .freeze import ROOT
from .camera import estimate
from scripts.p4a2.experiment import RADIUS,HALF,O6Grasp


def observation(name,source,params):
    if source=='rgb':
        rgb = cv2.cvtColor(cv2.imread(str(ROOT/'rgb'/f'{name}.png')),cv2.COLOR_BGR2RGB)
        return estimate(rgb)
    if source=='truth':
        return [params['dx'],params['dy'],params['yaw']]
    raise ValueError(source)


def simulate(h,params,plan,video=None):
    m,d,start = setup(h,params,plan)
    ctrl = Controller(start,plan['goal'],params.get('mode','normal'))
    palm = m.body('rh_hand_base_link').id
    probe = m.geom('probe').id
    gap = min(mj.mj_geomDistance(m,d,j,probe,.5,None) for j in range(m.ngeom)
              if m.geom_contype[j] and m.geom_bodyid[j] and j!=probe)
    frames = []
    forces = []
    for i in range(8*HZ):
        obs,contacts,depth,support,forbidden = sense(m,d,h,probe,palm)
        relative = d.xmat[palm].reshape(3,3).T@(d.geom_xpos[probe]-d.xpos[palm])
        height = d.geom_xpos[probe,2]-RADIUS-HALF*abs(d.geom_xmat[probe,8])
        forces.extend([[i,*c] for c in contacts])
        frames.append(dict(time=d.time,qpos=d.qpos.copy(),ctrl=d.ctrl.copy(),palm=d.xpos[palm].copy(),
                           relative=relative,height=height,depth=depth,support=support,
                           forbidden=forbidden,warnings=int(d.warning.number.sum()),
                           radial=obs['radial'] if contacts else np.zeros(2),
                           **{k:v for k,v in obs.items() if k!='radial'}))
        ctrl.update(i,obs)
        if video and i%16==0:
            video(m,d,ctrl.state,height,obs['force'])
        if ctrl.state=='end':
            break
        d.ctrl[:6] = h.expand(ctrl.command)[m.actuator_trnid[:6,0]-1]
        d.ctrl[6] = ctrl.wrist
        mj.mj_step(m,d)
        mj.mj_forward(m,d)
    a = {k:np.array([r[k] for r in frames]) for k in frames[0]}
    a.update(contacts=np.array(forces),gap=np.array(gap))
    return a,ctrl.events,ctrl.reason


def evaluate(a,e):
    n = len(a['time'])
    if any(not np.isfinite(x).all() for x in a.values()) or not np.allclose(
            a['time'],np.arange(n)/HZ,atol=1e-9,rtol=0):
        raise ValueError('invalid trace')
    close = e.get('close',n-1)
    lift = e.get('lift',n-1)
    hold = e.get('hold',n-1)
    release = e.get('release',e.get('abort',n-1))
    complete = all(k in e for k in ('close','lift','hold','release','end'))
    hand = a['force']>1e-5
    support = a['support']>1e-5
    slip = np.linalg.norm(a['relative']-a['relative'][lift],axis=1)
    pre = slice(0,release+1)
    window = slice(hold,release+1)
    gates = dict(sequence=complete,separated=a['gap']>.02 and not hand[:49].any(),
                 supported=support[48:240].all() and support[close],
                 approach=a['palm'][0,2]-a['palm'][close,2]>.08 and not hand[:close].any(),
                 closed='lift' in e and a['links'][lift]>=2 and hand[lift],
                 lift=a['palm'][hold,2]-a['palm'][lift,2]>=.02,
                 duration=release-hold>=3*HZ,clearance=complete and a['height'][window].min()>=.02,
                 load=complete and hand[window].all() and not support[window].any(),
                 slip=complete and slip[lift:release+1].max()<=.005,
                 release=complete and not hand[-48:].any() and a['height'][-48:].max()<.005
                         and support[-48:].any() and a['height'][release]-a['height'][-1]>=.02,
                 contact_quality=a['depth'][pre].max()<=.002 and not a['forbidden'].any(),
                 coupling=a['coupling'][pre].max()<=.020,stable=not a['warnings'].any())
    return dict(success=all(gates.values()),failed=[k for k,v in gates.items() if not v],
                height_mm=float(a['height'][window].min()*1000) if complete else None,
                slip_mm=float(slip[lift:release+1].max()*1000) if complete else None,
                coupling=float(a['coupling'][pre].max()),depth_mm=float(a['depth'][pre].max()*1000))
