"""O6 free-object grasp. World Z up. All lengths in metres."""
from pathlib import Path
import os
from xml.etree import ElementTree as ET
import mujoco as mj
import numpy as np
from dexdemo.simulation.o6_grasp import O6Grasp, ROOT

OLD = Path('docs/evidence/p4r/a')
OUT = Path(os.environ.get('P4A2_OUT','docs/evidence/p4a2'))
RADIUS = .017
HALF = .070
DT = 1/480


def model(x, dx=0., dy=0., yaw=0.):
    xml = ET.parse(ROOT/'o6_right.xml')
    xml.find('compiler').set('assetdir', str(ROOT))
    world = xml.find('worldbody')
    palm = world.find('body')
    palm.set('pos', f'{-x[8]} {-x[7]} {RADIUS+x[6]}')
    palm.set('quat','1 0 1 0')
    ET.SubElement(palm,'joint',name='vertical',type='slide',axis='-1 0 0',armature='.25')
    ET.SubElement(xml.find('actuator'),'position',joint='vertical',name='wrist',kp='12000',kv='200')
    ET.SubElement(world,'geom',name='table',type='plane',size='2 2 .015',pos='0 0 -.09',
                  rgba='.26 .34 .4 1',friction='.8 .005 .0001')
    for side in (-1,1):
        ET.SubElement(world,'geom',name=f'rail{side}',type='box',size='.28 .004 .045',
                      pos=f'0 {side*.063} -.045',rgba='.32 .54 .58 1',solref='.004 1')
    obj = ET.SubElement(world,'body',name='sample',pos=f'{dx} {dy} {RADIUS+.0002}',euler=f'0 0 {yaw}')
    ET.SubElement(obj,'freejoint')
    ET.SubElement(obj,'geom',name='probe',type='capsule',size=f'{RADIUS} {HALF}',
                  quat='1 1 0 0',mass='.06',solref='.004 1',rgba='.95 .45 .07 1',friction='.8 .005 .0001')
    return mj.MjModel.from_xml_string(ET.tostring(xml.getroot(),encoding='unicode'))


def ramp(t,start,duration):
    v = min(1.,max(0.,(t-start)/duration))
    return v*v*(3-2*v)


def run(h, trial, mode='normal', dx=0.,dy=0.,yaw=0.,opening=.25,offset=0.,extra=.0,thumb=1.):
    x = trial['x']
    m = model(x,dx,dy,yaw)
    d = mj.MjData(m)
    if (m.nq != 19 or m.neq != 5 or m.nu != 7 or m.joint('vertical').id != 0
            or not np.all(m.eq_type == mj.mjtEq.mjEQ_JOINT)
            or m.jnt_type[-1] != mj.mjtJoint.mjJNT_FREE
            or m.body_gravcomp[m.body('sample').id] or m.opt.timestep != DT
            or not np.array_equal(m.opt.gravity,[0,0,-9.81])):
        raise ValueError('unexpected joint, gravity or timing model')
    q = np.array(x[:6])
    start = q.copy()
    start[1] *= thumb
    start[0] = 0.
    start[2:] *= opening
    goal = np.clip(q + (trial['squeeze']+extra)*np.array([1,0,1,1,1,1]),*h.bounds.T)
    d.qpos[0] = .105
    d.qpos[1:12] = h.expand(start)
    mj.mj_forward(m,d)
    d.ctrl[:6] = d.qpos[m.actuator_trnid[:6,0]]
    d.ctrl[6] = d.qpos[0]
    yield m,d
    for i in range(6*480):
        t = i*DT
        lift = ramp(t,1.5,.65)
        release = ramp(t,2.6 if mode=='early' else 5.25,.35)
        close = 0 if mode=='open' else ramp(t,.85,.55)*(1-release)
        d.ctrl[6] = .105+(offset-.105)*ramp(t,.1,.7)+.065*lift
        d.ctrl[:6] = h.expand(start+(goal-start)*close)[m.actuator_trnid[:6,0]-1]
        mj.mj_step(m,d)
        mj.mj_forward(m,d)
        yield m,d
