"""O6 approach and grasp simulation. The tool free joint only evolves via mj_step."""
from pathlib import Path
from xml.etree import ElementTree as ET
import numpy as np
import mujoco as mj
from dexdemo.simulation.o6_grasp import O6Grasp, ROOT
from dexdemo.simulation.tweezers import load, scene, ROLES

OUT=Path("docs/evidence/p4a3_tool")
H=O6Grasp()
P=load()
Z=P["stand_height_m"]+P["height_m"]/2
# Align the hand's approach axis with -Z and closure axis with tool Y.
def tool_rotation():
    fixture = mj.MjModel.from_xml_string(scene(P))
    data = mj.MjData(fixture)
    mj.mj_forward(fixture, data)
    down = -data.geom("rear").xmat.reshape(3,3)[:,2]
    tip = (data.geom("left_tip").xpos + data.geom("right_tip").xpos)/2
    backward = data.geom("grip").xpos - tip
    backward -= down * np.dot(down,backward)
    backward /= np.linalg.norm(backward)
    return np.column_stack([down,backward,np.cross(down,backward)])


R=tool_rotation()
OPEN_DELTA=np.array([.007,0,.035,.035,0,0])

def model():
    xml=ET.parse(ROOT/'o6_right.xml')
    xml.find('compiler').set('assetdir',str(ROOT))
    xml.find('option').set('timestep','0.001')
    world=xml.find('worldbody')
    palm=world.find('body')
    quat=np.empty(4)
    mj.mju_mat2Quat(quat,R.flatten())
    palm.set('quat',' '.join(map(str,quat)))
    ET.SubElement(palm,'joint',name='vertical',type='slide',axis='-1 0 0',armature='.25')
    ET.SubElement(xml.find('actuator'),'position',joint='vertical',name='wrist',kp='12000',kv='200')
    world.extend(ET.fromstring(scene(P)).find('worldbody'))
    m=mj.MjModel.from_xml_string(ET.tostring(xml.getroot(),encoding='unicode'))
    assert m.nu==7 and m.neq==5 and m.nq==21 and m.joint("tool_free").id==12
    assert m.actuator(4).name=="rh_ring_mcp_pitch_drive"
    return m

def ramp(t,a,b):
    x=min(max((t-a)/(b-a),0),1)
    return x*x*(3-2*x)

def init(m,x):
    m.body_pos[1]=np.array([x[0],-x[1],x[2]])*.001+[0,0,Z]
    d=mj.MjData(m)
    q=np.array(x[3:9])
    start=q-OPEN_DELTA
    d.qpos[0]=.06
    d.qpos[1:12]=H.expand(start)
    d.ctrl[:6]=d.qpos[m.actuator_trnid[:6,0]]
    d.ctrl[6]=.06
    mj.mj_forward(m,d)
    return d

def run(m,x,end=1700,interval=100,mode='normal',pulse=.0):
    d=init(m,x)
    q=np.array(x[3:9])
    start=q-OPEN_DELTA
    start=H.expand(start)[m.actuator_trnid[:6,0]-1]
    goal=H.expand(q)[m.actuator_trnid[:6,0]-1]
    yield 0,d
    for i in range(end):
        c=0 if mode=='open' else ramp(i,550,1000)
        d.ctrl[:6]=start+(goal-start)*c
        d.ctrl[4]+=pulse*(ramp(i,4800,5100)-ramp(i,5400,5700))
        d.ctrl[6]=.06*(1-ramp(i,100,500)+ramp(i,1100,1650))
        mj.mj_step(m,d)
        if (i+1)%interval==0:
            mj.mj_forward(m,d)
            yield i+1,d

def info(m,d):
    cts=[]
    for k,c in enumerate(d.contact):
        f=np.zeros(6)
        mj.mj_contactForce(m,d,k,f)
        if f[0]>1e-5:
            cts.append([*[m.geom(g).name or m.body(m.geom_bodyid[g]).name for g in c.geom],round(f[0],3),round(c.dist*1000,3)])
    return cts
