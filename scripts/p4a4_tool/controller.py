"""Simulation-only event controller. Motion depends on contact and encoder feedback."""
from xml.etree import ElementTree as ET
import numpy as np
import mujoco as mj
from scripts.p4a3_tool.grasp import ROOT, P, R, H, init, model, OPEN_DELTA, ramp, scene
from .search import BASE, OUT, json

def candidate(rank=0):
    return json.loads((OUT/'search.json').read_text())[rank]['x']


def battery_model(x=.116,y=0.,shelf=.013):
    # Rebuild A3 unaltered; the separate plinth supports only the free dummy.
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
    ET.SubElement(world,'geom',type='box',name='plinth',size=f'.017 .018 {shelf/2}',
                  pos=f'{x} 0 {shelf/2}',rgba='.36 .4 .43 1',solref='.002 1')
    cell=ET.SubElement(world,'body',name='dummy',pos=f'{x} {y} {shelf+.0101}')
    ET.SubElement(cell,'freejoint',name='cell_free')
    ET.SubElement(cell,'geom',name='cell',type='cylinder',size='.010 .0016',quat='1 1 0 0',
                  mass='.003',friction='.6 .001 .0001',rgba='.89 .63 .24 1',solref='.002 1')
    return mj.MjModel.from_xml_string(ET.tostring(xml.getroot(),encoding='unicode'))


def observe(m,d):
    links=set()
    grip=pad=rail=cell_support=0.
    tips=[0.,0.]
    forces=[]
    for j,c in enumerate(d.contact):
        wrench=np.zeros(6)
        mj.mj_contactForce(m,d,j,wrench)
        f=float(wrench[0])
        forces.append(f)
        if f<=1e-6:
            continue
        a,b=c.geom
        u,v=m.geom_bodyid[c.geom]
        if u>v:
            a,b,u,v=b,a,v,u
        if 0<u<13 and 14<=v<=16:
            if m.geom(b).name=='grip':
                grip+=f
                if f>.001:
                    links.add(int(u))
            if u==10 and m.geom(b).name=='left_pad':
                pad+=f
        if u in (0,13) and 14<=v<=16:
            rail+=f
        if v==17:
            if u==0:
                cell_support+=f
            if m.geom(a).name in ('left_tip','right_tip'):
                tips[int(m.geom(a).name=='right_tip')]+=f
    return dict(links=len(links),thumb=4 in links,grip=grip,pad=pad,rail=rail,tips=tips,
                cell_support=cell_support,forces=forces,wrist=d.qpos[0],
                track=np.max(abs(d.qpos[m.actuator_trnid[:6,0]]-d.ctrl[:6])))


class Controller:
    def __init__(self,m,x,mode,target=.655):
        self.mode=mode
        self.feedback=True
        self.events=[('settle',0)]
        self.goal=H.expand(np.array(x[3:]))[m.actuator_trnid[:6,0]-1]
        self.start=H.expand(np.array(x[3:])-OPEN_DELTA)[m.actuator_trnid[:6,0]-1]
        self.target=target
        self.cycle=self.streak=self.loss=0
        self.reason=''
        self.ring=x[7]

    @property
    def state(self):
        return self.events[-1][0]

    def go(self,state,i):
        self.events.append((state,i))
        self.streak=0

    def step(self,i,o,d):
        s=self.state
        t=i-self.events[-1][1]
        ready=o['thumb'] and o['links']>=2 and o['grip']>.05
        if s not in ('settle','approach','close','abort','end'):
            self.loss=0 if ready else self.loss+1
            if self.loss>=5:
                self.reason='grip_lost'
                self.go('abort',i)
                return
        if s=='settle':
            if t>=100 and o['track']<.001 and o['rail']>.05:
                self.go('approach',i)
        elif s=='approach':
            d.ctrl[6]=.06*(1-ramp(t,0,400))
            if o['grip']>.001:
                self.reason='early_contact'
                self.go('abort',i)
            elif t>=450 and abs(o['wrist'])<.00015:
                self.go('close',i)
        elif s=='close':
            if self.mode!='open':
                d.ctrl[:6]=self.start+(self.goal-self.start)*ramp(t,0,450)
            self.streak=self.streak+1 if ready and o['track']<.002 else 0
            if t>=550 and self.streak>=20:
                self.go('lift',i)
            elif t>=900:
                self.reason='no_grip'
                self.go('abort',i)
        elif s=='lift':
            d.ctrl[6]=.06*ramp(t,0,550)
            if t>=600 and o['rail']==0 and abs(o['wrist']-.06)<.0001:
                self.go('hold',i)
        elif s=='hold':
            if t>=3100 and ready and o['rail']==0:
                self.go('lower' if self.mode=='cell' else 'press',i)
        elif s=='lower':
            d.ctrl[6]=.06-(.06-self.low)*ramp(t,0,550)
            if t>=630 and abs(o['wrist']-self.low)<.00015:
                self.go('press',i)
        elif s=='press':
            self.ring=self.goal[4]+(self.target-self.goal[4])*ramp(t,0,200)
            d.ctrl[4]=self.ring
            self.streak=self.streak+1 if o['pad']>.04 else 0
            if t>=200 and self.streak>=5:
                self.go('loaded',i)
            elif t>=350:
                self.reason='no_pad_contact'
                self.go('abort',i)
        elif s=='loaded':
            if self.mode=='cell':
                self.streak=self.streak+1 if min(o['tips'])>.001 else 0
                if t>=80 and self.streak>=20:
                    self.go('carry',i)
                elif t>=350:
                    self.reason='no_bilateral_pinch'
                    self.go('abort',i)
            elif t>=90:
                self.go('unload',i)
        elif s=='unload':
            d.ctrl[4]=self.ring+(self.goal[4]-self.ring)*ramp(t,0,200)
            self.streak=self.streak+1 if o['pad']<.001 else 0
            if t>=260 and self.streak>=20:
                self.cycle+=1
                self.go('finish' if self.cycle>=5 else 'press',i)
        elif s=='carry' or (s=='finish' and self.mode=='cell'):
            if self.mode=='cell' and self.feedback and t>=60:
                error=.09-min(o['tips'])
                self.ring=np.clip(self.ring+np.clip(error,-.08,.08)*.00018,self.target-.002,self.target+.009)
                d.ctrl[4]=self.ring
            if s=='carry':
                d.ctrl[6]=self.low+.045*ramp(t,0,550)
            if s=='carry' and t>=1200:
                self.go('finish',i)
            if s=='finish' and t>=500:
                self.go('end',i)
        elif s in ('abort','finish') and t>=500:
            self.go('end',i)
        if t>3600 and self.state==s:
            self.reason='timeout_'+s
            self.go('abort',i)


def run(m,x,mode='normal',target=.655,feedback=True,low=.004):
    d=init(m,x)
    ctrl=Controller(m,x,mode,target)
    ctrl.feedback=feedback
    ctrl.low=low
    for i in range(13001):
        obs=observe(m,d)
        ctrl.step(i,obs,d)
        yield i,d,ctrl,obs
        if ctrl.state=='end':
            return
        mj.mj_step(m,d)
        mj.mj_forward(m,d)
    raise RuntimeError('time budget exceeded')


if __name__=='__main__':
    for mode in ('normal','cell'):
        m=battery_model() if mode=='cell' else model()
        for i,d,c,o in run(m,candidate(),mode,.66 if mode=='cell' else .655):
            if i==c.events[-1][1] or mode=='cell' and i>=5400 and i%100==0:
                print(i,c.state,c.reason,round(1000*np.linalg.norm(d.site('left_inner').xpos-d.site('right_inner').xpos),2),
                      round(o['pad'],3),np.round(o['tips'],3),np.round(d.qpos[21:24]*1000,2))
