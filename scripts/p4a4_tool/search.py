"""Local O6 search. Cloned model per worker, fresh dynamics per trial."""
import json
from pathlib import Path
from multiprocessing import Pool
import numpy as np
import mujoco as mj
from scripts.p4a3_tool.grasp import model, init, H, OPEN_DELTA, ramp, R

OUT = Path("docs/evidence/p4a4_tool")
SOURCE = Path("docs/evidence/p4a3_tool/results.json")
BASE = json.loads(SOURCE.read_text())[0]['x']


def setup():
    global m
    m=model()


def sample(x):
    d=init(m,x)
    q=np.array(x[3:])
    start=H.expand(q-OPEN_DELTA)[m.actuator_trnid[:6,0]-1]
    goal=H.expand(q)[m.actuator_trnid[:6,0]-1]
    early=False
    for i in range(1100):
        d.ctrl[6]=.06*(1-ramp(i,100,500))
        d.ctrl[:6]=start+(goal-start)*ramp(i,550,1000)
        mj.mj_step(m,d)
        if i%10==0 and i>=350:
            for c in d.contact:
                a,b=sorted(m.geom_bodyid[c.geom])
                if (0<a<=12 and (i<=550 or b<=13)) or (a==0 and b<=12):
                    early=True
        if early:
            return dict(x=x,reason='forbidden_or_early',cost=999.)
    ref=d.qpos[12:19].copy()
    ref[2]-=d.qpos[0]
    for i in range(550):
        d.ctrl[6]=.06*ramp(i,0,550)
        mj.mj_step(m,d)
    xyz=[]
    angles=[]
    shifts=[]
    grip=[]
    gaps=[]
    for j in range(17):
        mj.mj_step(m,d,nstep=200)
        if d.qpos[14]<.065:
            break
        xyz.append(500*(d.site('left_inner').xpos+d.site('right_inner').xpos))
    if len(xyz)==17:
        for j in range(5):
            g=20
            for k in range(550):
                d.ctrl[4]=x[7]+(.655-x[7])*(ramp(k,0,200)-ramp(k,290,490))
                mj.mj_step(m,d)
                if k%20==0:
                    g=min(g,1000*np.linalg.norm(d.site('left_inner').xpos-d.site('right_inner').xpos))
            gaps.append(float(g))
            xyz.append(500*(d.site('left_inner').xpos+d.site('right_inner').xpos))
            shifts.append(1000*np.linalg.norm(d.qpos[12:15]-[0,0,d.qpos[0]]-ref[:3]))
            angles.append(114.59156*np.arccos(min(1,abs(ref[3:]@d.qpos[15:19]))))
            if d.qpos[14]<.065:
                break
    if len(gaps)<5:
        return dict(x=x,reason='drop',cost=998.,gaps=gaps)
    drift=np.max(np.linalg.norm(np.array(xyz)-xyz[0],axis=1))
    cost=drift+max(angles)+3*max(shifts)+sum(abs(g-4) for g in gaps)
    return dict(x=x,reason='screened',cost=float(cost),gaps=gaps,drift=float(drift),
                angle=float(max(angles)),shift=float(max(shifts)))


if __name__=='__main__':
    rng=np.random.default_rng(44)
    seeds=[BASE]+[(np.array(BASE)+rng.uniform(-1,1,9)*[1.6,.45,.65,.003,.047,.004,.004,.08,.05]).tolist() for _ in range(159)]
    with Pool(5,initializer=setup) as pool:
        rows=pool.map(sample,seeds,chunksize=1)
    rows.sort(key=lambda r:r['cost'])
    (OUT/'search.json').write_text(json.dumps(rows,indent=2))
    print(rows[:3])
