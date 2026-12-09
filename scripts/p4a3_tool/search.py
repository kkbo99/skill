from .grasp import *
import json
from multiprocessing import Pool

def worker():
    global m
    m=model()

def evaluate(x):
    env=False
    early=False
    ref=None
    angles=[]
    slides=[]
    for i,d in run(m,x,4800,20):
        for c in d.contact:
            pair=m.geom_bodyid[c.geom]
            if not any(0<a<13 for a in pair):
                continue
            if min(pair)==0 or max(pair)<=13:
                env=True
            if i<=540:
                early=True
        if i==1100:
            ref=d.qpos[12:19].copy()
            ref[2]-=d.qpos[0]
        if i>=1100:
            angles.append(114.59156*np.arccos(min(1,abs(ref[3:]@d.qpos[15:19]))))
            slides.append(1000*np.linalg.norm(d.qpos[12:15]-[0,0,d.qpos[0]]-ref[:3]))
        if early or env or (i>=1700 and d.qpos[14]<.06):
            break
    score=1e3 if env or early else max(angles)+2*max(slides)
    return dict(x=x,score=float(score),env=env,early=early,end=i,z=float(d.qpos[14]))

if __name__=='__main__':
    rng=np.random.default_rng(42)
    seeds=[]
    for _ in range(200):
        shift=rng.uniform(-1,1)
        seeds.append([rng.uniform(31,39),117.5+shift,rng.uniform(55,59),.408+shift*.017+rng.uniform(-.004,.004),rng.uniform(.98,1.32),.65-shift*.012+rng.uniform(-.004,.004),.70-shift*.012+rng.uniform(-.004,.004),rng.uniform(.15,.5),rng.uniform(.14,.36)])
    with Pool(5,initializer=worker) as pool:
        rows=pool.map(evaluate,seeds,chunksize=2)
    rows.sort(key=lambda r:r['score'])
    print(rows[:6])
    (OUT/'search.json').write_text(json.dumps(rows,indent=2))
