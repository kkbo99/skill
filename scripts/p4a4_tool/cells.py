from multiprocessing import Pool
from .controller import battery_model, candidate, run, OUT
import json
import numpy as np


def trial(args):
    x,y,target,shelf,rank=args
    m=battery_model(x,y,shelf)
    z=[]
    forces=[]
    rail=[]
    grip=[]
    for i,d,c,o in run(m,candidate(rank),'cell',target):
        if i>=5750:
            z.append(float(1000*d.qpos[23]-1000*shelf-10))
            forces.append(min(o['tips']))
            rail.append(float(o['rail']))
            grip.append(o['links'])
    return dict(rank=rank,x=x,y=y,shelf=shelf,target=target,reason=c.reason,peak_mm=max(z),end_mm=z[-1],
                min_bilateral_N=min(forces[-500:]),min_links=min(grip),max_rail_N=max(rail))


if __name__=='__main__':
    jobs=[(x,y,v,h,r) for x in (.116,.119) for y in (0.,.001) for v in (.657,.659,.661) for h in (.013,.016) for r in (0,1,2)]
    with Pool(5) as pool:
        rows=pool.map(trial,jobs,chunksize=1)
    (OUT/'cells.json').write_text(json.dumps(rows,indent=2))
    print(sorted(rows,key=lambda r:-r['end_mm'])[:5])
