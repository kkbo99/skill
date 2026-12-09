"""Retain failed tests for contacts outside tip geometry."""
from multiprocessing import Pool
from .controller import battery_model, candidate, run, OUT
import json


def trial(args):
    x,target=args
    m=battery_model(x=x,shelf=.015)
    outside=0.
    end=[]
    for i,d,c,o in run(m,candidate(2),'cell',target,low=.006):
        if i>=4800:
            for j,contact in enumerate(d.contact):
                if 17 in m.geom_bodyid[contact.geom] and any(m.geom(int(g)).name.endswith('_pad') for g in contact.geom):
                    outside=max(outside,o['forces'][j])
            end.append((min(o['tips']),1000*d.qpos[23]-25))
    return dict(x=x,target=target,off_tip=outside,reason=c.reason,
                final=end[-1][1],bilateral=min(e[0] for e in end[-1001:]))


if __name__=='__main__':
    jobs=[(x,t) for x in (.118,.119,.120,.121,.122,.123,.124) for t in (.659,.661,.663)]
    with Pool(4) as pool:
        rows=pool.map(trial,jobs)
    (OUT/'tip_search.json').write_text(json.dumps(rows,indent=2))
    print([r for r in rows if r['bilateral']>0 and r['off_tip']==0])
