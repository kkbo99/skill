from multiprocessing import Pool
from .controller import battery_model, candidate, run, OUT
import json


def trial(args):
    low,target,h=args
    m=battery_model(shelf=h)
    rail=0.
    end=[]
    for i,d,c,o in run(m,candidate(2),'cell',target,low=low):
        if i>=4800:
            rail=max(rail,o['rail'])
            end.append((min(o['tips']),1000*d.qpos[23]-10-1000*h))
    return dict(low=low,target=target,shelf=h,rail=rail,reason=c.reason,
                final=end[-1][1],bilateral=min(e[0] for e in end[-1000:]))


if __name__=='__main__':
    jobs=[(l,t,h) for l,h in ((.006,.015),(.007,.016),(.008,.017),(.009,.018)) for t in (.659,.661,.663)]
    with Pool(4) as pool:
        rows=pool.map(trial,jobs)
    (OUT/'refine.json').write_text(json.dumps(rows,indent=2))
    print(rows)
