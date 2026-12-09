"""Fixed O6 benchmark, no per-case replanning or best-of-N selection."""
import csv
import hashlib
import json
from itertools import product
import numpy as np
from .experiment import OLD, OUT, O6Grasp
from .record import record
from .evaluate import evaluate


def controls():
    files = ['trials.json','scores.json','replay.json','best.json']
    hashes = {f:hashlib.sha256((OLD/f).read_bytes()).hexdigest() for f in files}
    trials,scores,replay,best = [json.loads((OLD/f).read_text()) for f in files]
    accepted = [s['index'] for s in scores['rows'] if s['accepted']]
    if (scores['trials_sha256'] != hashes['trials.json'] or
            accepted != [r['index'] for r in replay if r['held']] or len(set(accepted))!=11):
        raise ValueError('historical control set mismatch')
    selected = min(replay,key=lambda r:r['max_shift_m'])['index']
    if selected != best['index'] or selected not in accepted:
        raise ValueError('control selection mismatch')
    info = dict(sha256=hashes,indices=accepted,selected=selected,source=trials[selected])
    (OUT/'control.json').write_text(json.dumps(info,indent=2))
    return trials[selected]


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    h = O6Grasp()
    trial = controls()
    results = []
    def sample(group,name,**params):
        entry = record(h,trial,name,params)
        print(group,name,entry['success'],entry['failed'],flush=True)
        results.append(dict(group=group,**entry))
        return entry

    fixed = dict(dx=.004,dy=0.,yaw=0.,opening=.25,extra=.085,offset=0.)
    first = sample('baseline','normal',mode='normal',**fixed)
    for mode in ['open','early']:
        sample('negative',mode,mode=mode,**fixed)
    # Replay the nominal geometry calibration grid, including rejected settings.
    for j,(offset,extra) in enumerate(product([0.,.003,.006],[.025,.045,.065,.085,.105])):
        sample('calibration',f'grid{j:02}',**{**fixed,'offset':offset,'extra':extra})
    if first['success']:
        for j,(delta,angle,opening) in enumerate(product([-.004,0.,.004],[-6,0,6],[.15,.4])):
            sample('variation',f'v{j:02}',**{**fixed,'dx':fixed['dx']+delta,'dy':delta/2,
                                            'yaw':float(np.deg2rad(angle)),'opening':opening})
    for row in results:
        with np.load(OUT/(row['name']+'.npz'),allow_pickle=False) as a:
            assert evaluate(a)['failed']==row['failed']
    (OUT/'results.json').write_text(json.dumps(results,indent=2,allow_nan=False))
    with (OUT/'results.csv').open('w',newline='') as f:
        rows = [{**{k:v for k,v in r.items() if k!='params'},**r['params']} for r in results]
        writer = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    for group in ['baseline','negative','calibration','variation']:
        subset = [r for r in results if r['group']==group]
        print(group,sum(r['success'] for r in subset),len(subset))
    if not first['success'] or any(r['success'] for r in results if r['group']=='negative'):
        raise RuntimeError('baseline or negative control failed')


if __name__=='__main__':
    main()
