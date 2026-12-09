"""Paired comparison against frozen traces and fresh A2 runs on new poses."""
import json
import csv
import os
from pathlib import Path
import numpy as np
from scripts.p4a2 import record as baseline
from .freeze import ROOT,BASE
from .bench import simulate,evaluate,observation,retrieve,O6Grasp

OUT = Path(os.getenv('A3_OUT',ROOT/'runs'))


def save(name,a):
    target = OUT/f'{name}.npz'
    temp = target.with_suffix('.tmp.npz')
    np.savez(temp,**a)
    with np.load(temp,allow_pickle=False) as loaded:
        if not all(np.array_equal(loaded[k],v) for k,v in a.items()):
            raise ValueError(name)
    temp.replace(target)


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    baseline.OUT = OUT
    h = O6Grasp()
    source_trial = json.loads((BASE/'control.json').read_text())['source']
    old = {r['name']:r for r in json.loads((BASE/'results.json').read_text())}
    rows = []
    for name,params in json.loads((ROOT/'cases.json').read_text()).items():
        group = 'new' if name.startswith('n') and name!='normal' else 'old' if name.startswith('v') else 'control'
        if group=='new':
            old[name] = baseline.record(h,source_trial,'a2_'+name,dict(params,extra=.085))
        previous = old[name]
        for source in ('truth','rgb'):
            pose = observation(name,source,params)
            plans = retrieve(h,pose)
            a,events,reason = simulate(h,params,plans[0])
            summary = evaluate(a,events)
            save(source+'_'+name,a)
            rows.append(dict(name=name,group=group,source=source,pose=pose,plans=plans,
                             events=events,reason=reason,a2=previous,**summary))
            print(name,source,plans[0]['index'],previous['success'],summary['success'],
                  summary['failed'],reason,flush=True)
    (OUT/'results.json').write_text(json.dumps(rows,allow_nan=False,indent=2))
    with (OUT/'results.csv').open('w',newline='') as f:
        writer = csv.writer(f,lineterminator='\n')
        writer.writerow(['case','group','input','candidate','x_m','y_m','yaw_rad','A2','A3',
                         'height_mm','slip_mm','coupling_rad','depth_mm','reason','failed'])
        for r in rows:
            writer.writerow([r['name'],r['group'],r['source'],r['plans'][0]['index'],*r['pose'],
                             r['a2']['success'],r['success'],r['height_mm'],r['slip_mm'],r['coupling'],
                             r['depth_mm'],r['reason'],','.join(r['failed'])])


if __name__=='__main__':
    main()
