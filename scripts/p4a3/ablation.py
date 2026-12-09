"""Controlled diagnostics on the original 18 cases only."""
import json
import numpy as np
from scripts.p4a2 import experiment as a2
from .bench import simulate, retrieve, observation, O6Grasp
from .freeze import ROOT, BASE
from .controller import Controller
from .suite import OUT


def main():
    h = O6Grasp()
    cases = json.loads((ROOT/'cases.json').read_text())
    rows = {}
    normal = cases['normal']
    template = retrieve(h,observation('normal','truth',normal))[0]
    for name,p in cases.items():
        if not name.startswith('v'):
            continue
        a,e,reason = simulate(h,p,template)
        with np.load(BASE/(name+'.npz')) as saved:
            q = saved['qpos'][:,1:12]
            err = abs(q[:,h.passive]-q[:,h.parents]*h.ratios)
            i,j = np.unravel_index(err[:2521].argmax(),err[:2521].shape)
            peak_link = h.m.joint(h.passive[j]).name
            early = saved['hand_force'][:408].max()
            early_contacts = saved['contacts']
            early_contacts = early_contacts[(early_contacts[:,0]<408)&(early_contacts[:,2]>0)]
            names = sorted(set(saved['body_names'][early_contacts[:,2].astype(int)].tolist()))
        # Run the original trajectory in free space with the same wrist and
        # joint targets. Horizontal offset is applied at construction only.
        trial = json.loads((BASE/'control.json').read_text())['source']
        free = []
        for k,(m,d) in enumerate(a2.run(h,trial,**{**p,'dx':.2})):
            if k>720:
                break
            q = d.qpos[1:12]
            free.append(max(abs(q[h.passive]-q[h.parents]*h.ratios)))
        rows[name] = dict(peak_link=peak_link,peak_step=int(i),a2_rad=float(err[i,j]),
                          free_rad=float(max(free)),early_N=float(early),early_links=names,
                          fixed_pose_abort=reason,events=e)
    # Replay sensor denial without changing the physical pass criteria.
    c = Controller(np.zeros(6),np.ones(6)*.1,'normal')
    c.transition('close',0)
    for i in range(950):
        c.update(i,dict(links=0,force=0.,tracking=0.,coupling=0.))
    assert 'lift' not in c.events and c.reason=='no_stable_contacts'
    (OUT/'ablation.json').write_text(json.dumps(dict(original=rows,no_contact=c.events),indent=2))


if __name__=='__main__':
    main()
