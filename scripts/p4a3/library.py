"""Generate nominal closure contacts for upstream filtering, using no test cases."""
from itertools import islice
import json
import numpy as np
import mujoco as mj
from .freeze import ROOT, BASE
from scripts.p4a2.experiment import run,OLD,O6Grasp


def main():
    h = O6Grasp()
    controls = json.loads((BASE/'control.json').read_text())
    trials = json.loads((OLD/'trials.json').read_text())
    seeds = []
    for index in controls['indices']:
        trial = trials[index]
        m,d = next(islice(run(h,trial,dx=.004,opening=.25,extra=.085),720,None))
        probe = m.geom('probe').id
        contacts = []
        other = []
        for j,c in enumerate(d.contact):
            if probe not in c.geom:
                other.append(c.dist)
                continue
            geom = c.geom1 if c.geom2==probe else c.geom2
            body = m.geom_bodyid[geom]
            f = np.zeros(6)
            mj.mj_contactForce(m,d,j,f)
            if not body or f[0]<=0:
                continue
            n = c.frame[:3] if c.geom2==probe else -c.frame[:3]
            jac = np.zeros((3,m.nv))
            mj.mj_jac(m,d,jac,None,c.pos,body)
            reduced = jac[:,1+h.drivers].copy()
            for child,parent,ratio in zip(h.passive,h.parents,h.ratios):
                reduced[:,list(h.drivers).index(parent)] += jac[:,1+child]*ratio
            contacts.append(dict(link=m.body(body).name,dist=c.dist,pos=c.pos.tolist(),
                                 normal=n.tolist(),jac=reduced.tolist(),force=f[0]))
        q = d.qpos[1:12]
        lo,hi = h.m.jnt_range[:11].T
        seeds.append(dict(index=index,x=trial['x'],squeeze=trial['squeeze'],contacts=contacts,
                          center=d.qpos[12:15].tolist(),hh=other,
                          excess=float(max(0,(q-hi).max(),(lo-q).max()))))
        print(index,len(contacts),seeds[-1]['excess'])
    (ROOT/'seeds.json').write_text(json.dumps(seeds,indent=2))


if __name__=='__main__':
    main()
