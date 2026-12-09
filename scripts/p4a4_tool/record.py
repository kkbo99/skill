"""Separate 1 kHz ground truth logger. No control writes."""
import json
import numpy as np
import mujoco as mj
from .controller import OUT, candidate, battery_model, model, run, BASE, H, R, P
from dexdemo.simulation.tweezers import ROLES

CASES = {
    'cycles':dict(rank=0,mode='normal',target=.651),
    'tip_only':dict(rank=2,mode='cell',target=.661,low=.006,shelf=.015,cell_x=.119),
    'tip_open_loop':dict(rank=2,mode='cell',target=.661,low=.006,shelf=.015,cell_x=.119,feedback=False),
    'cell':dict(rank=2,mode='cell',target=.661,low=.006,shelf=.015),
    'drop':dict(rank=0,mode='cell',target=.660,feedback=False,low=.004,shelf=.013),
    'no_force_servo':dict(rank=2,mode='cell',target=.661,low=.006,shelf=.015,feedback=False),
    'original':dict(rank=-1,mode='normal',target=.655),
    'open':dict(rank=0,mode='open',target=.651)
}


def setup(case):
    p=case.copy()
    rank=p.pop('rank')
    x=candidate(rank) if rank>=0 else BASE
    m=battery_model(x=p.pop('cell_x',.116),shelf=p.pop('shelf')) if p['mode']=='cell' else model()
    return m,run(m,x,**p)


def record(name,case):
    m,seq=setup(case)
    ids=[m.geom(n).id for n in ROLES]
    data=[]
    pairs=[]
    states=[]
    for i,d,c,o in seq:
        if not np.isfinite(d.qpos).all() or any(w.number for w in d.warning):
            raise RuntimeError('unstable simulation')
        rot=d.xmat[14].reshape(3,3)
        rel=R.T@(d.xpos[14]-d.xpos[1])
        left=d.site('left_inner').xpos
        right=d.site('right_inner').xpos
        tcp=(left+right)/2
        tcp_local=R.T@(tcp-d.xpos[1])
        if i==0 or (c.state=='lift' and c.events[-1][1]==i):
            root0,rot0,tcp0=rel.copy(),rot.copy(),tcp_local.copy()
        slip=1000*np.linalg.norm(rel-root0)
        angle=np.degrees(np.arccos(np.clip((np.trace(rot0.T@rot)-1)/2,-1,1)))
        tcp_drift=1000*np.linalg.norm(tcp_local-tcp0)
        gap=1000*((left-right)@rot[:,1])
        bottom=1000*(min(d.geom_xpos[ids,2]-np.sum(abs(d.geom_xmat[ids,6:])*m.geom_size[ids],axis=1))-P['stand_height_m'])
        cell_z=1000*(d.qpos[23]-case['shelf']-.010) if m.nq>21 else 0.
        q=d.qpos[1:12]
        coupling=max(abs(q[H.passive]-q[H.parents]*H.ratios))
        depths=dict(grip=0.,pad=0.,tip=0.,cell=0.,stand=0.,forbidden=0.)
        for j,contact in enumerate(d.contact):
            a,b=contact.geom
            u,v=m.geom_bodyid[contact.geom]
            names={m.geom(a).name,m.geom(b).name}
            if 0<u<13 or 0<v<13:
                group='grip' if 'grip' in names else 'pad' if 'left_pad' in names else 'forbidden'
            elif 'left_tip' in names or 'right_tip' in names:
                group='tip'
            elif 'cell' in names:
                group='cell'
            else:
                group='stand'
            depths[group]=max(depths[group],-1000*contact.dist)
            pairs.append([i,a,b,u,v,*contact.pos,*contact.frame[:3],o['forces'][j],contact.dist])
        data.append([i,slip,angle,*tcp*1000,tcp_drift,gap,bottom,o['links'],o['grip'],o['pad'],
                     o['rail'],*o['tips'],o['cell_support'],cell_z,*depths.values(),coupling,
                     *d.qpos,*d.ctrl])
        states.append(c.state)
    keys='ms slip_mm angle_deg tcp_x_mm tcp_y_mm tcp_z_mm tcp_drift_mm gap_mm bottom_mm links grip_N pad_N rail_N left_N right_N plinth_N cell_rise_mm depth_grip depth_pad depth_tip depth_cell depth_stand depth_forbidden coupling_rad'.split()
    a=np.array(data)
    columns=dict(zip(keys,a.T))
    np.savez_compressed(OUT/f'{name}.npz',**columns,qpos=a[:,len(keys):-7],ctrl=a[:,-7:],
                        contacts=np.array(pairs),phase=states,
                        geoms=[m.geom(j).name for j in range(m.ngeom)],
                        bodies=[m.body(j).name for j in range(m.nbody)])
    result=dict(name=name,params=case,reason=c.reason,events=c.events,cycles=c.cycle,
                x=candidate(case['rank']) if case['rank']>=0 else BASE)
    return result

if __name__=='__main__':
    rows=[]
    for name,case in CASES.items():
        r=record(name,case)
        rows.append(r)
        print(name,r['reason'],r['events'][-3:],flush=True)
    (OUT/'runs.json').write_text(json.dumps(rows,indent=2))
