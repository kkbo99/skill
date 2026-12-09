import numpy as np
import mujoco as mj
from .experiment import run, OUT, HALF, RADIUS
from .evaluate import evaluate, LIFT


def record(h,trial,name,params):
    rows = []
    contacts = []
    for i,(m,d) in enumerate(run(h,trial,**params)):
        if i==0:
            probe = m.geom('probe').id
            palm = m.body('rh_hand_base_link').id
            gap = min(mj.mj_geomDistance(m,d,j,probe,.5,None) for j in range(m.ngeom)
                      if m.geom_contype[j] and m.geom_bodyid[j] and j!=probe)
        hand_force = support_force = depth = 0.
        links = set()
        forbidden = False
        for j,c in enumerate(d.contact):
            depth = max(depth,-c.dist)
            if probe not in c.geom:
                forbidden = True
                continue
            other = c.geom1 if c.geom2==probe else c.geom2
            link = int(m.geom_bodyid[other])
            force = np.zeros(6)
            mj.mj_contactForce(m,d,j,force)
            world = (1 if c.geom2==probe else -1)*c.frame.reshape(3,3).T@force[:3]
            contacts.append([i,other,link,*c.pos,*world,force[0],c.dist])
            if link:
                hand_force += force[0]
                if force[0] > 1e-5:
                    links.add(link)
            else:
                support_force += force[0]
        pos = d.xpos[palm]
        rot = d.xmat[palm].reshape(3,3)
        relative = rot.T@(d.geom_xpos[probe]-pos)
        height = d.geom_xpos[probe,2]-RADIUS-HALF*abs(d.geom_xmat[probe,8])
        q = d.qpos[1:12]
        coupling = abs(q[h.passive]-h.ratios*q[h.parents]).max()
        rows.append(dict(time=d.time,qpos=d.qpos.copy(),ctrl=d.ctrl.copy(),palm=pos.copy(),
                         palm_quat=d.xquat[palm].copy(),relative=relative,height=height,
                         hand_force=hand_force,support_force=support_force,links=len(links),
                         depth=depth,forbidden=forbidden,coupling=coupling,
                         warnings=int(d.warning.number.sum())))
    a = {k:np.asarray([r[k] for r in rows]) for k in rows[0]}
    a.update(initial_gap=np.asarray(gap),contacts=np.asarray(contacts),
             joint_names=np.array([m.joint(i).name for i in range(m.njnt)]),
             actuator_names=np.array([m.actuator(i).name for i in range(m.nu)]),
             body_names=np.array([m.body(i).name for i in range(m.nbody)]))
    a['slip'] = np.linalg.norm(a['relative']-a['relative'][LIFT],axis=1)
    result = evaluate(a)
    target = OUT/f'{name}.npz'
    temp = target.with_suffix('.partial.npz')
    np.savez(temp,**a)
    with np.load(temp,allow_pickle=False) as check:
        for key,value in a.items():
            if not np.array_equal(check[key],value):
                raise ValueError(f'round-trip error {name}/{key}')
    temp.replace(target)
    return dict(name=name,params=params,**result)
