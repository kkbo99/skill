"""Retain per-step contacts, tool-frame constraints and unmodified dynamics."""
from .grasp import *
import json

def record(name,rank,target,mode='normal'):
    x=json.loads((OUT/'search.json').read_text())[rank]['x']
    m=model()
    gids=np.array([m.geom(n).id for n in ROLES])
    grip=m.geom("grip").id
    pad=m.geom("left_pad").id
    ring=m.body('rh_ring_distal').id
    thumb=m.body('rh_thumb_distal').id
    hist=[]
    contacts=[]
    for i,d in run(m,x,6200,1,mode,target-x[7]):
        if any(w.number for w in d.warning) or not np.isfinite(d.qpos).all():
            raise RuntimeError('bad dynamics')
        if i==0:
            # Strict separating-axis lower bound, independent of GJK tolerances.
            vertex_z=[]
            for g in np.flatnonzero((m.geom_bodyid>0)&(m.geom_bodyid<13)&(m.geom_contype>0)):
                mesh=m.geom_dataid[g]
                start=m.mesh_vertadr[mesh]
                vertices=m.mesh_vert[start:start+m.mesh_vertnum[mesh]]
                vertex_z.append(np.min(vertices@d.geom_xmat[g,6:])+d.geom_xpos[g,2])
            distance=min(vertex_z)-max(d.geom_xpos[gids,2]+m.geom_size[gids,2])
        xyz=d.body('tool').xpos
        rot=d.body('tool').xmat.reshape(3,3)
        rel=R.T@(xyz-d.xpos[1])
        if i==1100:
            anchor=rel.copy()
            base=rot.copy()
        slip=1000*np.linalg.norm(rel-anchor) if i>=1100 else 0.
        angle=np.degrees(np.arccos(np.clip((np.trace(base.T@rot)-1)/2,-1,1))) if i>=1100 else 0.
        gap=1000*((d.site("left_inner").xpos-d.site("right_inner").xpos)@rot[:,1])
        bottom=1000*(np.min(d.geom_xpos[gids,2]-np.sum(abs(d.geom_xmat[gids,6:])*m.geom_size[gids],axis=1))-P['stand_height_m'])
        links=set()
        normal=support=illegal=press=tip=depth=0.
        for k,c in enumerate(d.contact):
            a,b=c.geom
            u,v=m.geom_bodyid[c.geom]
            wrench=np.zeros(6)
            mj.mj_contactForce(m,d,k,wrench)
            f=wrench[0]
            depth=max(depth,-1000*c.dist)
            contacts.append([i,a,b,u,v,*c.pos,*(rot.T@(c.pos-xyz)),*(c.frame.reshape(3,3).T@wrench[:3]),f,c.dist])
            if f<=1e-6:
                continue
            if 0<u<13 or 0<v<13:
                if max(u,v)<14:
                    illegal+=f
                    continue
                tool,hand=(a,v) if u>=14 else (b,u)
                normal+=f
                if tool==grip and f>.001:
                    links.add(hand)
                if tool==pad and hand==ring:
                    press+=f
                if ROLES[m.geom(tool).name]=='work':
                    tip+=f
            elif min(u,v)<14<=max(u,v):
                support+=f
        coupling=np.max(abs(d.qpos[1:12][H.passive]-d.qpos[1:12][H.parents]*H.ratios))
        hist.append([d.time,bottom,slip,angle,gap,len(links),int(thumb in links),normal,support,illegal,press,tip,depth,coupling,*d.qpos,*d.ctrl])
    a=np.array(hist)
    np.savez_compressed(OUT/f'{name}.npz',states=a,contacts=np.array(contacts),
                        bodies=[m.body(j).name for j in range(m.nbody)],
                        geoms=[m.geom(j).name for j in range(m.ngeom)],
                        joints=[m.joint(j).name for j in range(m.njnt)],
                        actuators=[m.actuator(j).name for j in range(m.nu)])
    hold=a[1700:4701]
    cycle=a[4800:]
    summary=dict(name=name,rank=rank,x=x,target=target,mode=mode,initial_z_separation_mm=1000*distance,
                 early_hand_N=max(a[:551,7]),max_forbidden_N=max(a[:,9]),max_tip_N=max(a[:,11]),
                 lift_start_links=int(a[1100,5]),lift_start_support_N=a[1100,8],
                 min_hold_height_mm=min(hold[:,1]),min_hold_links=int(min(hold[:,5])),
                 min_hold_thumb=int(min(hold[:,6])),max_hold_support_N=max(hold[:,8]),
                 max_hold_slip_mm=max(hold[:,2]),max_hold_angle_deg=max(hold[:,3]),
                 min_cycle_links=int(min(cycle[:,5])),min_cycle_clearance_mm=min(cycle[:,1]),
                 min_cycle_thumb=int(min(cycle[:,6])),max_cycle_support_N=max(cycle[:,8]),
                 max_slip_mm=max(a[:,2]),max_angle_deg=max(a[:,3]),max_depth_mm=max(a[:,12]),
                 max_coupling_rad=max(a[:,13]),max_ring_pad_N=max(a[:,10]),
                 gap_before_mm=a[4800,4],min_gap_mm=min(cycle[:,4]),end_gap_mm=a[-1,4],
                 min_lift_links=int(min(a[1100:,5])),peak_hand_N=max(a[:,7]),
                 hold_min_hand_N=min(hold[:,7]),wrist_lift_mm=1000*(a[1700,14]-a[1100,14]))
    print(name,summary,flush=True)
    return summary

if __name__=='__main__':
    results=[record('normal',4,.665),record('drop',1,.66),record('open',4,.665,'open')]
    (OUT/'results.json').write_text(json.dumps(results,indent=2))
