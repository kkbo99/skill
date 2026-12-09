"""Paired simulation search, rerun independently for each region provider."""
from dataclasses import asdict
from multiprocessing import Pool
import json
import numpy as np
import mujoco as mj
from dexdemo.simulation.scene import SceneBuilder,RightO6,ElasticTweezers,Box
from scripts.p4a4_tool.controller import Controller, candidate, init, H

from .ground import hypotheses
from .render import OUT


def transform(x,pose,height):
    tx,ty,tz,yaw = pose
    c,s = np.cos(yaw),np.sin(yaw)
    result = list(x)
    result[0] = 1000*tx+c*x[0]+s*x[1]
    result[1] = -1000*ty-s*x[0]+c*x[1]
    result[2] = x[2]+1000*(height-.025+tz)
    return result


def simulate(args, hook=None):
    provider,constraints,rank,pose,tool,obstacles = args
    builder = SceneBuilder(tool,RightO6())
    m,_,snapshot = builder.build(tool_offset=pose,stand_offset=pose,obstacles=obstacles)
    if snapshot.asset_hash!=constraints.asset_hash:
        raise ValueError('changed tool requires new grounding')
    x = transform(candidate(rank),pose,tool.stand_height)
    d = init(m,x)
    controller = Controller(m,x,'normal',.651)
    controller.feedback = True
    hold = {m.geom(n).id for n in constraints.hold}
    press = {m.geom(n).id for n in constraints.press}
    avoid = {m.geom(n).id for n in constraints.avoid}
    hand = {m.body(i).id for i in range(m.nbody) if m.body(i).name.startswith('rh_')}
    ring = m.body('rh_ring_distal').id
    thumb = m.body('rh_thumb_distal').id
    tool_geoms = sorted(hold|press|avoid)
    pairs = set()
    drift = turn = depth = error = 0.
    minheight = np.inf
    reference = None
    gaps = []
    reason = ''
    start = None
    witnessed = set()
    for i in range(13001):
        if d.warning.number.any() or not np.isfinite(d.qpos).all():
            reason = 'numerical'
            break
        links = set()
        grip = rail = pad = 0.
        for j,contact in enumerate(d.contact):
            depth = max(depth,-contact.dist)
            f = np.zeros(6)
            mj.mj_contactForce(m,d,j,f)
            if f[0]<=1e-6:
                continue
            a,b = contact.geom
            u,v = m.geom_bodyid[[a,b]]
            if v in hand:
                a,b,u,v = b,a,v,u
            if u in hand:
                pairs.add((m.body(u).name,m.geom(b).name))
                if b in avoid or b not in tool_geoms:
                    reason = 'forbidden'
                if b in hold:
                    grip += f[0]
                    if f[0]>.001:
                        links.add(u)
                if u==ring and b in press:
                    pad += f[0]
                    if f[0]>.01:
                        witnessed.add(controller.cycle)
            elif a in tool_geoms or b in tool_geoms:
                if not (a in tool_geoms and b in tool_geoms):
                    rail += f[0]
        if reason:
            break
        q = d.qpos[1:12]
        error = max(error,abs(q[H.passive]-q[H.parents]*H.ratios).max())
        obs = dict(links=len(links),thumb=thumb in links,grip=grip,pad=pad,rail=rail,
                   wrist=d.qpos[0],track=np.max(abs(d.qpos[m.actuator_trnid[:6,0]]-d.ctrl[:6])))
        controller.step(i,obs,d)
        if hook and (i%40==0 or controller.state=='end'):
            hook(m,d,i,controller)
        if controller.reason:
            reason = controller.reason
            break
        if controller.state=='lift' and reference is None:
            reference = d.qpos[12:19].copy()
            reference[2] -= d.qpos[0]
        if reference is not None:
            drift = max(drift,np.linalg.norm(d.qpos[12:15]-[0,0,d.qpos[0]]-reference[:3]))
            turn = max(turn,2*np.arccos(min(1.,abs(reference[3:]@d.qpos[15:19]))))
        if controller.state in ('hold','press','loaded','unload','finish','end'):
            if start is None:
                start = i
            z = d.geom_xpos[tool_geoms,2]-np.sum(abs(d.geom_xmat[tool_geoms,6:])*m.geom_size[tool_geoms],axis=1)
            minheight = min(minheight,z.min()-tool.stand_height-pose[2])
            if len(links)<2 or thumb not in links or rail>1e-6:
                reason = 'unstable'
                break
            gaps.append(float(np.dot(d.site('left_inner').xpos-d.site('right_inner').xpos,
                                     d.body('tool').xmat.reshape(3,3)[:,1])))
        if controller.state=='end':
            break
        mj.mj_step(m,d)
        mj.mj_forward(m,d)
    presses = [t for state,t in controller.events if state=='press']
    restored = [gaps[t-start] for state,t in controller.events if state in ('press','finish') and start is not None and t-start<len(gaps)][1:]
    pulses = []
    for state,t in controller.events:
        if state=='unload' and start is not None and t-start<len(gaps):
            pulses.append(gaps[t-start])
    if not reason and not (controller.state=='end' and controller.cycle==5 and
             presses[0]-start>=3000 and set(range(5))<=witnessed and
             len(pulses)==5 and min(gaps)>0 and all(abs(g-.004)<.0005 for g in pulses) and
             len(restored)==5 and all(abs(g-.012)<.0001 for g in restored) and
             minheight>=.02 and drift<=.005 and depth<=.002 and error<=.020):
        reason = 'physical_gate'
    return dict(provider=provider,rank=rank,pose=pose,scene=snapshot.scene_hash,x=x,
                success=not reason,reason=reason,events=controller.events,
                contacts=sorted(pairs),slip_mm=1000*drift,angle_deg=np.rad2deg(turn),
                penetration_mm=1000*depth,coupling_rad=error,loaded_gaps_m=pulses,restored_m=restored,
                height_mm=1000*minheight if np.isfinite(minheight) else None,
                cost=float(1000*drift+np.rad2deg(turn)) if not reason else None)


def main():
    sources = hypotheses()
    tool = ElasticTweezers()
    normal = (0.,0.,0.,0.)
    moved = (.025,-.012,0.,.18)
    block = (Box('intrusion',(.035,0,.085),(.016,.025,.009)),)
    tasks = [(label,c,k,normal,tool,()) for label,c in sources.items() for k in (0,1,2,3,4,5,40,150)]
    tasks += [(label,c,0,p,tool,obs) for label,c in sources.items()
              for p,obs in ((moved,()),(normal,block))]
    with Pool(4) as pool:
        rows = pool.map(simulate,tasks,chunksize=1)
    out = dict(constraints={k:asdict(v) for k,v in sources.items()},trials=rows,selected={})
    for label in sources:
        regular = [r for r in rows[:16] if r['provider']==label]
        valid = [r for r in regular if r['success']]
        winner = min(valid,key=lambda r:r['cost']) if valid else None
        out['selected'][label] = winner
        print(label,len(valid),'/',len(regular),'winner',winner and winner['rank'])
    (OUT/'comparison.json').write_text(json.dumps(out,indent=2,allow_nan=False))


if __name__=='__main__':
    main()
