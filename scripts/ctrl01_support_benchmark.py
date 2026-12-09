"""Nominal block support-transfer diagnostics and bounded offline experiments."""
import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from dexdemo.planning.arm_grasp import FingerClosure
from dexdemo.planning.dexterous_grasp import Contact, GraspCandidate, DexterousGraspPlanner
from dexdemo.simulation.grasp_scene import GraspModel
from dexdemo.simulation.contact_execution import finger_id, FINGERS
from dexdemo.simulation.o6_grasp import O6Grasp
from scripts.ctrl01_benchmark import digest, save, trial
from scripts.v04_grasp_benchmark import fixture


def get_candidate(raw):
    return GraspCandidate(**{**raw,"contacts":tuple(Contact(**x) for x in raw["contacts"])})


def reconstruction_inputs(archive, history):
    groups=json.loads((archive/"tabletop.json").read_text())
    seeds={r["candidate"]["index"]:r["candidate"] for r in json.loads((archive/"screen.json").read_text())}
    hand=O6Grasp()
    scene=replace(fixture("box"),friction=.8,support_friction=1.)
    for g in groups:
        c=get_candidate(seeds[g["candidate"]])
        tag=f"{c.index}-{g['gain']}-C"
        metadata=next(r for r in history if r["candidate"]==c.index and r["gain"]==g["gain"] and r["arm"]=="C")
        yield tag,metadata,GraspModel(scene,hand,c.position,c.xyzw,approach_axis=c.approach_axis)


def diagnose(output,archive,previous):
    history=json.loads((previous/"report.json").read_text())
    report=[]
    for tag,meta,rig in reconstruction_inputs(archive,history):
        path=previous/meta["trace"]
        assert digest(path)==meta["sha256"]
        with np.load(path) as z:
            q,v,u,records,obs,relative,orientation=[z[k] for k in ("qpos","qvel","ctrl","contacts","contact_observations","relative_m","relative_wxyz")]
        m,d=rig.model,rig.data
        adr=m.joint("tool_free").dofadr[0]
        mass=m.body_mass[rig.tool]
        assert np.linalg.norm(m.body_ipos[rig.tool])<1e-10
        n=len(q)
        w=np.zeros((n,3,6))
        w[:,2,:3]=mass*m.opt.gravity
        inertia=np.zeros((n,6))
        momentum=np.zeros((n,6))
        details=[]
        for k in range(n):
            d.qpos[:]=q[k]
            d.qvel[:]=v[k]
            mj.mj_forward(m,d)
            start,end=np.searchsorted(records[:,0],[k,k+1])
            if end-start!=d.ncon:
                raise ValueError("contact replay count mismatch")
            axes=d.ximat[rig.tool].reshape(3,3)
            tensor=axes@np.diag(m.body_inertia[rig.tool])@axes.T
            omega=d.xmat[rig.tool].reshape(3,3)@v[k,adr+3:adr+6]
            momentum[k]=np.r_[mass*v[k,adr:adr+3],tensor@omega]
            for row,contact in zip(records[start:end],d.contact):
                a,b=map(int,row[1:3])
                assert (a,b)==tuple(contact.geom) and np.allclose(contact.pos,row[3:6],atol=1e-9)
                frame=contact.frame.reshape(3,3)
                assert np.allclose(frame[0],row[6:9],atol=1e-8)
                if (a in rig.object_geoms)==(b in rig.object_geoms):
                    continue
                other,sign=(a,1) if b in rig.object_geoms else (b,-1)
                force=sign*(row[9:12]@frame)
                torque=np.cross(contact.pos-d.xipos[rig.tool],force)+sign*(row[12:15]@frame)
                w[k,int(other not in rig.hand_geoms)]+=np.r_[force,torque]
                digit=finger_id(rig,other) if other in rig.hand_geoms else None
                details.append(np.r_[k,-1 if digit is None else digit,contact.pos,sign*frame[0],row[9],force-sign*frame[0]*row[9],torque])
        inertia[:-1]=np.diff(momentum,axis=0)/m.opt.timestep
        inertia[-1]=np.nan
        residual=w.sum(axis=1)-inertia
        lift=meta["lift"]
        row=dict(tag=tag,static_hand_z=w[149,0,2],static_support_z=w[149,1,2],
                 rms_force_residual_N=float(np.sqrt(np.mean(residual[:-1,:3]**2))),
                 rms_torque_residual_Nm=float(np.sqrt(np.mean(residual[:-1,3:]**2))))
        if lift is not None:
            for label,threshold in (("gate",.02),("original",1e-4)):
                counts=(obs[:,1:6]>threshold).sum(axis=1)
                losses=np.flatnonzero((counts[1:]<2)&(counts[:-1]>=2))+1
                losses=losses[losses>=lift]
                if len(losses):
                    k=int(losses[0]); recovered=np.flatnonzero(counts[k:]>=2)
                    row[label+"_loss"]=dict(step=k,elapsed_ms=k-lift,
                        lost=[FINGERS[j] for j in np.where((obs[k-1,1:6]>threshold)&(obs[k,1:6]<=threshold))[0]],
                        loads=obs[k,1:6].tolist(),support_z=w[k,1,2],relative=relative[k].tolist(),
                        recovered=int(k+recovered[0]) if len(recovered) else None)
            sep=np.flatnonzero(w[lift:,1,2]<1e-4)
            row.update(lift=lift,hand_z=w[lift,0,2],support_z=w[lift,1,2],
                       support_peak=float(w[1400:lift+1,1,2].max()),inertia_z=inertia[lift,2],
                       separation=int(lift+sep[0]) if len(sep) else None)
        np.savez_compressed(output/(tag+"-wrench.npz"),wrenches=w,inertia=inertia,residual=residual,
                            details=details,qpos=q,qvel=v,ctrl=u,relative=relative,orientation=orientation)
        report.append(row)
        save(output/"diagnosis.json",report)


def experiment(out,archive,previous):
    from dexdemo.simulation.contact_execution import support_margin
    from scripts.v04_phy_v2_benchmark import staged_closure
    from dexdemo.simulation.grasp_validation import evaluate_trace
    out.mkdir(parents=True,exist_ok=False)
    save(out/"manifest.json",dict(seed=0,preloads=[.004,.012,.025],groups=8,fixed_arms=["C","P","F"],
         mu=.8,support_mu=1.,cap_nm=4.,loaded_window_ms=50,deadline_ms=500,probe_height_m=.003,
         probe_ramp_ms=200,probe_deadline_ms=350,independent_ms=100,maximum_support_N=.0001,
         margin_minimum=.01,disturbance_lever_m=.02,normal_capacity="2 times observed normal force",
         generated_budget=24,proposal_budget=2,replicate_first=True,perturbation_x_m=.002))
    groups=json.loads((archive/"tabletop.json").read_text())
    seeds={r["candidate"]["index"]:get_candidate(r["candidate"]) for r in json.loads((archive/"screen.json").read_text())}
    history=json.loads((previous/"report.json").read_text())
    hand=O6Grasp()
    scene=replace(fixture("box"),friction=.8,support_friction=1.)
    rows=[]
    def run(g,c,closure,arm,phase):
        row,t=trial(out,scene,hand,c,closure,g,arm,f"{phase}-{c.index}-{g['gain']}-{arm}")
        row["population"]=phase
        if arm=="C":
            old=next(r for r in history if r["arm"]=="C" and r["candidate"]==c.index and r["gain"]==g["gain"])
            with np.load(previous/old["trace"]) as old_trace:
                assert all(np.array_equal(t[k],old_trace[k]) for k in old_trace.files)
        if row["lift"] is not None:
            decision=evaluate_trace(t,t["initial_gap_m"],phases=(850,row["lift"],row["lift"]+700))
            assert decision.success==row["success"]
        rows.append(row)
        save(out/"report.json",rows)
        print(phase,c.index,g["gain"],arm,row["micro"],row["lift"],row["failures"],flush=True)
        if row["success"] and not any("repeat" in entry for entry in rows):
            from xml.etree import ElementTree as ET
            xml=ET.fromstring(scene.fixture_xml)
            body=xml.find("worldbody/body[@name='tool']")
            xyz=np.fromstring(body.get("pos"),sep=" ")
            xyz[0]+=.002
            body.set("pos"," ".join(map(str,xyz)))
            shifted=replace(scene,fixture_xml=ET.tostring(xml,encoding="unicode"))
            for mode,world,closing in (("repeat",scene,True),("perturb",shifted,True),("open",scene,False)):
                row[mode],_=trial(out,world,hand,c,closure,g,arm,mode,closing)
            save(out/"report.json",rows)
    for g in groups:
        c=seeds[g["candidate"]]
        curve=FingerClosure(**g["new"]["closure"])
        for arm in ("C","P","F"):
            run(g,c,curve,arm,"frozen")
    control,_=trial(out,scene,hand,c,curve,g,"F","open-control",False)
    save(out/"open-control.json",control)
    if any(r["lift"] is not None for r in rows if r["arm"]!="C"):
        return
    lags=[]
    for r in history:
        if r["arm"]=="A":
            with np.load(previous/r["trace"]) as z:
                lags.append(z["drive_tracking_error"][1500])
    lag=np.median(lags,axis=0)
    ranked=[]
    screens=[]
    planner=DexterousGraspPlanner()
    for c,_,_ in planner.proposals(scene,24,0,orientation_search="vertical",terminal_preloads=(.004,.012,.025),tracking_lag=lag):
        preload=(.004,.012,.025)[c.index%3]
        entry=dict(candidate=asdict(c),preload=preload)
        screens.append(entry)
        if c.failures:
            continue
        curve,entry["sweep"]=staged_closure(scene,hand,c,preload)
        if curve is None:
            continue
        rig=GraspModel(scene,hand,c.position,c.xyzw)
        goal=np.array(curve.positions[-1])
        for name,target in (("terminal",goal),("tracking",np.clip(goal-lag,*hand.bounds.T))):
            rig.initialize_hand(target,0.)
            entry[name]=support_margin(rig,rig.data,capacity=10.)
        score=min(entry["terminal"]["margin"],entry["tracking"]["margin"])
        if score>=.01:
            ranked.append((-score,c.score,c.index,c,curve,preload))
    save(out/"screen.json",screens)
    ranked.sort()
    for g in groups:
        rank=(18,20,16).index(g["index"])
        if rank<len(ranked):
            _,_,_,c,curve,preload=ranked[rank]
            run({**g,"preload":preload},c,curve,"F","regenerated")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("diagnose","experiment"))
    for name in ("archive","previous","output"):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    if args.mode=="diagnose":
        args.output.mkdir(parents=True,exist_ok=False)
        diagnose(args.output,args.archive,args.previous)
    else:
        experiment(args.output,args.archive,args.previous)
