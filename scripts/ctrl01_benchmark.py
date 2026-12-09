"""Replay the eight frozen wrist groups and compare A–D contact control policies."""
import argparse
from dataclasses import asdict, replace
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import mujoco as mj

from dexdemo.planning.arm_grasp import FingerClosure
from dexdemo.planning.dexterous_grasp import GraspCandidate, Contact
from dexdemo.simulation.contact_execution import ContactExecution, WAIT, WINDOW, MIN_NORMAL_N
from dexdemo.simulation.grasp_validation import WristDrive, evaluate_trace, validate_grasp
from dexdemo.simulation.o6_grasp import O6Grasp
from scripts.v04_grasp_benchmark import fixture


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n")


def trial(directory, scene, hand, candidate, closure, group, arm, name, close=True):
    from dexdemo.simulation.contact_execution import ProgressiveExecution
    execution = ProgressiveExecution(arm=="F") if arm in ("P","F") else ContactExecution(arm)
    started = perf_counter()
    verdict, trace = validate_grasp(scene,hand,candidate,drive=WristDrive(group["gain"],4.,550),
                                    preload=group["preload"],closure=closure,execution=execution,close=close)
    path=directory/(name+".npz")
    np.savez_compressed(path,**trace)
    obs=trace["contact_observations"]
    phase=execution.lift if execution.lift is not None else len(trace["digits"])-1
    before=obs[(obs[:,0]>=1400)&(obs[:,0]<=phase)]
    measured=np.count_nonzero(before[:,1:6]>=MIN_NORMAL_N,axis=1)
    return dict(micro=getattr(execution,"micro",None),separated=getattr(execution,"separated",None),
                margins=getattr(execution,"margin_log",[]), applied_offset=execution.command_offset(len(trace["digits"])-1).tolist(),arm=arm,group=group["index"],candidate=candidate.index,gain=group["gain"],
                lift=execution.lift,success=bool(verdict and verdict.success),
                failures=[execution.abort] if execution.abort else list(verdict.failures),
                events=execution.events,adjustments=execution.adjustments,trace=path.name,sha256=digest(path),
                duration_s=perf_counter()-started, prelift_digits=int(trace["digits"][phase]),
                prelift_loads_N=obs[-1 if execution.lift is None else phase,1:6].tolist(),
                two_finger_fraction=float((measured>=2).mean()) if len(measured) else None,
                tracking_rad=float(abs(trace["drive_tracking_error"]).max()),
                saturation=float(np.mean(abs(trace["drive_force"])>=3.999999)),
                peak_coupling_rad=float(trace["coupling_rad"].max()), forbidden_steps=int(np.count_nonzero(trace["forbidden_count"])),
                verdict=asdict(verdict) if verdict else None), trace


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    groups=json.loads((args.archive/"tabletop.json").read_text())
    candidates={row["candidate"]["index"]:row["candidate"] for row in json.loads((args.archive/"screen.json").read_text())}
    args.output.mkdir(parents=True,exist_ok=False)
    save(args.output/"manifest.json",dict(groups=[(r["candidate"],r["gain"],r["preload"]) for r in groups],
         archive=digest(args.archive/"tabletop.json"),screen=digest(args.archive/"screen.json"),wait_ms=WAIT,
         window_ms=WINDOW,force_N=MIN_NORMAL_N,source=digest(Path("dexdemo/simulation/contact_execution.py")),
         perturbation_world_x_m=.002,mu=.8,support_mu=1.,limit_nm=4.,mujoco=mj.__version__))
    hand=O6Grasp()
    scene=replace(fixture("box"),friction=.8,support_friction=1.)
    report=[]
    confirmed_once=False
    for group in groups:
        c=candidates[group["candidate"]]
        candidate=GraspCandidate(**{**c,"contacts":tuple(Contact(**k) for k in c["contacts"])})
        closure=FingerClosure(**group["new"]["closure"])
        old=group["new"]
        assert digest(args.archive/old["file"])==old["sha256"]
        for arm in "ABCD":
            name=f"{candidate.index}-{group['gain']}-{arm}"
            row,t=trial(args.output,scene,hand,candidate,closure,group,arm,name)
            if row["lift"] is not None:
                decoded=evaluate_trace(t,t["initial_gap_m"],phases=(850,row["lift"],row["lift"]+700))
                assert decoded.success==row["success"] and list(decoded.failures)==row["failures"]
            if arm=="A":
                with np.load(args.archive/old["file"]) as previous:
                    assert all(np.array_equal(previous[k],t[k]) for k in previous.files)
                row["historical_trace_equal"]=True
            if row["success"] and not confirmed_once:
                from xml.etree import ElementTree as ET
                xml=ET.fromstring(scene.fixture_xml)
                body=xml.find("worldbody/body[@name='tool']")
                pos=np.fromstring(body.get("pos"),sep=" ")
                pos[0]+=.002
                body.set("pos"," ".join(map(str,pos)))
                disturbed=replace(scene,fixture_xml=ET.tostring(xml,encoding="unicode"))
                for key,world,closed in (("repeat",scene,True),("offset",disturbed,True),("open",scene,False)):
                    row[key],_=trial(args.output,world,hand,candidate,closure,group,arm,name+"-"+key,closed)
                confirmed_once=True
            report.append(row)
            save(args.output/"report.json",report)
            print(name,row["lift"],row["failures"],flush=True)
    if not confirmed_once:
        negative,_=trial(args.output,scene,hand,candidate,closure,group,"C","open-control",False)
        save(args.output/"open-control.json",negative)


if __name__=="__main__":
    main()
