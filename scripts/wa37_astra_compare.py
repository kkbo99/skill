"""Paired geometry/Astra initializer experiment. Equal seeded optimization and physical budgets."""
import argparse
import json
import os
from pathlib import Path

import mujoco as mj
import numpy as np

from dexdemo.planning.arm_grasp import ArmIK
from dexdemo.planning.dexterous_grasp import DexterousGraspPlanner
from dexdemo.planning.wa37_assets import dish_asset, dish_fixture
from dexdemo.planning.wa37_contact import FAMILIES, contact_screen, fit_opposition
from dexdemo.planning.wa37_grasp import (
    DISH_PROFILE, digest, file_hash, index_data, source_record, store_records,
    validate_grasp, wrist_inputs,
)
from dexdemo.planning.wa37_pickplace import CompetitionRig
from dexdemo.simulation.grasp_scene import APPROACH, GraspModel
from dexdemo.simulation.o6_grasp import O6Grasp
from dexdemo.simulation.wa37_supported_release import PROFILE
from scripts.wa37_astra_grounding import OBJECTS, validate, write
from scripts.wa37_wrist_audit import audit


def fixed(obj):
    yaw = 135 if obj == "cup_1" else 180
    return [dict(family=f, region="whole_allowed", palm_yaw_deg=y, approach_tilt_deg=t,
                 correction="R6 fixed object-relative geometric initialization")
            for f, y, t in [("enveloping", 180, 0), ("opposed", yaw, 18)]]


def fixture(obj):
    asset = dish_asset(obj, OBJECTS[obj])
    pose = {**asset["source_world_pose"], "position":[0.,0.,asset["source_world_pose"]["position"][2]-.75]}
    hand = O6Grasp()
    scene = dish_fixture(asset, pose)
    rig = GraspModel(scene, hand, (0.,0.,.4),(0.,0.,0.,1.))
    rig.initialize_hand(hand.bounds[:,0], APPROACH)
    mj.mj_step(rig.model,rig.data,nstep=450)
    mj.mj_forward(rig.model,rig.data)
    rest = rig.data.qpos[-7:].copy()
    pose = dict(frame="world",position=rest[:3].tolist(),xyzw=np.roll(rest[3:],-1).tolist())
    return asset, pose, dish_fixture(asset,pose), hand


def optimize(obj, group, slot, spec, context, provenance):
    asset, pose, scene, hand = context
    solver = DexterousGraspPlanner()
    rig = GraspModel(scene,hand,(0.,0.,.4),(0.,0.,0.,1.))
    rig.initialize_hand(hand.bounds[:,0],APPROACH)
    mj.mj_step(rig.model,rig.data,nstep=250)
    mj.mj_forward(rig.model,rig.data)
    # Target a local surface, without removing any other obstacle from the scene.
    allowed = sorted(rig.allowed)
    if spec["region"] == "whole_allowed":
        target = rig.data.geom_xpos[allowed].mean(axis=0)
    else:
        g = rig.model.geom(spec["region"]).id
        if g not in allowed:
            raise ValueError("TargetOutsideAllowedRegion")
        target = rig.data.geom_xpos[g].copy()
        if spec["family"] == "precision" and obj == "cup_1":
            target[2] += min(.012, rig.model.geom_size[g,2]/2)
    orient=rig.data.xmat[rig.tool].reshape(3,3)
    yaw=np.deg2rad(spec["palm_yaw_deg"])+np.arctan2(orient[1,0],orient[0,0])
    lateral=np.array([-np.sin(yaw),np.cos(yaw),0.])
    down=np.array([0.,0.,-1.])
    angle=np.deg2rad(spec["approach_tilt_deg"])
    down=np.cos(angle)*down + np.sin(angle)*np.cross(lateral,down)
    rot=np.column_stack((down,lateral,np.cross(down,lateral)))
    prior, fractions, reach = FAMILIES[spec["family"]]
    small=spec["family"]=="precision"
    guess=target-rot @ [.057 if small else .048,.012 if small else 0.,reach]
    quat=np.empty(4)
    mj.mju_mat2Quat(quat,rot.ravel())
    seed_rig=GraspModel(scene,hand,guess,np.roll(quat,-1),approach_axis=-down)
    seed_rig.data.qpos[-7:]=rig.data.qpos[-7:]
    candidate=solver._candidate(seed_rig,scene,slot,guess,quat,np.random.default_rng(slot),None,tuple(-down),
                                prior=prior,control_seed=hand.bounds[:,0]+np.ptp(hand.bounds,axis=1)*fractions,
                                preload_clearance=True,preload=.012)
    candidate=fit_opposition(scene,hand,candidate,spec["family"],.012)
    identity=digest([obj,group,slot,spec,pose,provenance])
    row=source_record(candidate,grasp_id=f"r7_{group}/{identity[:24]}",scene=scene,hand=hand,asset=asset,
                      region=asset["region"],revision=f"worker_c_dish_wrist/{obj}/r7-supported",profile=DISH_PROFILE,
                      object_pose=pose,backend="r7_bounded_geometry",version=file_hash(Path(__file__)),
                      seed=0,evidence={},preload=.012)
    if obj=="milk_carton_1":
        row["release_profile"]=PROFILE
    row["initializer"]=dict(source=group,spec=spec,provenance=provenance)
    row["upstream_geometry_failures"]=row["geometric_failures"]
    screen=contact_screen(row)
    row["geometric_failures"]=screen["failures"]
    row["contact_precheck"]=screen
    return row


def arm_checks(row):
    obj=row["asset_id"]
    _, hand, _, closure, _ = wrist_inputs(row)
    rig=CompetitionRig(row["asset_ref"],"dry_waste_bin" if obj=="milk_carton_1" else "storage_box_blue",hand)
    m=rig.model
    ik=ArmIK(m,rig.limits,rig.palm,qpos=rig.arm_q,dofs=rig.arm_dofs)
    world=np.eye(4)
    world[:3,:3]=rig.data.xmat[rig.tool].reshape(3,3)
    world[:3,3]=rig.data.xpos[rig.tool]
    pose=world@np.array(row["T_object_palm"])
    pose[:3,3]+=APPROACH*(world[:3,:3]@row["retreat_object"])
    d=mj.MjData(m)
    mj.mj_resetDataKeyframe(m,d,rig.home)
    sweep=rig.closure_clear(d,rig.data.ctrl[rig.drives],np.array(closure.positions[0]),query_budget=[1024])
    answers=[]
    for seed in [rig.data.qpos[rig.arm_q].copy(),*np.random.default_rng(7).uniform(*rig.limits.T,(3,7))]:
        try:
            q=ik.solve(pose,seed)
        except ValueError as exc:
            answers.append(dict(ik=False,reason=str(exc)))
            continue
        d.qpos[:]=rig.data.qpos
        d.qpos[rig.arm_q]=q
        d.qpos[rig.qadr]=hand.expand(closure.positions[0])
        mj.mj_forward(m,d)
        blocked=rig.blocked(d,allow_grasp=False)
        answers.append(dict(ik=True,collision_clear=not blocked,joints_rad=q.tolist(),
                            collision=getattr(rig,"last_collision",None) if blocked else None))
    return dict(scene_scope="native_C1_right_at_home",home_to_opening_clear=sweep,
                pregrasp_goal=pose.tolist(),pregrasp_seeds=answers)


def run(dest,obj,group):
    folder=dest/obj
    context=fixture(obj)
    if group=="astra":
        specs=list(validate(json.loads((folder/"hypotheses.json").read_text()),context[0]["contact_geoms"]).values())
        provenance=dict(call_sha256=file_hash(folder/"call.json"),response_sha256=file_hash(folder/"raw.json"))
    else:
        specs=fixed(obj)
        provenance=dict(method="R6 fixed geometric family/yaw")
    output=folder/group
    output.mkdir(exist_ok=False)
    # An isolated experimental index per arm prevents diagnostic records entering production.
    os.environ["WA37_GRASP_RUNS"]=str(output/"library")
    rows=[]
    for slot,spec in enumerate(specs):
        record=optimize(obj,group,slot,spec,context,provenance)
        geom=record["contact_precheck"]["ok"]
        arm=arm_checks(record)
        store_records([record])
        trial=validate_grasp(grasp_id=record["grasp_id"],scene_ref=record["scene_revision"],
                             physical_profile=record["physics_profile"],seed=0)
        runs=output/"library"/trial["run_id"]
        checks=None
        if trial["ok"]:
            item=index_data()["entries"][record["grasp_id"]]
            checks=audit(record,runs,output/("audit-"+str(slot)),validation=item["validation"])
            if not isinstance(checks,dict):
                checks=json.loads((output/("audit-"+str(slot))/"audit.json").read_text())
        rows.append(dict(slot=slot,id=record["grasp_id"],obj=obj,group=group,spec=spec,
                         geometry=record["contact_precheck"],arm=arm,diagnostic_only=not geom,
                         physical=trial,verified_wrist=bool(geom and trial["ok"] and checks["accepted_wrist"])))
        write(output/"results.json",rows)
        print(obj,group,slot,geom,trial["reason_code"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest",type=Path)
    parser.add_argument("obj",choices=OBJECTS)
    parser.add_argument("group",choices=["fixed","astra"])
    a=parser.parse_args()
    run(a.dest.resolve(),a.obj,a.group)
