"""Ground task suggestions in C1 renders; proposals have no actuator or execution fields."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time

import mujoco as mj
import numpy as np
from PIL import Image

from dexdemo.planning.wa37_assets import _read_dish

MODEL = "gpt-6.2-astra"
OBJECTS = {"milk_carton_1": "body", "cup_1": "wall"}
FAMILIES = ["enveloping", "opposed", "precision"]
YAWS = [0, 45, 90, 135, 180, 225, 270, 315]
TILTS = [0, 10, 18, 30]
VIEWS = [(35, -23), (150, -35), (260, -65)]


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def schema(names):
    def choice(options, kind="string"):
        return {"type": kind, "enum": options}
    fields = dict(family=choice(FAMILIES), region=choice(["whole_allowed", *names]),
                  palm_yaw_deg=choice(YAWS, "integer"), approach_tilt_deg=choice(TILTS, "integer"),
                  correction={"type": "string"})
    one = dict(type="object", properties=fields, required=list(fields), additionalProperties=False)
    return dict(type="object", properties=dict(first=one, second=one),
                required=["first", "second"], additionalProperties=False)


def validate(value, names):
    if not isinstance(value, dict) or set(value) != {"first", "second"}:
        raise ValueError("ExpectedTwoHypotheses")
    for item in value.values():
        if (not isinstance(item, dict) or set(item) != {"family", "region", "palm_yaw_deg", "approach_tilt_deg", "correction"}
                or item["family"] not in FAMILIES or item["region"] not in ["whole_allowed", *names]
                or type(item["palm_yaw_deg"]) is not int or item["palm_yaw_deg"] not in YAWS
                or type(item["approach_tilt_deg"]) is not int or item["approach_tilt_deg"] not in TILTS
                or not isinstance(item["correction"], str) or not item["correction"].strip() or len(item["correction"])>1400):
            raise ValueError("InvalidGeometricHypothesis")
    return {key: value[key] for key in ("first", "second")}


def prepare(dest):
    dest.mkdir(parents=True, exist_ok=False)
    root = Path(os.environ["DEXDEMO_WORKER_C_ROOT"])
    xml = root / "generated/scene.xml"
    m = mj.MjModel.from_xml_path(str(xml))
    d = mj.MjData(m)
    mj.mj_resetDataKeyframe(m, d, m.key("home").id)
    mj.mj_forward(m, d)
    for obj, region in OBJECTS.items():
        folder = dest / obj
        folder.mkdir()
        asset, geoms = _read_dish(obj, region, root)
        body = m.body(obj).id
        allowed = asset["contact_geoms"]
        geometries = [dict(id=g.get("name"), type=g.get("type"), local_centre_m=g.get("pos", "0 0 0"),
                           half_sizes_m=g.get("size"), wxyz=g.get("quat", "1 0 0 0"),
                           allowed=g.get("name") in allowed) for g in geoms]
        context = dict(asset=obj, scene_sha256=sha(xml), world_pose=asset["source_world_pose"],
                       geometry=geometries, templates=FAMILIES, budget_per_arm=2,
                       right_j1_world_m=d.joint("right_j1").xanchor.tolist(),
                       shoulder_to_j7_upper_bound_m=.7743973312505842, fixed_scene=True,
                       historical=("R6 opposed/carton validated on wrist only, 59 mm lift and 1.7 mm slip; "
                         "terminal/pregrasp failed on fixed base and dry-bin lid closed." if obj=="milk_carton_1" else
                         "R5 cup yaw 180 degree pregrasp had IK. R6 thumb/index rim opposition alone failed: "
                         "open approach intersected wall 1.51-6.39 mm; held fewer than two digits; slipped 44-60 mm."))
        with mj.Renderer(m, height=320, width=400) as renderer:
            for i,(az,el) in enumerate(VIEWS):
                cam=mj.MjvCamera(); mj.mjv_defaultFreeCamera(m,cam)
                cam.lookat[:]=d.xpos[body]+[0,0,.033]
                cam.distance,cam.azimuth,cam.elevation=.30,az,el
                renderer.update_scene(d,camera=cam)
                Image.fromarray(renderer.render()).save(folder/f"view-{i}.png")
        prompt=("Act only as an affordance grounder. Use the attached three native C1 views in order "
                "and the metric geometry below. Suggest two distinct bounded O6 initializations for picking up "
                "this object. Output only the requested schema. No tools, actuator commands, authorization, "
                "joint positions or scripts. region chooses the local target patch or whole allowed shell. "
                "Palm yaw is about object local +Z; at yaw 0 the lateral palm axis is +Y and motion is "
                "downward with tilt toward -X; yaw rotates both. Approach tilt is degrees from downward. "
                "For each give a short failure correction. All suggestions must pass geometric, IK, collision "
                "and independent physical gates. Views use world azimuth/elevation "+str(VIEWS)+".\n"+json.dumps(context))
        (folder/"prompt.txt").write_text(prompt)
        write(folder/"context.json",context)
        write(folder/"schema.json",schema(allowed))
        write(folder/"input-digests.json",{p.name:sha(p) for p in sorted(folder.iterdir())})


def call(folder):
    manifest=json.loads((folder/"input-digests.json").read_text())
    if any(sha(folder/n)!=h for n,h in manifest.items()):
        raise ValueError("GroundingInputChanged")
    begin=time.time()
    with tempfile.TemporaryDirectory() as temp:
        tmp=Path(temp)
        args=["codex","exec","--ephemeral","--ignore-user-config","--skip-git-repo-check",
              "--sandbox","read-only","-m",MODEL,"--output-schema",str(folder/"schema.json"),"-o",str(tmp/"result.json")]
        for i in range(3):
            args.extend(["-i",str(folder/f"view-{i}.png")])
        r=subprocess.run(args+["-"],cwd=tmp,input=(folder/"prompt.txt").read_text(),text=True,capture_output=True,timeout=210)
        lines=r.stderr.splitlines()
        metadata=[l for l in lines if l.startswith(("model:","provider:","session id:","Codex CLI","OpenAI Codex","tokens used","ERROR:"))]
        proof=dict(requested_model=MODEL,provider_metadata=metadata,cli=subprocess.check_output(["codex","--version"],text=True).strip(),start_unix=begin,
                   duration_s=time.time()-begin,exit_code=r.returncode,input_sha256=manifest)
        write(folder/"call.json",proof)
        if r.returncode or not (tmp/"result.json").exists() or not any(l.split(":",1)[-1].strip()==MODEL for l in metadata if l.startswith("model:")):
            raise RuntimeError("AstraCallUnverified: "+str(metadata)[-650:])
        raw=(tmp/"result.json").read_text()
        (folder/"raw.json").write_text(raw)
        allowed=[g["id"] for g in json.loads((folder/"context.json").read_text())["geometry"] if g["allowed"]]
        write(folder/"hypotheses.json",validate(json.loads(raw),allowed))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=["prepare","call"])
    p.add_argument("folder",type=Path)
    a=p.parse_args()
    (prepare if a.action=="prepare" else call)(a.folder.resolve())
