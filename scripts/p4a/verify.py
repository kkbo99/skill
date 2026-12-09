"""Replay selected candidates from rest, without changing object state after reset."""
import gzip
import hashlib
import json
import subprocess
import cv2
import mujoco as mj
import numpy as np
from dexdemo.simulation.o6_grasp import O6Grasp
from .search import OUT, metrics, held


def movie(h, frames):
    cam = mj.MjvCamera()
    mj.mjv_defaultFreeCamera(h.m,cam)
    cam.lookat[:] = [.03,0,.076]
    cam.distance,cam.azimuth,cam.elevation = .28,108,-12
    opt = mj.MjvOption()
    opt.geomgroup[3] = 0
    h.m.vis.headlight.ambient[:] = .65
    command = ["ffmpeg","-loglevel","error","-y","-f","rawvideo","-pix_fmt","rgb24",
               "-s","640x480","-r","30","-i","-","-c:v","libx264","-pix_fmt","yuv420p",
               "-movflags","+faststart",str(OUT/"hold.mp4")]
    with mj.Renderer(h.m,480,640) as render, subprocess.Popen(command,stdin=subprocess.PIPE) as proc:
        for i,f in enumerate(frames[::16]):
            # Rendering only. All poses and force labels come from recorded dynamics.
            h.d.qpos[:] = f["qpos"]
            mj.mj_forward(h.m,h.d)
            render.update_scene(h.d,camera=cam,scene_option=opt)
            image = render.render().copy()
            label = "CLOSE" if f["time"] < .051 else "HOLD" if f["time"] <= 3 else "OPEN"
            cv2.putText(image,f'O6   /   {label}   {f["time"]:.3f} s',(18,32),0,.7,(240,245,255),1,cv2.LINE_AA)
            cv2.putText(image,f'MuJoCo    |    loaded contacts: {len(f["contacts"])}',(18,455),0,.55,(240,245,255),1,cv2.LINE_AA)
            proc.stdin.write(image.tobytes())
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("video encoding failed")


def main():
    h = O6Grasp()
    data = (OUT/"trials.json").read_bytes()
    trials = json.loads(data)
    scores = json.loads((OUT/"scores.json").read_text())
    runs = []
    if scores["trials_sha256"] != hashlib.sha256(data).hexdigest():
        raise ValueError("scores for a different trial file")
    expected = [i for i,r in enumerate(trials) if r.get("physical_screen")]
    if [s["index"] for s in scores["rows"]] != expected:
        raise ValueError("missing, duplicate or unordered QP score")
    for s in scores["rows"]:
        if not s["accepted"]:
            continue
        r = trials[s["index"]]
        if not held(r) or len(s["errors"]) != 3 or not all(0 <= e < .001 for e in s["errors"]):
            raise ValueError("inconsistent score")
        x = np.array(r["x"])
        frames = list(h.rollout(x,r["squeeze"],1440))
        v = metrics(frames,x)
        runs.append(dict(index=s["index"], held=held(v), **v))
    (OUT/"replay.json").write_text(json.dumps(runs,indent=2,allow_nan=False))
    # Minimize worst translation among physically retained grasps.
    best = min((r for r in runs if r["held"]),key=lambda r:r["max_shift_m"])
    r = trials[best["index"]]
    x = np.array(r["x"])
    frames = list(h.rollout(x,r["squeeze"],1440))
    initial = frames[-1]["ctrl"]
    for i in range(240):
        h.d.ctrl[:] = np.array(initial)*max(0.,1-(i+1)/120)
        mj.mj_step(h.m,h.d)
        mj.mj_forward(h.m,h.d)
        if not np.isfinite(h.d.qpos).all() or any(w.number for w in h.d.warning):
            raise RuntimeError("invalid release")
        frames.append(dict(time=h.d.time,qpos=h.d.qpos.tolist(),ctrl=h.d.ctrl.tolist(),contacts=h.contacts()))
    summary = dict(**best, total_verified=len(runs), retained=sum(v["held"] for v in runs),
                   joint_order=[h.m.joint(i).name for i in range(11)], channels=h.names,
                   actuator_order=[h.m.actuator(i).name for i in range(6)],
                   start_q=h.expand(x[:6]).tolist(), start_object=[*x[6:],1,0,0,0],
                   wrist_world=[0,0,0,1,0,0,0], at_3s=frames[1439],
                   release_drop_m=frames[1439]["qpos"][13]-frames[-1]["qpos"][13])
    with gzip.open(OUT/"states.jsonl.gz","wt") as log:
        for f in frames:
            log.write(json.dumps(f,allow_nan=False)+"\n")
    (OUT/"best.json").write_text(json.dumps(summary,indent=2,allow_nan=False))
    print(json.dumps(best),summary["retained"],summary["release_drop_m"])
    movie(h,frames)


if __name__ == "__main__":
    main()
