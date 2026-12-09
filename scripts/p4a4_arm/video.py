"""Re-integrate all saved steps before encoding dual-view observations."""
import json
import subprocess
import cv2
import numpy as np
import mujoco as mj

from .run import OUT, build, rollout


def camera(m, center, azimuth, elevation, distance):
    c = mj.MjvCamera()
    mj.mjv_defaultFreeCamera(m, c)
    c.lookat[:] = center
    c.azimuth, c.elevation, c.distance = azimuth, elevation, distance
    return c


def render(m, plan, row):
    name = row["name"]
    m.actuator_gainprm[:7, 0] = row["kp"]
    m.actuator_biasprm[:7, 1:3] = [-row["kp"], -row["kv"]]
    with np.load(OUT/f"{name}.npz") as z:
        a, q, u = z["states"], z["qpos"], z["ctrl"]
    cams = [camera(m, [-.1, -.32, .14], 165, -26, 1.04),
            camera(m, [.048, 0, .072], 116, -17, .30)]
    opt = mj.MjvOption()
    opt.geomgroup[3] = 0
    m.vis.headlight.ambient[:] = .7
    m.vis.global_.offwidth, m.vis.global_.offheight = 640, 540
    cmd = ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", "1280x540", "-r", "25", "-i", "-", "-c:v", "libx264", "-pix_fmt",
           "yuv420p", "-movflags", "+faststart", str(OUT/f"{name}.mp4")]
    frames = []
    with mj.Renderer(m, 540, 640) as renderer, subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for i, d, _ in rollout(m, plan, row["mode"]):
            if not np.allclose(d.qpos, q[i], atol=1e-10, rtol=0) or not np.array_equal(d.ctrl, u[i]):
                raise RuntimeError(f"replay mismatch at {i}")
            if i%40 or i == 6200:
                continue
            images = []
            for cam in cams:
                renderer.update_scene(d, camera=cam, scene_option=opt)
                images.append(renderer.render().copy())
            image = np.hstack(images)
            phase = "APPROACH" if i < 550 else "CLOSE" if i < 1100 else "LIFT" if i < 1700 else "HOLD" if i < 4800 else "PRESS" if i < 5400 else "UNLOAD"
            if name == "open":
                phase = "OPEN CONTROL"
            image[:42] = image[-44:] = (16, 26, 39)
            cv2.putText(image, f"7-AXIS + O6    /    {name}    /    {phase}     {i/1000:.2f} s", (20, 29), 0, .72,
                        (165, 236, 221), 2, cv2.LINE_AA)
            cv2.putText(image, f"Height {a[i,1]:.2f} mm    |    Slip {a[i,2]:.2f} mm    |    Grip links {int(a[i,5])}    |    Gap {a[i,4]:.2f} mm    |    Forbidden peak {max(a[:i+1,9]):.2f} N",
                        (20, 524), 0, .63, (238, 241, 246), 1, cv2.LINE_AA)
            proc.stdin.write(image.tobytes())
            if i in (0, 1000, 3000, 5240, 6160):
                frames.append(cv2.resize(image, (768, 324)))
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("ffmpeg failed")
    cv2.imwrite(str(OUT/f"{name}.jpg"), np.vstack(frames)[:, :, ::-1])
    print(name, "6201 states and controls matched, 155 frames", flush=True)


if __name__ == "__main__":
    model = build()
    plan = json.loads((OUT/"plan.json").read_text())
    for row in json.loads((OUT/"results.json").read_text()):
        if row["name"] in ("a4000_180", "baseline", "open"):
            render(model, plan, row)
