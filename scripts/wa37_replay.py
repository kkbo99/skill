"""Independently integrate archived actuator commands and optionally render the verified trajectory."""

import argparse
import json
import subprocess
from contextlib import ExitStack
from pathlib import Path

import mujoco as mj
import numpy as np


def replay(model, trace, video=None):
    m = mj.MjModel.from_binary_path(str(model))
    d = mj.MjData(m)
    with np.load(trace, allow_pickle=False) as saved:
        arrays = {name: saved[name] for name in ("time_s", "qpos", "qvel", "ctrl")}
        names = [
            str(saved[k]) if k in saved else v
            for k, v in zip(
                ("object_body", "receiver_geom", "object_joint"),
                ("tool", "receiving_pedestal", "tool_free"),
            )
        ]
        interior = str(saved["receiver_site"]) if "receiver_site" in saved else None
        camera_name = str(saved["camera_name"]) if "camera_name" in saved else None
        phases = saved["phase"] if "phase" in saved else None
        target_rotation = saved["target_wxyz"] if "target_wxyz" in saved else None
        target = saved["target_xyz"] if "target_xyz" in saved else None
        if "release_samples" in saved:
            for name in arrays:
                extra = (
                    saved["release_samples"][:, 0]
                    if name == "time_s"
                    else saved["release_" + name]
                )
                arrays[name] = np.concatenate((arrays[name], extra))
    times, pos, vel, controls = arrays.values()
    if (
        len(times) < 2
        or pos.shape != (len(times), m.nq)
        or vel.shape != (len(times), m.nv)
        or controls.shape != (len(times), m.nu)
        or abs(times[0]) > 1e-12
        or not np.allclose(np.diff(times), m.opt.timestep, rtol=0, atol=1e-10)
    ):
        raise ValueError("InvalidRecordedTrajectory")
    d.qpos[:], d.qvel[:], d.ctrl[:] = pos[0], vel[0], controls[0]
    mj.mj_forward(m, d)
    peak = 0.0
    frames = 0
    landing = []
    if target is not None:
        obj = m.body(names[0]).id
        receiver = m.geom(names[1]).id
        start = m.qpos0[m.joint(names[2]).qposadr[0] :][:3]
        force = np.zeros(6)
        contained = True
        if interior:
            from dexdemo.planning.wa37_pickplace import fits_inside

            geoms = np.flatnonzero(
                (m.geom_bodyid == obj) & ((m.geom_contype | m.geom_conaffinity) != 0)
            )
    with ExitStack() as stack:
        if video:
            camera = mj.MjvCamera()
            mj.mjv_defaultFreeCamera(m, camera)
            camera.lookat[:] = [0.02, 0, 0.15]
            camera.distance, camera.azimuth, camera.elevation = 0.72, 135, -21
            if interior:
                camera.lookat[:] = d.site_xpos[m.site(interior).id]
                camera.distance = 0.62
            renderer = stack.enter_context(mj.Renderer(m, height=360, width=480))
            proc = stack.enter_context(
                subprocess.Popen(
                    [
                        "ffmpeg",
                        "-loglevel",
                        "error",
                        "-y",
                        "-f",
                        "rawvideo",
                        "-pix_fmt",
                        "rgb24",
                        "-s",
                        "480x360",
                        "-r",
                        "25",
                        "-i",
                        "-",
                        "-c:v",
                        "libx264",
                        "-pix_fmt",
                        "yuv420p",
                        str(video),
                    ],
                    stdin=subprocess.PIPE,
                )
            )
            stack.callback(proc.stdin.close)
        for i, t in enumerate(times):
            if i:
                d.ctrl[:] = controls[i]
                mj.mj_step(m, d)
                mj.mj_forward(m, d)
            error = max(
                np.max(abs(d.qpos - pos[i])),
                np.max(abs(d.qvel - vel[i])),
                abs(d.time - t),
            )
            if not np.isfinite(error) or error > 1e-8:
                raise ValueError(f"IndependentReplayMismatch step={i} error={error}")
            peak = max(peak, error)
            if target is not None and phases[i] == "settled" and i >= len(times) - 300:
                support = 0.0
                other_load = 0.0
                for j, c in enumerate(d.contact):
                    a, b = c.geom
                    if (a < 0 or m.geom_bodyid[a] != obj) and (
                        b < 0 or m.geom_bodyid[b] != obj
                    ):
                        continue
                    mj.mj_contactForce(m, d, j, force)
                    if receiver in (a, b):
                        support += force[0]
                    else:
                        other_load += force[0]
                if interior:
                    if target_rotation is not None:
                        contained &= abs(d.xquat[obj] @ target_rotation) >= np.cos(np.deg2rad(15) / 2)
                    contained &= fits_inside(m, d, m.site(interior).id, geoms)
                landing.append(
                    [
                        support,
                        other_load,
                        np.linalg.norm(d.qvel[m.joint(names[2]).dofadr[0] :][:6]),
                        np.linalg.norm(d.xpos[obj] - target),
                        np.linalg.norm(d.xpos[obj] - start),
                    ]
                )
            if video and i % 40 == 0:
                renderer.update_scene(d, camera=camera_name or camera)
                proc.stdin.write(renderer.render().tobytes())
                frames += 1
        if video:
            proc.stdin.close()
            if proc.wait():
                raise RuntimeError("VideoEncoderFailure")
    result = dict(samples=len(times), max_abs_error=float(peak), frames=frames)
    if landing:
        values = np.asarray(landing)
        result.update(
            receiver_support_min_N=float(values[:, 0].min()),
            other_load_max_N=float(values[:, 1].max()),
            max_free_speed=float(values[:, 2].max()),
            max_target_error_m=float(values[:, 3].max()),
            min_displacement_m=float(values[:, 4].min()),
            landing_samples=len(landing),
        )
        result["stable_receiver_release"] = bool(
            contained
            and len(landing) == 300
            and values[:, 0].min() >= 0.01
            and values[:, 1].max() <= 0.0001
            and values[:, 2].max() <= 0.01
            and values[:, 3].max() <= 0.005
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--video", type=Path)
    args = parser.parse_args()
    print(json.dumps(replay(args.model, args.trace, args.video)))
