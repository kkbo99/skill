"""Capture C1 carton layouts. Observations and the simulator's answers go to separate folders."""
import argparse
import json
import os
from hashlib import sha256
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from dexdemo.perception.rgbd import RGBDFrame, save_observation
from dexdemo.simulation.wa37_c1_scene import competition_model

CARTON, CAMERAS = "milk_carton_1", ("third_top", "third_oblique")
OPTICAL = np.diag([1., -1., -1.])


def render(model, data, camera, version, rng, noise_m, dropout):
    cam = model.camera(camera).id
    width, height = map(int, model.cam_resolution[cam])
    with mj.Renderer(model, height, width) as renderer:
        renderer.update_scene(data, camera=cam)
        rgb = renderer.render().copy()
        renderer.enable_depth_rendering()
        depth = renderer.render().astype(float)
        renderer.enable_segmentation_rendering()
        labels = renderer.render().copy()
    valid = np.isfinite(depth) & (depth > .2) & (depth < 3.)
    depth = np.round((depth + rng.normal(0, noise_m, depth.shape)) * 1000) / 1000
    valid &= rng.random(depth.shape) >= dropout
    depth[~valid] = np.nan
    focal = height / 2 / np.tan(np.deg2rad(model.cam_fovy[cam]) / 2)
    K = np.array([[focal, 0, (width - 1) / 2], [0, focal, (height - 1) / 2], [0, 0, 1.]])
    pose = np.eye(4)
    pose[:3, :3], pose[:3, 3] = data.cam_xmat[cam].reshape(3, 3) @ OPTICAL, data.cam_xpos[cam]
    frame = RGBDFrame(rgb, depth, valid, K, pose, camera, "world", "mujoco", 0, 0, 0, version)
    geoms = np.flatnonzero(model.geom_bodyid == model.body(CARTON).id)
    return frame, np.isin(labels[..., 0], geoms) & (labels[..., 1] == mj.mjtObj.mjOBJ_GEOM)


def place(model, data, body, position, quat):
    start = model.jnt_qposadr[model.body_jntadr[model.body(body).id]]
    data.qpos[start : start + 7] = [*position, *quat]


def layout(model, kind, rng):
    """Place the carton, let physics settle, and keep the result only if it came to rest."""
    top = model.geom("tabletop")
    surface = float(top.pos[2] + top.size[2])
    for _ in range(60):
        data = mj.MjData(model)
        mj.mj_resetDataKeyframe(model, data, model.key("home").id)
        mj.mj_forward(model, data)
        others = [data.body(n).xpos[:2].copy() for n in ("cup_1", "bowl_1", "spoon_1", "squeeze_bottle_1", "plate_1")]
        yaw = rng.uniform(-np.pi, np.pi)
        if kind == "absent":
            # Move the neighbours too, so that each empty layout is a different chance to be fooled.
            place(model, data, CARTON, [4, 4, .05], [1, 0, 0, 0])
            spots = rng.uniform([.08, .20], [.62, .30], (2, 2))
            if np.linalg.norm(spots[0] - spots[1]) < .12:
                continue
            for body, spot in zip(("cup_1", "bowl_1"), spots):
                tilt = Rotation.from_euler("xz", [rng.choice([0, 90]), rng.uniform(0, 360)], degrees=True)
                place(model, data, body, [*spot, surface + .045], np.roll(tilt.as_quat(), 1))
            mj.mj_forward(model, data)
            for _ in range(600):
                mj.mj_step(model, data)
            return data
        if kind == "nominal":
            return data
        if kind == "on_plate":
            spot = data.body(CARTON).xpos.copy()
            spot[:2] += rng.uniform(-.01, .01, 2)
        else:
            spot = np.array([*rng.uniform([.08, .06], [.62, .30]), surface + .002])
            if min(np.linalg.norm(spot[:2] - o) for o in others) < .10:
                continue
        turn = Rotation.from_euler("z", yaw)
        if kind == "lying":
            turn = turn * Rotation.from_euler("x", rng.choice([-90, 90]), degrees=True)
            spot[2] += .025
        place(model, data, CARTON, spot, np.roll(turn.as_quat(), 1))
        if kind == "occluded":
            # A neighbour between the carton and the oblique camera, close enough to hide part of it.
            toward = data.cam_xpos[model.camera("third_oblique").id][:2] - spot[:2]
            near = spot[:2] + toward / np.linalg.norm(toward) * .068
            place(model, data, "cup_1", [*near, surface + .002], [1, 0, 0, 0])
        mj.mj_forward(model, data)
        for _ in range(400):
            mj.mj_step(model, data)
        dof = model.body_dofadr[model.body(CARTON).id]
        moved = np.linalg.norm(data.body(CARTON).xpos[:2] - spot[:2])
        if np.linalg.norm(data.qvel[dof : dof + 6]) < .05 and moved < .02 and data.body(CARTON).xpos[2] > surface - .01:
            return data
    raise RuntimeError("no resting layout: " + kind)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--plan", nargs="+", default=["table:8", "on_plate:4", "occluded:4", "lying:2", "absent:2"])
    parser.add_argument("--noise-m", type=float, default=.002)
    parser.add_argument("--dropout", type=float, default=.02)
    args = parser.parse_args()
    scene = Path(os.environ["DEXDEMO_WORKER_C_ROOT"]) / "generated/scene.xml"
    digest = sha256(scene.read_bytes()).hexdigest()
    model = competition_model(scene, digest, True)
    rng = np.random.default_rng(args.seed)
    start = model.mesh_vertadr[(mesh := model.geom(CARTON + "_visual_0").dataid[0])]
    geom = model.geom(CARTON + "_visual_0")
    rotation = np.empty(9)
    mj.mju_quat2Mat(rotation, geom.quat)
    vertices = model.mesh_vert[start : start + model.mesh_vertnum[mesh]] @ rotation.reshape(3, 3).T + geom.pos
    faces = model.mesh_face[model.mesh_faceadr[mesh] :][: model.mesh_facenum[mesh]]
    args.output.mkdir(parents=True)
    np.savez(args.output / "shape.npz", vertices=vertices, faces=faces,
             axis_xy=model.geom(CARTON + "_col_0").pos[:2])     # registered asset, not scene state
    names = []
    for item in args.plan:
        kind, count = item.split(":")
        for index in range(int(count)):
            name = f"{kind}_{index:02d}"
            data = layout(model, kind, rng)
            views, truth = args.output / "observations" / name, args.output / "oracle" / name
            views.mkdir(parents=True)
            truth.mkdir(parents=True)
            pixels, masks = {}, {}
            for camera in CAMERAS:
                frame, mask = render(model, data, camera, f"{digest[:16]}-{args.seed}-{name}", rng,
                                     args.noise_m, args.dropout)
                save_observation(views / f"{camera}.npz", frame)
                masks[camera], pixels[camera] = mask, int(mask.sum())
            np.savez_compressed(truth / "masks.npz", **masks)
            pose = np.eye(4)
            pose[:3, :3], pose[:3, 3] = data.body(CARTON).xmat.reshape(3, 3), data.body(CARTON).xpos
            (truth / "truth.json").write_text(json.dumps(dict(kind=kind, pose=pose.tolist(), pixels=pixels)))
            names.append(name)
            print(name, pixels, flush=True)
    prompts = [dict(text="milk carton", label="milk_carton", role="object")]
    (args.output / "manifest.json").write_text(json.dumps(dict(cases=[
        dict(id=n, scene=n, images=list(CAMERAS), prompts=prompts) for n in names])))


if __name__ == "__main__":
    main()
