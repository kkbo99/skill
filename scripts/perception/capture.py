"""Capture paired simulated RGB-D and, optionally, separately written Oracle evidence."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from dexdemo.perception.rgbd import RGBDFrame, RGBDPair, save_observation
from dexdemo.simulation.asset_registry import AssetRegistry
from dexdemo.simulation.grasp_scene import GraspScene, PALM, numbers
from dexdemo.simulation.real_asset_scene import TableWorkspace, add_scan
from scripts.real_asset_benchmark import on_surface, prepare


CONFIG = Path("config/perception/tabletop-v1.json")
WORLD_FROM_OPTICAL = np.diag([1., -1., -1.])
MOUNT_POS = np.array([0., -.055, .038])
WRIST_HOME = np.array([-.14, -.32, .37])


def proxy(parent, name, shape, pos, size, rgba):
    return ET.SubElement(parent, "geom", name=name, type=shape, pos=numbers(pos),
                         size=numbers(size), rgba=numbers(rgba))


def build_scene(case, scans):
    table = TableWorkspace()
    root = table.xml()
    world = root.find("worldbody")
    z = table.height_m
    palette = (.82, .83, .89, 1.)
    proxy(world, "plate_proxy", "cylinder", (-.14, .09, z+.007), (.084, .007), palette)
    proxy(world, "spoon_handle_proxy", "capsule", (.10, -.16, z+.007), (.006, .046), palette).set(
        "quat", ".707106781 0 .707106781 0")
    proxy(world, "spoon_bowl_proxy", "ellipsoid", (.151, -.16, z+.007), (.022, .014, .005), palette)
    proxy(world, "trash_proxy", "box", (-.08, -.15, z+.014), (.017, .021, .014), (.78, .42, .21, 1.))
    for wall in table.bin_walls(.24, .15, z, .09, .07, .04):
        proxy(world, "tray_" + wall.name, "box", wall.center, wall.half_size, (.18, .42, .48, 1.))
    layout = case["layout"]
    if layout == "occlusion":
        proxy(world, "occluder", "box", (.04, -.068, z+.065), (.055, .014, .065), (.63, .63, .65, 1.))
    if layout == "novel_fixture":
        body = ET.SubElement(world, "body", name="novel_fixture", pos=numbers((-.10, -.03, z)))
        color = (.26, .38, .72, 1.)
        proxy(body, "novel_base", "box", (0, 0, .012), (.045, .03, .012), color)
        proxy(body, "novel_step", "box", (.016, .009, .033), (.026, .018, .011), color)
        proxy(body, "novel_cap", "cylinder", (.018, .008, .05), (.011, .007), color)
    if layout == "novel36_fixture":
        body = ET.SubElement(world, "body", name="novel36_fixture", pos=numbers((-.10, -.045, z)))
        color = (.22, .48, .47, 1.)
        proxy(body, "unknown_foot", "box", (0, 0, .006), (.043, .027, .006), color)
        proxy(body, "unknown_arc", "capsule", (-.017, -.007, .043), (.012, .036), color).set(
            "quat", ".923879533 0 .382683432 0")
        proxy(body, "unknown_plate", "box", (.024, .009, .024), (.013, .016, .018), color).set(
            "quat", ".976296007 .216439614 0 0")
    if layout == "hinged_lid":
        base = ET.SubElement(world, "body", name="bin", pos=numbers((.02, .03, z)))
        proxy(base, "bin_shell_proxy", "box", (0, 0, .038), (.059, .047, .038), (.30, .48, .37, 1.))
        lid = ET.SubElement(base, "body", name="lid", pos="0 .046 .082", euler="-.45 0 0")
        ET.SubElement(lid, "joint", name="lid_hinge", type="hinge", axis="1 0 0", range="-1.5707963267948966 0")
        proxy(lid, "lid_proxy", "box", (0, -.05, 0), (.063, .05, .006), (.44, .66, .49, 1.))
    choices = [("ycb_mug", "tool", (.045, -.005))]
    if layout == "same_class":
        choices.append(("ycb_mug", "second_cup", (-.10, -.055)))
    elif layout == "holdout":
        choices.append(("ycb_bowl", "holdout_bowl", (-.12, -.03)))
    else:
        choices.extend((("ycb_bottle", "bottle", (.16, .03)), ("ycb_lemon", "discarded_lemon", (-.02, .17))))
    meshes = []
    for asset, name, xy in choices:
        contact, files = add_scan(root, on_surface(scans[asset], z, xy), name)
        if name == "tool":
            regions = contact
        meshes.extend(files)
    xml = ET.tostring(root, encoding="utf-8")
    fixture = GraspScene(xml.decode(), regions, scans["ycb_mug"].asset.physical["friction"], assets=tuple(meshes))
    hasher = sha256(xml)
    for name, raw in sorted(meshes):
        hasher.update(name.encode() + sha256(raw).digest())
    for line in Path("docs/evidence/o6/assets.sha256").read_bytes().splitlines():
        digest, name = line.split(maxsplit=1)
        if sha256((Path("assets/linker-sim-assets") / name.decode()).read_bytes()).hexdigest().encode() != digest:
            raise ValueError("O6 asset digest mismatch")
        hasher.update(line)
    hasher.update(json.dumps(case, sort_keys=True).encode())
    hasher.update(MOUNT_POS.tobytes() + WRIST_HOME.tobytes())
    hasher.update(mj.__version__.encode())
    return fixture.build(WRIST_HOME, (0., 0., 0., 1.)), hasher.hexdigest()


def wrist_pose(data):
    palm = data.body(PALM)
    rotation = palm.xmat.reshape(3, 3)
    aim = np.array([.01, .01, .07]) - (WRIST_HOME + MOUNT_POS)
    forward = aim / np.linalg.norm(aim)
    right = np.cross(forward, [0., 0., 1.])
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    transform = np.eye(4)
    transform[:3, :3] = rotation @ np.column_stack((right, down, forward))
    transform[:3, 3] = palm.xpos + rotation @ MOUNT_POS
    return transform


def render_view(model, data, width, height, camera, scene_version, rng, noise, dropout, *, evaluator=False, optical_pose=None):
    opt = mj.MjvOption()
    opt.geomgroup[3:] = 0
    fixed = model.camera("oracle_rgbd").id
    with mj.Renderer(model, height, width) as renderer:
        renderer.update_scene(data, camera=fixed, scene_option=opt)
        transform = np.eye(4)
        if optical_pose is not None or camera == "wrist":
            transform = wrist_pose(data) if optical_pose is None else optical_pose
            for eye in renderer.scene.camera:
                eye.pos[:] = transform[:3, 3]
                eye.forward[:] = transform[:3, 2]
                eye.up[:] = -transform[:3, 1]
        else:
            transform[:3, :3] = data.cam_xmat[fixed].reshape(3, 3) @ WORLD_FROM_OPTICAL
            transform[:3, 3] = data.cam_xpos[fixed]
        rgb = renderer.render().copy()
        renderer.enable_depth_rendering()
        depth = renderer.render().copy()
        labels = None
        if evaluator:
            renderer.enable_segmentation_rendering()
            labels = renderer.render().copy()
    focal = height / (2 * np.tan(np.deg2rad(model.cam_fovy[fixed]) / 2))
    k = np.array([[focal, 0, (width-1)/2], [0, focal, (height-1)/2], [0, 0, 1]])
    limit = model.vis.map.zfar * model.stat.extent
    valid = np.isfinite(depth) & (depth > 0) & (depth < .99 * limit)
    if noise:
        depth[valid] += rng.normal(0, noise, valid.sum())
    if dropout:
        valid &= rng.random(depth.shape) >= dropout
    valid &= depth > 0
    depth[~valid] = np.nan
    stamp = round(data.time * 1e9)
    return RGBDFrame(rgb, depth, valid, k, transform, camera, "world", "mujoco",
                     stamp, stamp, stamp, scene_version), labels


def write_oracle(path, model, data, labels, frame, observation_sha256):
    """Privileged output. Only the offline evaluator consumes this format."""
    names = [model.geom(i).name for i in range(model.ngeom)]
    bodies = [model.body(i).name for i in range(model.nbody)]
    np.savez_compressed(path, schema_version="oracle-1", geom_name=names, body_name=bodies,
                        labels=labels, geom_body=model.geom_bodyid, geom_position_m=data.geom_xpos,
                        geom_half_size_m=model.geom_size, xyz_m=data.xpos,
                        rotation=data.xmat.reshape(-1, 3, 3), joints=data.qpos,
                        scene_version=frame.scene_version, stamp_ns=frame.depth_time_ns,
                        camera=frame.camera, observation_sha256=observation_sha256)


def run(args):
    registry = AssetRegistry(args.cache)
    scans = {key: prepare(registry, args.prepared, key)
             for key in ("ycb_mug", "ycb_bowl", "ycb_bottle", "ycb_lemon")}
    config = json.loads(args.matrix.read_text())
    if config["pairs"] != len(config["wrist_slide_m"]):
        raise ValueError("matrix pair count must match wrist poses")
    args.output.mkdir(parents=True, exist_ok=False)
    for case in config["cases"]:
        model, version = build_scene(case, scans)
        data = mj.MjData(model)
        rng = np.random.default_rng(case["seed"])
        width, height = config["camera_profiles"][case["profile"]]
        version = sha256((version + str((width, height, config["wrist_slide_m"]))).encode()).hexdigest()
        observation = args.output / "observations" / case["id"]
        observation.mkdir(parents=True)
        if args.oracle:
            oracle_dir = args.output / "oracle" / case["id"]
            oracle_dir.mkdir(parents=True)
        for index, height_m in enumerate(config["wrist_slide_m"]):
            data.qpos[model.joint("vertical").qposadr[0]] = height_m
            data.time = index * .1
            mj.mj_forward(model, data)
            pair = [render_view(model, data, width, height, camera, version, rng,
                                case["noise_m"], case["dropout"], evaluator=args.oracle)
                    for camera in ("fixed", "wrist")]
            RGBDPair(pair[0][0], pair[1][0], 0)
            for frame, labels in pair:
                name = f"{index:02d}-{frame.camera}.npz"
                sample = observation / name
                save_observation(sample, frame)
                if args.oracle:
                    write_oracle(oracle_dir / name, model, data, labels, frame,
                                 sha256(sample.read_bytes()).hexdigest())
        (observation / "run.json").write_text(json.dumps({
            "case": case["id"], "seed": case["seed"], "concepts": case["concepts"],
            "scene_version": version, "resolution": [width, height],
        }, indent=2) + "\n")
    (args.output / "matrix.json").write_text(json.dumps(config, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--matrix", type=Path, default=CONFIG)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--oracle", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
