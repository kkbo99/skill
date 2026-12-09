"""Render audited mesh and tabletop/RGB-D layouts from pinned sources."""
import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image

from dexdemo.simulation.asset_registry import AssetRegistry
from dexdemo.simulation.grasp_scene import GraspModel
from dexdemo.simulation.o6_grasp import O6Grasp
from dexdemo.simulation.real_asset_scene import TableWorkspace
from dexdemo.simulation.scene import Box
from scripts.real_asset_benchmark import on_surface, prepare, scene_for


def render(model, data, output, stem, *, camera="oracle_rgbd"):
    opt = mj.MjvOption()
    opt.geomgroup[3:] = 0
    with mj.Renderer(model, height=480, width=640) as renderer:
        renderer.update_scene(data, camera=camera, scene_option=opt)
        color = renderer.render()
        Image.fromarray(color).save(output/f"{stem}.png")
        renderer.enable_depth_rendering()
        renderer.update_scene(data, camera=camera, scene_option=opt)
        depth = renderer.render()
    cam = model.camera(camera).id
    f = 240/np.tan(np.deg2rad(model.cam_fovy[cam])/2)
    np.savez_compressed(output/f"{stem}_rgbd.npz", rgb=color, depth_m=depth,
                        camera_world_m=data.cam_xpos[cam], rotation_world_from_camera=data.cam_xmat[cam].reshape(3,3),
                        intrinsics=np.array([[f, 0, 319.5], [0, f, 239.5], [0, 0, 1.]]))


def bench_view(scene, hand, output, stem, *, robot=True):
    rig = GraspModel(scene, hand, (.12, -.13, .28 if robot else 2.0), (0., 0., 0., 1.))
    rig.initialize_hand(hand.bounds[:, 0], .105)
    mj.mj_step(rig.model, rig.data, nstep=700)
    mj.mj_forward(rig.model, rig.data)
    render(rig.model, rig.data, output, stem)
    bodies = [i for i in range(rig.model.nbody)
              if rig.model.body(i).name == "tool" or rig.model.body(i).name.startswith("extra")]
    return dict(layout=stem, position_world_m=[rig.data.xpos[i].tolist() for i in bodies],
                velocities_finite=bool(np.isfinite(rig.data.qvel).all()),
                contacts=int(rig.data.ncon), warnings=int(rig.data.warning.number.sum()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--prepared", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    registry = AssetRegistry(args.cache)
    hand = O6Grasp()
    scans = {}
    for name in registry.entries:
        scene, scan = scene_for(registry, args.prepared, name)
        if scan is not None:
            scans[name] = scan
        bench_view(scene, hand, args.output, name, robot=False)
    mug, bowl, bottle = [scans[name] for name in ("ycb_mug", "ycb_bowl", "ycb_bottle")]
    h = .083
    varied = TableWorkspace(height_m=h, extras=(on_surface(bottle, h, (.12, .12)),
                                               on_surface(bowl, h, (.16, -.13))))
    outlines = [
        ("clear_table", TableWorkspace(), on_surface(mug, .06)),
        ("scattered", varied, on_surface(mug, h, (-.06, -.065), (0., 0., .2588190451, .9659258263))),
        ("obstructed", TableWorkspace(obstacles=(Box("vertical_post", (.117, -.06, .13),
                                                      (.025, .040, .070)),)), on_surface(bottle, .06)),
        ("container", TableWorkspace(obstacles=TableWorkspace.bin_walls(.03, .01, .06)),
         on_surface(mug, .06, (.03, .01))),
        ("stacked", TableWorkspace(extras=(on_surface(mug, .13, (0., 0.)),)), on_surface(bowl, .06)),
    ]
    results = [bench_view(table.grasp(placement), hand, args.output, name)
               for name, table, placement in outlines]
    from dexdemo.simulation.arm_grasp import ArmGraspScene, P4_IK_SEED
    robot = ArmGraspScene(varied.grasp(on_surface(mug, h, (-.06, -.065))), hand)
    robot.data.qpos[:7] = P4_IK_SEED
    robot.data.qpos[robot.qadr] = hand.expand(hand.bounds[:, 0])
    mj.mj_forward(robot.model, robot.data)
    render(robot.model, robot.data, args.output, "seven_axis_workspace")
    results.append(dict(layout="seven_axis_workspace", actuators=robot.model.nu,
                        instantiated_for=r"Oracle visualization; no arm trajectory executed"))
    (args.output/"layouts.json").write_text(json.dumps(results,indent=2)+"\n")


if __name__ == "__main__":
    main()
