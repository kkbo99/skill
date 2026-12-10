"""Render the independent semantic holdout of two static paired-camera MuJoCo layouts."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from dexdemo.perception.rgbd import RGBDPair, save_observation
from scripts.perception.capture import render_view, write_oracle
from scripts.perception.spec36_capture import camera_pose
from scripts.perception.spec38_capture import geom, vector


CONFIG = Path("config/perception/sem42-holdout-capture.json")


def dishcloth(world, assets, cloth):
    # Model the two thin sides of a folded piece of fabric as one watertight mesh.
    length, width = cloth["size_m"]
    rows, columns = 9, 13
    surface = []
    for row, y in enumerate(np.linspace(-width / 2, width / 2, rows)):
        for x in np.linspace(-length / 2, length / 2, columns):
            wave = np.sin(2 * np.pi * x / length + row * .24)
            surface.append((x, y, .002 + cloth["fold_m"] * wave ** 2))
    size = len(surface)
    vertices = surface + [(x, y, z - .001) for x, y, z in surface]

    faces = []
    for row in range(rows - 1):
        for col in range(columns - 1):
            left = row * columns + col
            lower = left + columns
            tile = ((left, left + 1, lower), (left + 1, lower + 1, lower))
            faces.extend(tile)
            faces.extend((c + size, b + size, a + size) for a, b, c in tile)
    rim = (
        list(range(columns))
        + list(range(2 * columns - 1, size, columns))
        + list(range(size - 2, size - columns - 1, -1))
        + list(range(size - 2 * columns, 0, -columns))
    )
    for a, b in zip(rim, rim[1:] + rim[:1]):
        faces.extend(((b, a, a + size), (b, a + size, b + size)))

    ET.SubElement(assets, "mesh", name="fabric", vertex=vector(v for xyz in vertices for v in xyz),
                  face=vector(v for triangle in faces for v in triangle))
    ET.SubElement(world, "geom", name="dishcloth", type="mesh", mesh="fabric",
                  pos=vector((*cloth["xy_m"], 0)), rgba=vector(cloth["rgba"]),
                  euler=vector((0, 0, cloth["yaw_rad"])), material="fabric")


def hinged_bin(world, settings):
    color = settings["rgba"]
    base = ET.SubElement(world, "body", name="pedal_bin", pos=vector((*settings["xy_m"], 0)),
                         euler=vector((0, 0, settings["yaw_rad"])))
    geom(base, "bin_shell_proxy", "cylinder", (.049, .055), (0, 0, .056), color)
    geom(base, "bin_pedal_proxy", "box", (.014, .017, .006), (0, -.048, .010),
         (.31, .32, .33, 1))
    lid = ET.SubElement(base, "body", name="hinged_lid", pos="0 .046 .116",
                        euler=vector((settings["lid_rad"], 0, 0)))
    geom(lid, "lid_proxy", "cylinder", (.052, .005), (0, -.046, 0), color)
    geom(lid, "bin_handle_proxy", "box", (.015, .006, .003), (0, -.075, .006),
         (.28, .29, .30, 1))


def novel_object(world, settings):
    name = settings["name"]
    item = ET.SubElement(world, "body", name=name, pos=vector((*settings["xy_m"], 0)),
                         euler=vector((0, 0, settings["yaw_rad"])))
    if name == "stapler":
        geom(item, "stapler_base", "box", (.057, .016, .006), (0, 0, .006),
             (.20, .21, .22, 1))
        geom(item, "stapler_top", "ellipsoid", (.056, .015, .010), (-.004, 0, .024),
             (.72, .16, .13, 1), euler="0 .12 0")
        geom(item, "stapler_hinge", "cylinder", (.009, .014), (.040, 0, .018),
             (.54, .18, .15, 1), euler="1.5707963268 0 0")
    elif name == "sponge":
        geom(item, "sponge", "box", (.044, .029, .014), (0, 0, .014),
             (.78, .65, .12, 1), material="foam")
    else:
        raise ValueError(f"Unknown holdout fixture object: {name}")


def build_scene(matrix, case):
    root = ET.fromstring("""
        <mujoco model="sem42_static_holdout">
          <compiler angle="radian"/>
          <visual><global offwidth="640" offheight="480"/><map znear=".01" zfar="4"/></visual>
          <statistic center="0 0 .10" extent="1"/>
          <default><geom contype="0" conaffinity="0"/></default>
          <asset>
            <texture name="weave" type="cube" builtin="checker" width="64" height="64"
                     rgb1=".85 .85 .85" rgb2=".73 .73 .73"/>
            <texture name="pores" type="cube" builtin="flat" width="128" height="128"
                     rgb1=".88 .88 .74" mark="random" markrgb=".40 .34 .21" random=".11"/>
            <material name="fabric" texture="weave" texrepeat="36 25" reflectance="0" shininess="0"/>
            <material name="foam" texture="pores" texrepeat="4 3" reflectance="0" shininess="0"/>
          </asset>
          <worldbody>
            <light name="key" pos="-.2 -.3 1.1" dir=".15 .2 -1"
                   diffuse=".82 .82 .82" directional="true" castshadow="false"/>
            <light name="fill" pos=".35 .3 .8" dir="-.2 -.2 -1"
                   diffuse=".38 .38 .38" directional="true" castshadow="false"/>
            <geom name="table" type="box" pos="0 0 -.022" size=".42 .40 .022" rgba=".56 .53 .46 1"/>
          </worldbody>
        </mujoco>
    """)
    world = root.find("worldbody")
    ET.SubElement(world, "camera", name="oracle_rgbd", pos="0 -.48 .30", fovy=str(matrix["fovy_deg"]))
    dishcloth(world, root.find("asset"), case["cloth"])
    hinged_bin(world, case["bin"])
    novel_object(world, case["novel"])
    xml = ET.tostring(root, encoding="unicode")
    return mj.MjModel.from_xml_string(xml), xml


def capture(matrix_path, output, *, oracle=False):
    payload = matrix_path.read_bytes()
    matrix = json.loads(payload)
    if matrix["schema_version"] != "sem42-static-capture-1":
        raise ValueError("Unexpected semantic holdout capture schema")
    output.mkdir(parents=True, exist_ok=False)
    (output / "matrix.json").write_bytes(payload)
    aim = np.asarray(matrix["camera_aim_m"])
    for case in matrix["cases"]:
        model, xml = build_scene(matrix, case)
        data = mj.MjData(model)
        mj.mj_forward(model, data)
        version = sha256(payload + xml.encode() + mj.__version__.encode()).hexdigest()
        observation_dir = output / "observations" / case["id"]
        observation_dir.mkdir(parents=True)
        if oracle:
            oracle_dir = output / "oracle" / case["id"]
            oracle_dir.mkdir(parents=True)
        rng = np.random.default_rng(0)
        fixed = camera_pose(aim, *case["fixed_view"])
        for index, (stamp, wrist) in enumerate(zip(matrix["timestamps_ns"], case["wrist_views"], strict=True)):
            data.time = stamp / 1e9
            views = (("fixed", fixed), ("wrist", camera_pose(aim, *wrist)))
            pair = [render_view(model, data, *matrix["resolution"], name, version, rng, 0, 0,
                                evaluator=oracle, optical_pose=pose)
                    for name, pose in views]
            RGBDPair(pair[0][0], pair[1][0], 0)
            for frame, labels in pair:
                name = f"{index:02d}-{frame.camera}.npz"
                sample = observation_dir / name
                save_observation(sample, frame)
                if oracle:
                    write_oracle(oracle_dir / name, model, data, labels, frame,
                                 sha256(sample.read_bytes()).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--matrix", type=Path, default=CONFIG)
    parser.add_argument("--oracle", action="store_true", help="Write evaluator-only geometry labels")
    args = parser.parse_args()
    capture(args.matrix, args.output, oracle=args.oracle)


if __name__ == "__main__":
    main()
