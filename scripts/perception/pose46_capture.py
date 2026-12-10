"""Paired static RGB-D captures, separately stored explicitly Oracle task-region fixtures and truth."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from dexdemo.perception.rgbd import RGBDPair, save_observation
from scripts.perception.capture import render_view
from scripts.perception.spec36_capture import camera_pose

CONFIG = Path("config/perception/pose46-matrix.json")
TASKS = {
    "bowl": "circle",
    "plate": "circle",
    "milk_carton": "box",
    "cup": "cylinder",
    "spoon": "line",
    "bin_lid": "plane",
    "banana_peel": "plane",
    "dishcloth": "edge",
}


def vector(values):
    return " ".join(f"{v:.10f}" for v in values)


def scene(seed, fovy, condition, holdout):
    rng = np.random.default_rng(seed)
    root = ET.fromstring(f"""<mujoco><compiler angle="radian"/>
    <statistic extent="1"/><visual><global offwidth="512" offheight="384"/>
    <map znear=".01" zfar="4"/></visual><worldbody><camera name="oracle_rgbd" fovy="{fovy}"/>
    <light pos="0 -.2 1"/><geom name="table" type="box" size=".38 .24 .012" pos="0 0 -.012"/>
    </worldbody></mujoco>""")
    world = root.find("worldbody")
    xy = [(x, y) for x in (-0.171, -0.057, 0.057, 0.171) for y in (-0.064, 0.064)]
    rng.shuffle(xy)
    records = {}
    for (name, task), (x, y) in zip(TASKS.items(), xy, strict=True):
        s = rng.uniform(0.86, 1.10)
        yaw = rng.uniform(-np.pi, np.pi)
        body = ET.SubElement(
            world,
            "body",
            name=name,
            pos=vector([x, y, 0.003]),
            euler=vector([0, 0, yaw]),
        )

        def shape(label, kind, pos, size, **extra):
            return ET.SubElement(
                body,
                "geom",
                name=f"{name}_{label}",
                type=kind,
                pos=vector(np.asarray(pos) * s),
                size=vector(np.asarray(size) * s),
                rgba=".34 .57 .74 1",
                **extra,
            )

        r = None
        axis = [0, 0, 1]
        dims = None
        if task == "circle":
            r = 0.045 if name == "plate" else 0.037
            z = 0.009 if name == "plate" else 0.032
            shape("dish", "ellipsoid", [0, 0, z / 2], [r * 0.93, r * 0.93, z / 2])
            for i in range(64):
                ends = [
                    [r * np.cos(a), r * np.sin(a), z]
                    for a in (i * np.pi / 32, (i + 1) * np.pi / 32)
                ]
                ET.SubElement(
                    body,
                    "geom",
                    name=f"{name}_roi{i:02}",
                    type="capsule",
                    fromto=vector(np.ravel(ends) * s),
                    size=str(0.0014 * s),
                )
            origin = [0, 0, z]
        elif task == "box":
            dims = [0.042, 0.065, 0.080]
            origin = [0, 0, 0.040]
            shape("roi", "box", origin, np.asarray(dims) / 2)
        elif task == "cylinder":
            r = 0.028
            origin = [0, 0, 0.038]
            shape("roi", "cylinder", origin, [r, 0.038])
            shape("cap", "cylinder", [0, 0, 0.076], [r * 1.001, 0.0003])
            ET.SubElement(
                world,
                "geom",
                name="distractor_cup",
                type="cylinder",
                pos=vector([x, y + 0.091, 0.033]),
                size=".025 .033",
            )
        elif task in ("edge", "line"):
            edge = task == "edge"
            origin = [0, 0.027 if edge else 0, 0.006]
            axis = [1, 0, 0]
            if edge:
                shape("cloth", "box", [0, 0, 0.003], [0.046, 0.027, 0.003])
            else:
                shape("head", "ellipsoid", [0.045, 0, 0.006], [0.015, 0.010, 0.004])
            ends = [(xx, origin[1], origin[2]) for xx in (-0.044, 0.044)]
            ET.SubElement(
                body,
                "geom",
                name=f"{name}_roi",
                type="capsule",
                fromto=vector(np.ravel(ends) * s),
                size=str((0.0014 if edge else 0.0021) * s),
            )
        else:
            z = 0.044 if name == "bin_lid" else 0.012
            origin = [0, 0, z]
            if name == "bin_lid":
                shape("shell", "cylinder", [0, 0, z / 2], [0.036, z / 2])
                shape("roi", "cylinder", [0, 0, z - 0.0003], [0.039, 0.0003])
            else:
                shape("peel", "ellipsoid", [0, 0.009, 0.004], [0.042, 0.019, 0.005])
                shape("roi", "box", [0, 0, z - 0.0003], [0.029, 0.010, 0.0003])
        records[name] = dict(
            task=task,
            local_origin=(np.array(origin) * s).tolist(),
            local_axis=axis,
            radius_m=None if r is None else r * s,
            dimensions_m=None if dims is None else (np.array(dims) * s).tolist(),
        )
        if name == "dishcloth" and condition == "thin_layers":
            shape("upper_fold", "box", [0.021, 0, 0.009], [0.023, 0.027, 0.003])
        if name == "plate" and condition == "occlusion":
            ET.SubElement(
                world,
                "geom",
                name="occluder",
                type="box",
                pos=vector([x + 0.01, y, 0.080]),
                size=".038 .04 .002",
            )
    if holdout:
        # This tilted, asymmetric pad belongs to a separate geometry family
        # that never appears in development or the candidate bank.
        latch = ET.SubElement(
            world, "body", name="unseen_latch", pos="0 .155 .029", euler=".25 -.30 .61"
        )
        for label, kind, pos, size in (
            ("foot", "box", "-.015 0 -.008", ".022 .011 .008"),
            ("heel", "ellipsoid", ".018 0 -.003", ".016 .019 .011"),
            ("roi", "box", "0 0 .0095", ".021 .014 .0005"),
        ):
            ET.SubElement(
                latch,
                "geom",
                name="unseen_latch_" + label,
                type=kind,
                pos=pos,
                size=size,
            )
        records["unseen_latch"] = dict(
            task="plane",
            local_origin=[0, 0, 0.010],
            local_axis=[0, 0, 1],
            radius_m=None,
            dimensions_m=None,
        )
    xml = ET.tostring(root, encoding="unicode")
    return xml, records


def capture(config_path, output, split):
    config = json.loads(config_path.read_text())
    directory = output / split
    directory.mkdir(parents=True, exist_ok=False)
    for condition in (
        "clean",
        "low_resolution",
        "occlusion",
        "noise",
        "missing_depth",
        "thin_layers",
    ):
        xml, truth = scene(
            config["layout_seeds"][split],
            config["fovy_deg"],
            condition,
            split == "holdout",
        )
        model = mj.MjModel.from_xml_string(xml)
        data = mj.MjData(model)
        data.time = 1.0
        mj.mj_forward(model, data)
        dest = directory / condition
        oracle = dest / "oracle"
        oracle.mkdir(parents=True)
        (oracle / "scene.xml").write_text(xml)
        for name, ref in truth.items():
            body = data.body(name)
            rot = body.xmat.reshape(3, 3)
            ref.update(
                origin_m=(rot @ ref.pop("local_origin") + body.xpos).tolist(),
                direction=(rot @ ref.pop("local_axis")).tolist(),
                rotation=rot.tolist(),
            )
        (oracle / "truth.json").write_text(json.dumps(truth, indent=2))
        paired = []
        names = [model.geom(i).name for i in range(model.ngeom)]
        for index, view in enumerate(
            config["holdout_views" if split == "holdout" else "views"]
        ):
            frame, labels = render_view(
                model,
                data,
                *config[
                    "low_resolution" if condition == "low_resolution" else "resolution"
                ],
                ("fixed", "wrist")[index],
                sha256(xml.encode()).hexdigest(),
                np.random.default_rng(config["seed"] + index),
                config["noise_sigma_m"] if condition == "noise" else 0,
                config["depth_dropout_fraction"] if condition == "missing_depth" else 0,
                evaluator=True,
                optical_pose=camera_pose(np.array([0, 0, 0.028]), *view),
            )
            paired.append(frame)
            save_observation(dest / f"{frame.camera}.npz", frame)
            np.savez_compressed(
                oracle / f"{frame.camera}.npz", geom_id=labels[:, :, 0], names=names
            )
        RGBDPair(*paired, 0)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("split", choices=("development", "holdout"))
    p.add_argument("--config", type=Path, default=CONFIG)
    args = p.parse_args()
    # Route the renderer warning log to the private capture bundle.
    args.output.mkdir(parents=True, exist_ok=True)

    def log_warning(message):
        with (args.output / f"{args.split}-renderer.log").open("a") as stream:
            print(message, file=stream)

    mj.set_mju_user_warning(log_warning)
    capture(args.config, args.output, args.split)
