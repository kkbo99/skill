"""Capture dynamic MuJoCo RGB-D frames, explicit mask fixtures, and offline solid truth."""

import argparse
from dataclasses import dataclass, replace
from hashlib import sha256
import json
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from dexdemo.perception.rgbd import RGBDPair, array_digest, save_observation


CONFIG = Path("config/perception/spec38.json")
CAMERAS = ("fixed", "wrist")
GEOM_OBJECT_TYPE = int(mj.mjtObj.mjOBJ_GEOM)
COLORS = {
    "block": (.24, .54, .73, 1.0),
    "cup": (.85, .52, .21, 1.0),
    "screen": (.44, .46, .53, 1.0),
    "bin": (.37, .60, .49, 1.0),
    "cloth": (.70, .36, .53, 1.0),
    "robot": (.23, .25, .29, 1.0),
    "unknown": (.52, .36, .71, 1.0),
}


def load_matrix(path=CONFIG):
    matrix = json.loads(path.read_text())
    stamps = matrix["stamps_ns"]
    if (matrix["schema_version"] != "spec38-matrix-1"
            or len(stamps) < 2 or any(type(stamp) is not int or stamp <= 0 for stamp in stamps)
            or any(a >= b for a, b in zip(stamps, stamps[1:]))):
        raise ValueError("expected positive, strictly increasing capture timestamps")
    ids = [case["id"] for case in matrix["cases"]]
    if len(set(ids)) != len(ids) or any(len(case["states"]) != len(stamps) for case in matrix["cases"]):
        raise ValueError("each unique case needs exactly one state per capture timestamp")
    return matrix


def vector(values):
    return " ".join(str(value) for value in values)


def geom(parent, name, kind, size, pos, color, **attrs):
    return ET.SubElement(parent, "geom", name=name, type=kind, size=vector(size),
                         pos=vector(pos), rgba=vector(color), **attrs)


def part(parent, prefix, suffix, kind, size, pos, color, **attrs):
    name = prefix + "_" + suffix
    geom(parent, name, kind, size, pos, color, **attrs)
    return name


@dataclass(frozen=True)
class Instance:
    identity: str
    label: str
    kind: str
    geoms: tuple[int, ...]


@dataclass
class Scene:
    model: mj.MjModel
    xml: bytes
    case: dict
    instances: tuple[Instance, ...]
    robot_geoms: tuple[int, ...]

    def at(self, index, stamp):
        state = self.case["states"][index]
        data = mj.MjData(self.model)
        for body_name, key in (("target", "target_m"), ("second_cup", "peer_m"), ("screen", "screen_x_m"),
                               ("robot", "robot_m")):
            if key in state:
                xyz = (state[key], -.073, .115) if key == "screen_x_m" else state[key]
                data.mocap_pos[self.model.body(body_name).mocapid[0]] = xyz
        if "yaw_deg" in state:
            angle = np.deg2rad(state["yaw_deg"]) / 2
            data.mocap_quat[self.model.body("target").mocapid[0]] = [np.cos(angle), 0, 0, np.sin(angle)]
        if "lid_rad" in state:
            data.qpos[self.model.joint("lid_hinge").qposadr[0]] = state["lid_rad"]
        for strip, angle in enumerate(state.get("cloth_rad", ())):
            data.qpos[self.model.joint(f"cloth_hinge_{strip}").qposadr[0]] = angle
        data.time = stamp / 1e9
        mj.mj_forward(self.model, data)
        return data


def lid_geometry(world, identity):
    base = ET.SubElement(world, "body", name="bin_base", pos="0 .022 .012")
    color = COLORS["bin"]
    names = [part(base, identity, "floor", "box", (.085, .065, .008), (0, 0, .008), color)]
    for suffix, half, center in (
        ("left", (.006, .065, .030), (-.079, 0, .046)),
        ("right", (.006, .065, .030), (.079, 0, .046)),
        ("front", (.073, .006, .030), (0, -.059, .046)),
        ("back", (.073, .006, .030), (0, .059, .046)),
    ):
        names.append(part(base, identity, suffix, "box", half, center, color))
    hinge = ET.SubElement(base, "body", name="lid", pos="0 .064 .084")
    ET.SubElement(hinge, "joint", name="lid_hinge", type="hinge", axis="1 0 0")
    names.append(part(hinge, identity, "lid", "box", (.087, .064, .005), (0, -.064, 0), color))
    return names


def cloth_geometry(world, identity):
    base = ET.SubElement(world, "body", name="cloth_edge", pos="-.105 -.020 .025")
    color = COLORS["cloth"]
    names = [part(base, identity, "edge", "box", (.022, .093, .013), (0, 0, 0), color)]
    for strip in range(3):
        segment = ET.SubElement(base, "body", name=f"cloth_strip_{strip}", pos=f".02 {(strip-1)*.062} 0")
        ET.SubElement(segment, "joint", name=f"cloth_hinge_{strip}", type="hinge", axis="0 -1 0")
        names.append(part(segment, identity, f"strip_{strip}", "box", (.081, .0305, .013),
                          (.081, 0, 0), color))
    return names


def robot_geometry(world):
    robot = ET.SubElement(world, "body", name="robot", mocap="true")
    color = COLORS["robot"]
    return [
        part(robot, "robot", "palm", "box", (.064, .023, .024), (0., -.050, 0.), color),
        part(robot, "robot", "left_finger", "box", (.009, .034, .018), (-.047, .001, 0.), color),
        part(robot, "robot", "right_finger", "box", (.009, .034, .018), (.047, .001, 0.), color),
        part(robot, "robot", "forearm", "capsule", (.025, .085), (0., -.134, .046), color, euler=".94 0 0"),
    ]


def build_scene(case, fovy=54):
    layout, identity = case["layout"], case["target_id"]
    root = ET.fromstring("""
        <mujoco model="spec38_dynamic_fixture">
          <compiler angle="radian"/>
          <visual>
            <global offwidth="640" offheight="480"/>
            <map znear="0.01" zfar="4"/>
          </visual>
          <statistic center="0 0 .1" extent="1"/>
          <default><geom contype="0" conaffinity="0"/></default>
          <worldbody>
            <light name="key" pos="-.2 -.3 1.1" dir=".15 .2 -1"
                   diffuse=".82 .82 .82" directional="true" castshadow="false"/>
            <light name="fill" pos=".35 .3 .8" dir="-.2 -.2 -1"
                   diffuse=".38 .38 .38" directional="true" castshadow="false"/>
            <geom name="table" type="box" pos="0 0 -.022" size=".40 .36 .034" rgba=".63 .58 .52 1"/>
          </worldbody>
        </mujoco>
    """)
    world = root.find("worldbody")
    ET.SubElement(world, "camera", name="oracle_rgbd", pos="0 -.6 .5", fovy=str(fovy))
    robot_names = robot_geometry(world) if layout == "robot" else ()
    rows = []
    if layout == "lid":
        rows.append((identity, "bin", "revolute", lid_geometry(world, identity)))
    elif layout == "cloth":
        rows.append((identity, "cloth", "compliant", cloth_geometry(world, identity)))
    else:
        target = ET.SubElement(world, "body", name="target", mocap="true")
        if layout == "twins":
            peer = ET.SubElement(world, "body", name="second_cup", mocap="true")
            for body, cup_id in ((target, identity), (peer, "cup_b")):
                cup_names = [
                    part(body, cup_id, "body", "cylinder", (.036, .038), (0, 0, 0), COLORS["cup"]),
                    part(body, cup_id, "rim", "cylinder", (.039, .004), (0, 0, .034), COLORS["cup"]),
                ]
                rows.append((cup_id, "cup", "rigid", cup_names))
        elif layout == "novel_link":
            link_names = [
                part(target, identity, "foot", "box", (.045, .031, .016), (0, 0, -.052), COLORS["unknown"]),
                part(target, identity, "stem", "capsule", (.016, .040), (-.017, .002, -.013),
                     COLORS["unknown"], euler="0 .58 0"),
                part(target, identity, "crossbar", "capsule", (.018, .045), (.019, .006, .031),
                     COLORS["unknown"], euler="1.44 -.25 0"),
            ]
            rows.append((identity, "unknown", "unknown", link_names))
        else:
            if layout not in {"block", "screen", "robot"}:
                raise ValueError(f"unsupported capture layout: {layout}")
            target_name = part(target, identity, "body", "box", (.042, .041, .033),
                               (0, 0, 0), COLORS["block"])
            rows.append((identity, "block", "rigid", (target_name,)))
            if layout == "screen":
                screen = ET.SubElement(world, "body", name="screen", mocap="true")
                screen_name = part(screen, "screen", "panel", "box", (.129, .012, .103),
                                   (0, 0, 0), COLORS["screen"])
                rows.append(("screen", "screen", "rigid", (screen_name,)))
    xml = ET.tostring(root, encoding="utf-8")
    model = mj.MjModel.from_xml_string(xml.decode())
    instances = tuple(Instance(identity, label, kind, tuple(model.geom(name).id for name in names))
                      for identity, label, kind, names in rows)
    return Scene(model, xml, case, instances, tuple(model.geom(name).id for name in robot_names))


def sample_points(grid):
    lower, upper, voxel = np.array(grid["lower_m"]), np.array(grid["upper_m"]), grid["voxel_m"]
    widths = (upper - lower) / voxel
    count = np.rint(widths).astype(int)
    if voxel <= 0 or np.any(count <= 0) or not np.allclose(widths, count, rtol=0, atol=1e-9):
        raise ValueError("Oracle bounds must span a positive number of whole voxels")
    axes = [lower[axis] + (np.arange(count[axis]) + .5) * voxel for axis in range(3)]
    return np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)


def primitive_truth(model, data, geom_id, points):
    """Signed distance and exact axis-aligned extent for the rendered solid."""
    dims = model.geom_size[geom_id]
    center = data.geom_xpos[geom_id]
    rotation = data.geom_xmat[geom_id].reshape(3, 3)
    local = (points - center) @ rotation
    kind = model.geom_type[geom_id]
    if kind == mj.mjtGeom.mjGEOM_BOX:
        offset = np.abs(local) - dims
        distance = np.linalg.norm(np.maximum(offset, 0), axis=1) + np.minimum(offset.max(axis=1), 0)
        extent = np.abs(rotation) @ dims
    elif kind == mj.mjtGeom.mjGEOM_CYLINDER:
        offsets = np.column_stack((np.linalg.norm(local[:, :2], axis=1)-dims[0],
                                   np.abs(local[:, 2])-dims[1]))
        distance = np.linalg.norm(np.maximum(offsets, 0), axis=1) + np.minimum(offsets.max(axis=1), 0)
        extent = dims[0] * np.linalg.norm(rotation[:, :2], axis=1) + dims[1] * np.abs(rotation[:, 2])
    elif kind == mj.mjtGeom.mjGEOM_CAPSULE:
        local[:, 2] -= np.clip(local[:, 2], -dims[1], dims[1])
        distance = np.linalg.norm(local, axis=1) - dims[0]
        extent = dims[0] + dims[1] * np.abs(rotation[:, 2])
    else:
        raise ValueError(f"no analytical Oracle for geom type {kind}")
    return distance, center - extent, center + extent


def held_target(scene, index):
    return scene.case["target_id"] if scene.case["states"][index].get("held", False) else ""


def sample_oracle(scene, data, points, voxel_m, index):
    held_id = held_target(scene, index)
    primitives = [primitive_truth(scene.model, data, i, points) for i in range(scene.model.ngeom)]
    distances = np.stack([result[0] for result in primitives])
    lows, highs = (np.stack([result[i] for result in primitives]) for i in (1, 2))
    instance_distances = np.stack([distances[list(obj.geoms)].min(axis=0) for obj in scene.instances])
    instance_bounds = np.array([[lows[list(obj.geoms)].min(axis=0), highs[list(obj.geoms)].max(axis=0)]
                                for obj in scene.instances])
    held_geoms = tuple(g for obj in scene.instances if obj.identity == held_id for g in obj.geoms)
    masked_geoms = set(scene.robot_geoms + held_geoms)
    environment = [i for i in range(scene.model.ngeom) if i not in masked_geoms]
    signed_distance = distances[environment].min(axis=0)
    surface_tolerance = np.sqrt(3) * voxel_m / 2
    return {
        "points_m": points,
        "voxel_m": voxel_m,
        "occupied": signed_distance <= 0,
        "surface": np.abs(signed_distance) <= surface_tolerance,
        "signed_distance_m": signed_distance.astype(np.float32),
        "instance_id": np.array([obj.identity for obj in scene.instances]),
        "instance_occupied": instance_distances <= 0,
        "instance_surface": np.abs(instance_distances) <= surface_tolerance,
        "instance_aabb_m": instance_bounds,
        "robot_occupied": (distances[list(scene.robot_geoms)] <= 0).any(axis=0),
        "held_occupied": (distances[list(held_geoms)] <= 0).any(axis=0),
    }


def mask_for_geoms(labels, geom_ids):
    return (labels[..., 1] == GEOM_OBJECT_TYPE) & np.isin(labels[..., 0], geom_ids)


def write_fixture(path, observation, frame, labels, scene, held_id):
    rgbd_digest = sha256(observation.read_bytes()).hexdigest()
    robot = mask_for_geoms(labels, scene.robot_geoms)
    held_geoms = tuple(g for obj in scene.instances if obj.identity == held_id for g in obj.geoms)
    held = mask_for_geoms(labels, held_geoms)
    masks = np.stack([mask_for_geoms(labels, obj.geoms) for obj in scene.instances])
    np.savez_compressed(
        path, schema_version="spec38-fixture-1", source="oracle_fixture", observation_sha256=rgbd_digest,
        robot_mask=robot, held_mask=held, robot_mask_sha256=array_digest(robot), held_mask_sha256=array_digest(held),
        instance_id=[obj.identity for obj in scene.instances],
        instance_kind=[obj.kind for obj in scene.instances],
        instance_label=[obj.label for obj in scene.instances], instance_mask=masks,
        stamp_ns=frame.depth_time_ns, scene_version=frame.scene_version, camera=frame.camera,
    )
    return np.sum(masks & frame.valid, axis=(1, 2)), rgbd_digest


def apply_missing_rectangle(frame, rectangle):
    erased = np.zeros_like(frame.valid)
    if rectangle is None:
        return frame, erased
    height, width = erased.shape
    row_start, row_end, column_start, column_end = rectangle
    erased[round(row_start*height):round(row_end*height), round(column_start*width):round(column_end*width)] = True
    erased &= frame.valid
    depth = frame.depth_m.copy()
    depth[erased] = np.nan
    return replace(frame, depth_m=depth, valid=frame.valid & ~erased), erased


def json_bytes(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def capture(args):
    from scripts.perception.capture import render_view
    from scripts.perception.spec36_capture import camera_pose

    matrix = load_matrix(args.matrix)
    cases = [case for case in matrix["cases"] if case["split"] == args.split]
    if not cases:
        raise ValueError(f"no cases for split {args.split}")
    matrix_digest = sha256(args.matrix.read_bytes()).hexdigest()
    calibration = {key: matrix[key] for key in
                   ("resolution", "fovy_deg", "camera_target_m", "camera_views")}
    calibration_version = sha256(json_bytes(calibration)).hexdigest()
    points = sample_points(matrix["grid"])
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "matrix.json", {
        **{key: value for key, value in matrix.items() if key != "cases"},
        "cases": [{"id": case["id"], "split": case["split"]} for case in cases],
        "split": args.split, "source_matrix_sha256": matrix_digest, "mujoco_version": mj.__version__,
        "kinematic_fixture": True,
    })
    for case in cases:
        scene = build_scene(case, matrix["fovy_deg"])
        version = sha256(scene.xml + json_bytes(case) + calibration_version.encode()
                         + mj.__version__.encode()).hexdigest()
        observation, fixture, oracle = (args.output / kind / case["id"]
                                        for kind in ("observations", "fixtures", "oracle"))
        for directory in (observation, fixture, oracle):
            directory.mkdir(parents=True)
        (oracle / "scene.xml").write_bytes(scene.xml)
        write_json(oracle / "case.json", case)
        write_json(observation / "run.json", {
            "schema_version": "spec38-capture-1", "case": case["id"], "split": args.split,
            "scene_version": version, "calibration_version": calibration_version,
            "resolution": matrix["resolution"], "stamps_ns": matrix["stamps_ns"], "cameras": CAMERAS,
            "events": case["events"],
        })
        rng = np.random.default_rng(case["seed"])
        for index, stamp in enumerate(matrix["stamps_ns"]):
            state = case["states"][index]
            data = scene.at(index, stamp)
            held_id = held_target(scene, index)
            frames, masks_erased, visibility, digests = [], [], [], []
            for camera in CAMERAS:
                pose = camera_pose(np.array(matrix["camera_target_m"]), *matrix["camera_views"][camera])
                frame, labels = render_view(scene.model, data, *matrix["resolution"], camera, version,
                                            rng, 0., 0., evaluator=True, optical_pose=pose)
                frame, erased = apply_missing_rectangle(frame, state.get("missing_rectangle"))
                frames.append(frame)
                masks_erased.append(erased)
                sample = observation / f"{index:02d}-{camera}.npz"
                save_observation(sample, frame)
                count, digest = write_fixture(fixture / sample.name, sample, frame, labels, scene, held_id)
                visibility.append(count)
                digests.append(digest)
            RGBDPair(*frames, max_skew_ns=0)
            np.savez_compressed(
                oracle / f"{index:02d}.npz", schema_version="spec38-oracle-1",
                source="mujoco_primitive_solid_evaluation", scene_version=version,
                calibration_version=calibration_version, stamp_ns=stamp, event=state["name"],
                observation_sha256=digests, camera=CAMERAS,
                target_id=case["target_id"], held_id=held_id, visible_pixels=np.stack(visibility, axis=1),
                depth_dropout_mask=np.stack(masks_erased),
                **sample_oracle(scene, data, points, matrix["grid"]["voxel_m"], index),
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--matrix", type=Path, default=CONFIG)
    parser.add_argument("--split", choices=("development", "holdout"), required=True)
    capture(parser.parse_args())


if __name__ == "__main__":
    main()
