"""Render static MuJoCo camera candidates and isolate evaluator-only surface truth."""

import argparse
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import re
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from dexdemo.perception.rgbd import save_observation
from scripts.perception.capture import render_view
from scripts.perception.spec36_capture import camera_pose
from scripts.perception.spec38_capture import geom, json_bytes, mask_for_geoms, primitive_truth, write_json


CONFIG = Path("config/perception/spec40-capture.json")
TARGET_COLOR = (.18, .50, .72, 1.)
OCCLUDER_COLOR = (.44, .39, .35, 1.)


@dataclass(frozen=True)
class CaptureScene:
    model: mj.MjModel
    data: mj.MjData
    xml: bytes
    target_geoms: tuple[int, ...]
    version: str


def load_matrix(path=CONFIG):
    matrix = json.loads(path.read_bytes())
    if matrix["schema_version"] != "spec40-capture-1":
        raise ValueError("unexpected capture matrix schema")
    views = np.asarray(matrix["camera_views"], dtype=float)
    if (views.ndim != 2 or views.shape[1] != 3 or len(views) < 2
            or not np.isfinite(views).all() or np.any(views[:, 1:] <= 0)
            or len(np.unique(views, axis=0)) != len(views)):
        raise ValueError("camera views need distinct finite azimuth, radius and height rows")
    width, height = matrix["resolution"]
    if (not 1 <= width <= 640 or not 1 <= height <= 480
            or not 0 < matrix["fovy_deg"] < 180 or not 0 < matrix["oracle_spacing_m"]
            or type(matrix["candidate_stamp_ns"]) is not int or matrix["candidate_stamp_ns"] <= 0):
        raise ValueError("invalid capture resolution, field of view, oracle spacing, or timestamp")
    ids = [case["id"] for case in matrix["cases"]]
    if len(set(ids)) != len(ids) or not all(re.fullmatch(r"[a-z0-9_]+", case_id) for case_id in ids):
        raise ValueError("case IDs must be unique path-safe names")
    for case in matrix["cases"]:
        lower, upper = np.asarray([case["roi_lower_m"], case["roi_upper_m"]], dtype=float)
        if (case["split"] not in ("development", "holdout") or not case["target"]
                or not np.isfinite([lower, upper]).all() or lower.shape != (3,) or np.any(lower >= upper)):
            raise ValueError(f"invalid target or task ROI for {case['id']}")
    return matrix


def calibration_digest(matrix):
    fields = ("resolution", "fovy_deg", "camera_aim_m", "camera_views")
    return sha256(json_bytes({key: matrix[key] for key in fields})).hexdigest()


def build_scene(matrix, case):
    root = ET.fromstring("""
        <mujoco model="spec40_static_fixture">
          <compiler angle="radian"/>
          <visual>
            <global offwidth="640" offheight="480"/>
            <map znear="0.01" zfar="4"/>
          </visual>
          <statistic center="0 0 .10" extent="1"/>
          <default><geom contype="0" conaffinity="0"/></default>
          <worldbody>
            <light name="key" pos="-.2 -.3 1.1" dir=".15 .2 -1"
                   diffuse=".82 .82 .82" directional="true" castshadow="false"/>
            <light name="fill" pos=".35 .3 .8" dir="-.2 -.2 -1"
                   diffuse=".38 .38 .38" directional="true" castshadow="false"/>
            <geom name="table" type="box" pos="0 0 -.022" size=".42 .40 .022" rgba=".63 .58 .52 1"/>
          </worldbody>
        </mujoco>
    """)
    world = root.find("worldbody")
    # The common renderer uses this fixed camera's frustum and substitutes each calibrated optical pose.
    ET.SubElement(world, "camera", name="oracle_rgbd", pos="0 -.48 .30", fovy=str(matrix["fovy_deg"]))
    for group, color in (("target", TARGET_COLOR), ("occluders", OCCLUDER_COLOR)):
        for index, item in enumerate(case[group]):
            attrs = {}
            if "euler" in item:
                attrs["euler"] = " ".join(str(angle) for angle in item["euler"])
            geom(world, f"{group}_{index}", item["type"], item["size"], item["pos"], color, **attrs)
    xml = ET.tostring(root, encoding="utf-8")
    model = mj.MjModel.from_xml_string(xml.decode("utf-8"))
    data = mj.MjData(model)
    data.time = matrix["candidate_stamp_ns"] / 1e9
    mj.mj_forward(model, data)
    target_geoms = tuple(model.geom(f"target_{index}").id for index in range(len(case["target"])))
    version = sha256(xml + json_bytes(case) + calibration_digest(matrix).encode("ascii")).hexdigest()
    return CaptureScene(model, data, xml, target_geoms, version)


def public_manifest(matrix, case, scene_version):
    width, height = matrix["resolution"]
    focal = height / (2 * np.tan(np.deg2rad(matrix["fovy_deg"]) / 2))
    intrinsics = dict(width=width, height=height, fx=focal, fy=focal, cx=(width - 1) / 2, cy=(height - 1) / 2)
    lower, upper = case.get("camera_workcell_m", ((-.62, -.62, .14), (.62, .62, .57)))
    aim = np.asarray(matrix["camera_aim_m"], dtype=float)
    candidates = []
    for index, view in enumerate(matrix["camera_views"]):
        pose = camera_pose(aim, *view)
        endpoint = pose[:3, 3]
        candidates.append({
            "candidate_id": f"view-{index:02d}",
            "optical_to_world": pose.tolist(),
            "intrinsics": intrinsics,
            "feasible": bool(np.all((endpoint >= lower) & (endpoint <= upper))),
        })
    if not candidates[0]["feasible"]:
        raise ValueError(f"initial camera is outside the simulated workcell for {case['id']}")
    return {
        "schema_version": "spec40-manifest-1",
        "case_id": case["id"], "split": case["split"],
        "target_id": case["target_id"], "target_label": case["target_label"],
        "roi_lower_m": case["roi_lower_m"], "roi_upper_m": case["roi_upper_m"],
        "scene_version": scene_version, "calibration": calibration_digest(matrix),
        "initial_candidate_id": candidates[0]["candidate_id"], "candidates": candidates,
        "fixed_order": [row["candidate_id"] for row in candidates],
        "feasibility_scope": "simulated_endpoint_exclusion", "observation_cost_units": 1,
    }


def oracle_surface(scene, spacing_m):
    """Sample the target's primitive-union signed distance, independent of any RGB-D."""
    model, data = scene.model, scene.data
    empty = np.empty((0, 3))
    bounds = [primitive_truth(model, data, geom_id, empty)[1:] for geom_id in scene.target_geoms]
    tolerance = np.sqrt(3) * spacing_m / 2
    lower = np.min([bound[0] for bound in bounds], axis=0) - tolerance
    upper = np.max([bound[1] for bound in bounds], axis=0) + tolerance
    axes = [np.arange(lo, hi + spacing_m, spacing_m) for lo, hi in zip(lower, upper)]
    samples = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    distance = np.min([primitive_truth(model, data, geom_id, samples)[0]
                       for geom_id in scene.target_geoms], axis=0)
    return samples[np.abs(distance) <= tolerance]


def capture_case(output, matrix, case):
    scene = build_scene(matrix, case)
    manifest = public_manifest(matrix, case, scene.version)
    for name in ("observations", "fixtures", "oracle"):
        (output / name).mkdir(parents=True)
    write_json(output / "manifest.json", manifest)
    (output / "oracle" / "scene.xml").write_bytes(scene.xml)
    spacing = matrix["oracle_spacing_m"]
    surface = oracle_surface(scene, spacing)
    np.savez_compressed(output / "oracle" / "surface.npz", points_m=surface, spacing_m=spacing,
                        target_id=case["target_id"], source="independent_primitive_union_sdf")
    rng = np.random.default_rng(case["seed"])
    audit = []
    for row in manifest["candidates"]:
        candidate_id = row["candidate_id"]
        pose = np.asarray(row["optical_to_world"])
        frame, labels = render_view(scene.model, scene.data, *matrix["resolution"], candidate_id,
                                    scene.version, rng, 0., 0., evaluator=True, optical_pose=pose)
        path = output / "observations" / f"{candidate_id}.npz"
        save_observation(path, frame)
        digest = sha256(path.read_bytes()).hexdigest()
        mask = mask_for_geoms(labels, scene.target_geoms)
        np.savez_compressed(output / "fixtures" / path.name, source="oracle_fixture", mask=mask,
                            observation_sha256=digest, target_id=case["target_id"], target_label=case["target_label"])
        audit.append({"candidate_id": candidate_id, "valid_target_pixels": int(np.count_nonzero(mask & frame.valid)),
                      "valid_depth_pixels": int(np.count_nonzero(frame.valid)), "observation_sha256": digest})
    write_json(output / "oracle" / "capture_audit.json", {
        "target_reference_points": len(surface), "reference_spacing_m": spacing, "observations": audit,
    })


def capture(output, matrix_path, split):
    matrix = load_matrix(matrix_path)
    cases = [case for case in matrix["cases"] if case["split"] == split]
    if not cases:
        raise ValueError(f"no cases for capture split {split}")
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "capture_metadata.json", {
        "schema_version": matrix["schema_version"], "split": split, "mujoco_version": mj.__version__,
        "source_matrix_sha256": sha256(matrix_path.read_bytes()).hexdigest(),
        "candidate_stamp_ns": matrix["candidate_stamp_ns"], "case_ids": [case["id"] for case in cases],
    })
    for case in cases:
        capture_case(output / case["id"], matrix, case)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--matrix", type=Path, default=CONFIG)
    parser.add_argument("--split", choices=("development", "holdout"), required=True)
    args = parser.parse_args()
    capture(args.output, args.matrix, args.split)


if __name__ == "__main__":
    main()
