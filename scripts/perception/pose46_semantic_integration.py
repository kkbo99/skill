"""Replay Worker C's static camera export through the registered SAM and pose interfaces."""
import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path

import cv2
import numpy as np

from dexdemo.perception.rgbd import RGBDFrame, RGBDPair, load_observation, save_observation
from scripts.perception.sem42_predict import freeze_payload

CAMERAS = ("third_top", "third_oblique")
CASE = "worker_c_life"
# Task vocabulary chosen before inference. Object categories imply no contact permission.
TASKS = {"plate": "plane", "cup": "cylinder", "bowl": "circle", "milk carton": "plane"}
EXTRA_TASKS = {"bottle": "cylinder", "spoon": "line", "cloth": "plane", "box": "plane"}
MARGIN_M = .025


def checksum(path):
    return sha256(path.read_bytes()).hexdigest()


def write(path, data):
    with path.open("x") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")


def camera_record(folder, camera):
    # Coverage diagnostics in the original JSON contain simulator labels and locations.
    # Whitelist acquisition fields at import. No region or pixel labels enter the bundle.
    path = folder / f"rgbd_{camera}.json"
    raw = json.loads(path.read_bytes())
    if raw["camera"] != camera or raw["simulated"] is not True:
        raise ValueError("Worker C simulated camera export required")
    intrinsics = {key: raw["intrinsics"][key] for key in ("width", "height", "fx", "fy", "cx", "cy")}
    pose = np.array(raw["T_table_from_camera_optical"], dtype=float)
    # Worker C writes the known simulated camera matrix rounded to six decimals.
    u, _, vh = np.linalg.svd(pose[:3, :3])
    rotation = u @ vh
    if (np.linalg.det(rotation) <= 0 or np.max(abs(rotation - pose[:3, :3])) > 2e-6
            or not np.array_equal(pose[3], [0, 0, 0, 1])):
        raise ValueError("camera matrix outside six-decimal rounding envelope")
    pose[:3, :3] = rotation
    if raw["depth_unit_m"] != .001 or raw["depth_encoding"] != "uint16, 0 = invalid":
        raise ValueError("unsupported Worker C depth encoding")
    return dict(camera=camera, intrinsics=intrinsics, pose=pose.tolist(),
                depth_unit_m=raw["depth_unit_m"], depth_range_m=raw["depth_range_m"])


def prepare(source, bundle, *, vocabulary="tableware"):
    tasks = TASKS if vocabulary == "tableware" else EXTRA_TASKS
    target = bundle / "observations" / CASE
    target.mkdir(parents=True, exist_ok=False)
    records = [camera_record(source, camera) for camera in CAMERAS]
    write(bundle / "calibration.json", records)
    images = {}
    for camera in CAMERAS:
        rgb = source / f"rgbd_{camera}_color.png"
        depth = source / f"rgbd_{camera}_depth.png"
        images[camera] = dict(rgb=checksum(rgb), depth=checksum(depth))
    scene = sha256(json.dumps(images, sort_keys=True).encode()).hexdigest()
    for record in records:
        camera = record["camera"]
        bgr = cv2.imread(str(source / f"rgbd_{camera}_color.png"), cv2.IMREAD_COLOR)
        depth = cv2.imread(str(source / f"rgbd_{camera}_depth.png"), cv2.IMREAD_UNCHANGED)
        k = record["intrinsics"]
        if depth.dtype != np.uint16 or depth.shape != (k["height"], k["width"]):
            raise ValueError("invalid depth PNG or calibration dimensions")
        K = np.array([[k["fx"], 0., k["cx"]], [0., k["fy"], k["cy"]], [0., 0., 1.]])
        frame = RGBDFrame(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), depth * record["depth_unit_m"],
                          depth > 0, K, record["pose"], camera, "table", "paired-static-export",
                          0, 0, 0, scene)
        save_observation(target / f"{camera}.npz", frame)
    write(bundle / "inputs.json", images)
    manifest = bundle / "manifest.json"
    write(manifest, {"cases": [dict(id=CASE, scene=CASE, images=list(CAMERAS),
                                    prompts=[dict(text=name, label=name.replace(" ", "_"), role="object")
                                             for name in tasks])]})
    write(bundle / "frozen-policy.json", freeze_payload(manifest))


def propose(node, primitive):
    """Fixed task policies for a level tabletop. Return only points actually measured."""
    from dexdemo.core.task_spec import AffordanceRegion
    from dexdemo.perception.active_perception import TaskRegion
    from dexdemo.perception.reconstruction import digest

    measured = np.isfinite(node.observed.normals).all(axis=1)
    xyz = node.observed.xyz_m[measured]
    normals = node.observed.normals[measured]
    if len(xyz) < 12:
        raise ValueError("insufficient_region_support")
    if primitive == "plane":
        # The nearest measured surface point to the median defines a local patch.
        ids = [int(np.argmin(np.linalg.norm(xyz - np.median(xyz, axis=0), axis=1)))]
        margin = MARGIN_M
    else:
        if primitive == "circle":
            selected = xyz[:, 2] >= np.quantile(xyz[:, 2], .88)
        elif primitive == "cylinder":
            low, high = np.quantile(xyz[:, 2], [.2, .8])
            selected = (xyz[:, 2] >= low) & (xyz[:, 2] <= high)
        elif primitive == "line":
            selected = np.ones(len(xyz), bool)
        else:
            raise ValueError("unknown region policy")
        xyz, normals = xyz[selected], normals[selected]
        if len(xyz) < 12:
            raise ValueError("insufficient_region_support")
        ids = np.unique(np.r_[np.argmin(xyz, axis=0), np.argmax(xyz, axis=0)])
        margin = .003
    points = xyz[ids].tolist()
    unit_normals = normals[ids] / np.linalg.norm(normals[ids], axis=1)[:, None]
    region = AffordanceRegion(frame=node.observed.base, region=f"visible-{primitive}", action="grasp",
                              contact_policy="allowed", points_m=points, normals=unit_normals.tolist(),
                              evidence=digest("simulation-only-region-v1", node.state.geometry_version,
                                              primitive, points, unit_normals))
    return region, TaskRegion.from_affordance(region, base=node.observed.base, margin_m=margin), margin


class StaticExportEvidence:
    """Read-only publications scoped to this offline level-table simulation experiment."""
    def __init__(self, path):
        self.path = path
        self.version = checksum(path)
        self.cameras = {r["camera"]: r for r in json.loads(path.read_bytes())}
        self.calibrations = {}
        self.regions = {}

    def calibration(self, binding):
        return self.calibrations.get(binding) if checksum(self.path) == self.version else None

    def affordance(self, binding):
        return self.regions.get(binding)

    def register_calibration(self, frame, view, observation_id):
        from dexdemo.perception.active_evidence import (
            CalibratedObservation, ObservationBinding,
        )
        from dexdemo.perception.reconstruction import digest
        from dexdemo.perception.rgbd import observation_digest
        from dexdemo.perception.uncertainty import NoiseModel

        record = self.cameras[frame.camera]
        k = record["intrinsics"]
        expected_k = [[k["fx"], 0., k["cx"]], [0., k["fy"], k["cy"]], [0., 0., 1.]]
        if (frame.valid.shape != (k["height"], k["width"]) or not np.array_equal(frame.K, expected_k)
                or not np.array_equal(frame.T_base_optical, record["pose"])
                or view.observation_digest != observation_digest(frame)):
            raise ValueError("acquisition_calibration_mismatch")
        binding = ObservationBinding(self.version, frame.camera, frame.base, frame.clock,
                                     frame.scene_version, frame.times_ns, observation_id,
                                     view.observation_digest, view.mask_digest,
                                     digest(frame.K, frame.valid.shape), digest(frame.T_base_optical),
                                     frame.valid.shape[::-1])
        # Error model of the digital export: uniform one-pixel and one-depth-code bins,
        # six-decimal translation, conservative rotation rounding and fixed camera mounts.
        model = NoiseModel(np.eye(2) / 12, record["depth_unit_m"]**2 / 12,
                           np.eye(3) * 1e-12 / 12, np.eye(3) * 4e-12,
                           np.zeros((3, 3)), np.zeros((3, 3)))
        self.calibrations[binding] = CalibratedObservation(binding, "worker-c-render-quantization-v1",
                                                           self.version, model)
        return binding

    def register(self, graph, node, frame, view, observation_id, affordance, margin):
        from dexdemo.perception.active_evidence import AffordanceBinding, AffordancePublication
        from dexdemo.perception.reconstruction import digest

        binding = self.register_calibration(frame, view, observation_id)
        claim = AffordanceBinding(digest(graph._owner.task.model_dump(mode="json")), graph.stamp_ns,
                                  node.state.instance, node.state.revision, node.state.geometry_version,
                                  affordance.region, binding)
        self.regions[claim] = AffordancePublication(claim, affordance, margin)


def registered_views(bundle, predictions):
    from dexdemo.perception.semantic_observation import load_semantic_observation

    report = json.loads((predictions / "report.json").read_bytes())
    frozen = freeze_payload(bundle / "manifest.json")
    if (frozen != json.loads((bundle / "frozen-policy.json").read_bytes())
            or report.get("schema") != "sem42-run-1" or
            any(report.get(k) != v for k, v in frozen.items() if k != "schema")
            or checksum(predictions / "checkpoint-audit.jsonl") != report["checkpoint_audit_sha256"]
            or report["frozen_policy_sha256"] != checksum(bundle / "frozen-policy.json")):
        raise ValueError("SAM provenance mismatch")
    audit, = [json.loads(line) for line in (predictions / "checkpoint-audit.jsonl").read_text().splitlines()]
    validated = audit["validated"]
    if (audit["module"] != "Sam3MultiplexTrackingWithInteractivity" or validated["matched"] != 1623
            or any(validated[key] for key in ("missing", "shape_mismatch", "unexpected"))):
        raise ValueError("incomplete official checkpoint")
    manifest, = json.loads((bundle / "manifest.json").read_bytes())["cases"]
    if manifest["id"] != CASE or manifest["scene"] != CASE or manifest["images"] != list(CAMERAS):
        raise ValueError("unexpected capture index")
    labels = [p["label"] for p in manifest["prompts"]]
    images = report["images"]
    if [(r["case"], r["scene"], r["image"]) for r in images] != [(CASE, CASE, c) for c in CAMERAS]:
        raise ValueError("SAM report image index mismatch")
    if sorted((r["case"], r["scene"], r["image"], r["prompt_index"], r["prompt"]) for r in report["rows"]) != sorted(
            (CASE, CASE, c, i, p["text"]) for c in CAMERAS for i, p in enumerate(manifest["prompts"])):
        raise ValueError("SAM prompt index mismatch")
    views = {}
    calibration = checksum(bundle / "calibration.json")
    for item in images:
        camera = item["image"]
        path = predictions / CASE / camera / "semantic.npz"
        if checksum(path) != item["semantic_sha256"]:
            raise ValueError("SAM artifact mismatch")
        path_to_frame = bundle / "observations" / CASE / f"{camera}.npz"
        observation_sha256 = checksum(path_to_frame)
        if any(row["observation_sha256"] != observation_sha256 or row["calibration"] != calibration
               for row in report["rows"] if row["image"] == camera):
            raise ValueError("SAM acquisition mismatch")
        frame = load_observation(path_to_frame)
        sem = load_semantic_observation(path)
        if (sem.digest != item["semantic_digest"] or sem.provenance.weights_sha256 != frozen["checkpoint_sha256"]
                or sem.provenance.model_source != "Meta SAM 3.1 Multiplex"
                or dict(sem.provenance.config) != frozen["policy"]
                or sem.provenance.source_revision != frozen["model_revision"]
                or [(q.prompt, q.label, q.role) for q in sem.queries] !=
                   [(p["text"], p["label"], p["role"]) for p in manifest["prompts"]]):
            raise ValueError("SAM semantic record mismatch")
        views[camera] = (frame, sem.to_instance_masks(frame, calibration))
    return views, labels


def published_region(graph, node, atlas, snapshot, provider, region, affordance, margin, primitive, views):
    from dexdemo.perception.pose_evidence import estimate_region
    from dexdemo.perception.reconstruction import ReconstructionConfig, ReconstructionSession

    session = ReconstructionSession(graph._owner.task, node.state.instance, provider.version,
                                    ReconstructionConfig(), depth_ranges=graph._owner.depth_ranges)
    for view in node.view_evidence:
        frame, masks = views[view.camera_id]
        mask = next(m for m in masks if m.local_id == view.local_id)
        observation_id = f"{CASE}/{frame.camera}"
        provider.register(graph, node, frame, view, observation_id, affordance, margin)
        update = session.ingest_scene_view(graph, node, frame, mask, observation_id, stationary=True)
        if update.reason:
            raise ValueError(update.reason)
    evidence = estimate_region(graph, session, atlas, snapshot.version, region, primitive, now_ns=graph.stamp_ns)
    return evidence, session


def consume_node(graph, node, atlas, snapshot, provider, region, affordance, margin, primitive, views):
    from dexdemo.perception.pose_evidence import assess_pose

    evidence, session = published_region(graph, node, atlas, snapshot, provider, region, affordance,
                                         margin, primitive, views)
    record = evidence.consume(graph, session, atlas, region, now_ns=graph.stamp_ns)
    observables = {"circle": ("circle_center", "unoriented_normal"), "cylinder": ("axis_line", "radius"),
                   "plane": ("visible_origin", "unoriented_normal"), "line": ("visible_origin", "unoriented_axis")}
    decisions = {}
    for goal, required in (("local", observables[primitive]), ("full", ("object_center", "object_rotation"))):
        try:
            response = assess_pose(evidence, graph, session, atlas, region, [], now_ns=graph.stamp_ns,
                                   required_observables=required)
            decisions[goal] = dict(required=required, action=response.action, reasons=response.reasons)
        except ValueError as error:
            decisions[goal] = dict(required=required, action="invalidated", reasons=[str(error)])
    return dict(evidence=record, evidence_version=evidence.version, decisions=decisions)


def registered_scene(bundle, predictions, library):
    from dexdemo.core.task_spec import TaskSpec
    from dexdemo.perception.geometry import DepthRange
    from dexdemo.perception.occupancy import OccupancyConfig, OccupancyMap, ScanView
    from dexdemo.perception.octomap_backend import OctomapBackend
    from dexdemo.perception.scene_geometry import SceneGeometry

    views, labels = registered_views(bundle, predictions)
    provider = StaticExportEvidence(bundle / "calibration.json")
    task = TaskSpec(id="static-export-grasp-evaluation", action="grasp", timeout_s=1.,
                    goals=[dict(kind="held", subject=f"{label}:1", unit="bool") for label in labels])
    owner = SceneGeometry(task=task, kinds={key: "rigid" for key in labels if key != "cloth"} |
                          ({"cloth": "compliant"} if "cloth" in labels else {}), active_evidence=provider,
                          depth_ranges={c: DepthRange(*r["depth_range_m"]) for c, r in provider.cameras.items()},
                          stationary_scene=True)
    frames, batches = zip(*views.values())
    graph = owner.update(RGBDPair(*frames, 0), *batches, source="semantic_prediction")
    config = OccupancyConfig(resolution_m=.02, lower_m=(-.6, -.6, -.1), upper_m=(1.6, 1.6, 1.))
    atlas = OccupancyMap(config, OctomapBackend(config.resolution_m, library))
    snapshot = atlas.update(tuple(ScanView(f) for f in frames), calibration=provider.version, scene_graph=graph)
    return views, task, provider, graph, atlas, snapshot


def replay(bundle, predictions, output, library):
    views, task, provider, graph, atlas, snapshot = registered_scene(bundle, predictions, library)
    tasks = {key.replace(" ", "_"): value for key, value in (TASKS | EXTRA_TASKS).items()}
    rows = []
    for node in graph.nodes:
        primitive = tasks[node.label]
        row = dict(instance=node.state.instance, state=node.state.model_dump(mode="json"), primitive=primitive,
                   scene_reason=node.fusion_rejection, geometry_version=node.state.geometry_version)
        rows.append(row)
        try:
            aff, region, margin = propose(node, primitive)
            row["proposal"] = asdict(region)
            if node.fusion_rejection:
                row["rejected"] = node.fusion_rejection
                continue
            row.update(consume_node(graph, node, atlas, snapshot, provider, region, aff, margin, primitive, views))
            if primitive != "plane":
                # Independent visible-surface query; never substitutes for the task primitive.
                plane_aff, plane_region, plane_margin = propose(node, "plane")
                row["visible_surface_probe"] = consume_node(graph, node, atlas, snapshot, provider,
                    plane_region, plane_aff, plane_margin, "plane", views)
        except ValueError as error:
            row["rejected"] = str(error)
    write(output, dict(schema="pose46-sam-sim-integration-1", task=task.model_dump(mode="json"),
                       scene=graph.scene_version, calibration=provider.version, source=graph.source,
                       report_sha256=checksum(predictions / "report.json"), occupancy_version=snapshot.version,
                       camera_detections={c: [m.label for m in masks] for c, (_, masks) in views.items()},
                       stereo=graph.stereo, scene_rejections=graph.rejections, nodes=rows,
                       missing_targets=[p.subject for p in task.goals if p.subject not in {n.state.instance for n in graph.nodes}],
                       motion_authorized=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action", required=True)
    prep = subs.add_parser("prepare")
    prep.add_argument("source", type=Path)
    prep.add_argument("bundle", type=Path)
    prep.add_argument("--vocabulary", choices=("tableware", "objects"), default="tableware")
    run = subs.add_parser("replay")
    for name in ("bundle", "predictions", "output"):
        run.add_argument(name, type=Path)
    run.add_argument("--octomap-library", type=Path)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.source, args.bundle, vocabulary=args.vocabulary)
    else:
        replay(args.bundle, args.predictions, args.output, args.octomap_library)


if __name__ == "__main__":
    main()
