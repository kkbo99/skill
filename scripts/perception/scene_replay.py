"""Run scene geometry from paired observations and explicit mask artifacts."""
import argparse
from dataclasses import asdict
from hashlib import sha256
from html import escape
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from dexdemo.core.task_spec import TaskSpec
from dexdemo.perception.geometry import DEFAULT_DEPTH_RANGE, DepthRange, Surface
from dexdemo.perception.rgbd import load_observation
from dexdemo.perception.semantic_observation import load_semantic_observation
from dexdemo.perception.scene_geometry import (
    GEOMETRY_EVIDENCE_SCHEMA, InstanceMask, SceneGeometry, geometry_version,
)
from scripts.perception.reconstruct import observation_pairs


COLORS = ((201, 171, 41), (104, 117, 234), (105, 172, 65), (192, 95, 201), (30, 140, 250))


def read_masks(path, observation, source, *, frame=None, calibration=None):
    if source == "semantic_prediction":
        if not calibration:
            raise ValueError("semantic source requires the acquisition calibration")
        try:
            evidence = load_semantic_observation(path)
        except ValueError as error:
            raise ValueError("semantic source requires predictor-ingress evidence") from error
        if evidence.provenance.config.get("schema") == "sem45-astra-box-1":
            raise ValueError("Astra capture requires operator-approved semantic replay")
        return evidence.to_instance_masks(frame if frame is not None else load_observation(observation), calibration)
    digest = sha256(observation.read_bytes()).hexdigest()
    with np.load(path, allow_pickle=False) as record:
        if set(record.files) != {"source", "observation_sha256", "masks", "labels", "local_ids"}:
            raise ValueError("invalid scene mask bundle")
        if record["source"].item() != source or record["observation_sha256"].item() != digest:
            raise ValueError("mask bundle does not match observation and source")
        masks, labels, ids = record["masks"], record["labels"], record["local_ids"]
        if (masks.ndim != 3 or masks.dtype != bool or labels.dtype.kind != "U" or ids.dtype.kind != "U"
                or labels.shape != (len(masks),) or ids.shape != labels.shape):
            raise ValueError("invalid scene mask arrays")
        return [InstanceMask(str(label), str(identity), mask)
                for label, identity, mask in zip(labels, ids, masks)]


def save_png(path, pixels):
    if not cv2.imwrite(str(path), pixels):
        raise OSError(f"cannot write {path}")


def view_panel(frame, masks, color_by_id):
    rgb = cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2BGR)
    overlay = rgb.copy()
    for item in masks:
        overlay[item.mask] = .58 * overlay[item.mask] + .42 * np.asarray(
            color_by_id.get(item.local_id, (118, 118, 118)))
    d = np.zeros(frame.valid.shape, np.uint8)
    d[frame.valid] = np.clip(frame.depth_m[frame.valid] * 255 / 1.3, 0, 255).astype(np.uint8)
    depth = cv2.applyColorMap(d, cv2.COLORMAP_VIRIDIS)
    depth[~frame.valid] = 0
    return np.hstack((rgb, depth, overlay))


def write_snapshot(output, frame, task, elapsed_ms, backend, *, depth_ranges_m=None):
    nodes = []
    image = np.full((430, 640, 3), (244, 241, 233), np.uint8)
    for mark in range(60, 641, 65):
        cv2.line(image, (mark, 14), (mark, 405), (219, 217, 210), 1)
    for mark in range(16, 421, 65):
        cv2.line(image, (42, mark), (623, mark), (219, 217, 210), 1)
    visible = [n.observed.xyz_m for n in frame.nodes if n.status == "visible"]
    points = np.concatenate(visible) if visible else np.empty((0, 3))
    center = (points.min(axis=0) + points.max(axis=0))[:2] / 2 if len(points) else np.zeros(2)
    scale = min(650., 370. / max(np.ptp(points[:, :2], axis=0).max(), .2)) if len(points) else 650.
    for i, node in enumerate(frame.nodes):
        points = node.observed.xyz_m
        filename = f"node-{i:03d}.npz"
        np.savez_compressed(output / filename, visible_xyz_m=points, visible_normals=node.observed.normals,
                            visible_uv=node.observed.uv, task_xyz_m=node.task_xyz_m)
        centroid = np.median(points, axis=0)
        if node.status == "visible":
            screen = ((points[:, :2] - center) * [scale, -scale] + [320, 205]).astype(int)
            color = COLORS[i % len(COLORS)]
            for loc in screen:
                cv2.circle(image, tuple(loc), 1, color, -1)
            anchor = ((centroid[:2] - center) * [scale, -scale] + [320, 205]).astype(int)
            title = node.state.instance.encode("ascii", "replace").decode()
            cv2.putText(image, title, tuple(anchor + [4, -4]), cv2.FONT_HERSHEY_SIMPLEX,
                        .43, (41, 35, 29), 1, cv2.LINE_AA)
        nodes.append(dict(label=node.label, state=node.state.model_dump(mode="json", exclude_none=True),
                          status=node.status, views=node.views, view_ids=node.view_ids, cloud=filename,
                          visible_centroid_m=centroid.tolist(), visible_span_m=np.ptp(points, axis=0).tolist(),
                          visible_points=len(points), normals=int(np.isfinite(node.observed.normals).all(axis=1).sum()),
                          observed_stamp_ns=node.observed.stamp_ns,
                          mask_depth_fraction=node.observed.valid_fraction, task_voxels=len(node.task_xyz_m),
                          fusion_rejection=node.fusion_rejection))
    cv2.putText(image, "Observed base-plane projection (X right, Y up)", (40, 420),
                cv2.FONT_HERSHEY_SIMPLEX, .46, (41, 35, 29), 1, cv2.LINE_AA)
    cv2.line(image, (512, 396), (512 + int(.1 * scale), 396), (41, 35, 29), 2)
    cv2.putText(image, "100 mm", (512, 390), cv2.FONT_HERSHEY_SIMPLEX,
                .40, (41, 35, 29), 1, cv2.LINE_AA)
    save_png(output / "geometry.png", image)
    report = dict(schema="perception-scene-1", geometry_evidence_schema=GEOMETRY_EVIDENCE_SCHEMA, base=frame.base, clock=frame.clock,
                  scene_version=frame.scene_version, stamp_ns=frame.stamp_ns, source=frame.source,
                  nodes=nodes, edges=frame.edges, stereo=frame.stereo, rejections=frame.rejections,
                  geometry_ms=elapsed_ms, surface_backend=backend,
                  arch01=dict(task=task.model_dump(mode="json"),
                              candidate_objects=[],
                              readiness=("occupancy_evidence_required" if frame.source == "semantic_prediction"
                                         else "fixture_only")))
    if depth_ranges_m is not None:
        report["depth_ranges_m"] = depth_ranges_m
    (output / "graph.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


def verify_geometry_evidence(graph, node, cloud):
    """Check a published point cloud against a trusted scene record and version."""
    if graph.get("geometry_evidence_schema") != GEOMETRY_EVIDENCE_SCHEMA:
        raise ValueError("unsupported geometry evidence schema")
    with np.load(cloud, allow_pickle=False) as arrays:
        if set(arrays.files) != {"visible_xyz_m", "visible_normals", "visible_uv", "task_xyz_m"}:
            raise ValueError("unexpected geometry evidence fields")
        xyz, normals, uv, task = (arrays[key] for key in
                                  ("visible_xyz_m", "visible_normals", "visible_uv", "task_xyz_m"))
    if (xyz.shape != (node["visible_points"], 3) or normals.shape != xyz.shape
            or uv.shape != (len(xyz), 2) or task.shape != (node["task_voxels"], 3)
            or any(values.dtype.kind != "f" or values.dtype.itemsize != 8 for values in (xyz, normals, task))
            or uv.dtype.kind != "i" or uv.dtype.itemsize > 8):
        raise ValueError("invalid geometry evidence arrays")
    surface = Surface(xyz, normals, uv, node["mask_depth_fraction"], graph["base"],
                      graph["clock"], graph["scene_version"], node["observed_stamp_ns"])
    if geometry_version(surface, task) != node["state"]["geometry_version"]:
        raise ValueError("geometry version mismatch")


def write_workbench(output, pages, source):
    sections = []
    for case, prefix, p in pages:
        path = f"{case}/{prefix}"
        epath = escape(path, quote=True)
        rows = "".join(
            f"<tr><th scope='row'>{escape(n['state']['instance'])}</th>"
            f"<td>{escape(n['status'])}</td><td>{escape(', '.join(n['views'])) or '—'}</td>"
            f"<td>{n['visible_points']}</td><td>{n['task_voxels']}</td>"
            f"<td>{escape(n['fusion_rejection'] or '—')}</td>"
            f"<td><a href='{epath}/{escape(n['cloud'], quote=True)}'>NPZ</a></td></tr>"
            for n in p["nodes"])
        failures = ", ".join(escape(r["reason"]) for r in p["rejections"]) or "None"
        sections.append(f"""<details{' open' if not sections else ''}><summary>{escape(case)} / {escape(prefix)}
          <span>{len(p['nodes'])} nodes · {len(p['stereo'])} matched · {len(p['rejections'])} rejected</span></summary>
          <div class="cameras">
            <figure><figcaption>Fixed · RGB / depth 0–1.3 m / mask</figcaption><img src="{epath}/fixed.png" alt="Fixed RGB, depth and mask" loading="lazy"></figure>
            <figure><figcaption>Wrist · RGB / depth 0–1.3 m / mask</figcaption><img src="{epath}/wrist.png" alt="Wrist RGB, depth and mask" loading="lazy"></figure>
          </div>
          <div class="inspection">
            <figure><figcaption>Visible point cloud · base XY</figcaption><img src="{epath}/geometry.png" alt="Top down visible points by object" loading="lazy"></figure>
            <section><div class="scroller"><table><caption>Objects and task geometry</caption>
              <thead><tr><th>Instance</th><th>Status</th><th>Views</th><th>Points</th><th>Voxels</th><th>Fusion</th><th>Data</th></tr></thead>
              <tbody>{rows or '<tr><td colspan="7">No confirmed tracks in this pair</td></tr>'}</tbody></table></div>
              <p><b>Rejections</b> {failures}</p><a href="{epath}/graph.json">Scene graph JSON</a>
            </section>
          </div></details>""")
    page = """<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Dual RGB-D workbench</title><style>
:root{color-scheme:light;--ink:#172630;--muted:#42586b;--line:#d0dbe4;--blue:#194b76;--bg:#f6f8fa}
*{box-sizing:border-box} body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 system-ui,sans-serif}
main{max-width:1280px;margin:auto;padding:28px} h1{font-size:2rem;margin:0 0 6px} header p{max-width:70ch;color:var(--muted)}
details{background:white;border:1px solid var(--line);margin-top:12px} summary{padding:13px 16px;cursor:pointer;font-weight:630}
summary span{margin-inline-start:1rem;color:var(--muted);font-weight:400} summary:hover{background:#edf4f9}
summary:focus-visible,a:focus-visible{outline:3px solid #226aa3;outline-offset:3px} a{color:var(--blue)}
.cameras,.inspection{display:grid;gap:16px;padding:0 16px 16px;grid-template-columns:repeat(2,minmax(0,1fr))}
.inspection{grid-template-columns:minmax(0, .9fr) minmax(0, 1.1fr)}
figure{margin:0} figcaption,caption{font-weight:630;text-align:left;padding-bottom:6px}
img{display:block;width:100%;height:auto;background:#e8edf0;border:1px solid var(--line)}
.scroller{overflow-x:auto} table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}
th,td{text-align:left;white-space:nowrap;padding:6px;border-bottom:1px solid var(--line)} .source{color:#21496a;font-weight:630}
@media(max-width:840px){main{padding:15px}.cameras,.inspection{grid-template-columns:1fr} summary span{display:block;margin:.25rem 0 0 1rem}}
</style></head><body><main><header><h1>Dual RGB-D workbench</h1><p class="source">SOURCE</p>
<p>Inspect calibrated captures, instance association and task-scoped visible geometry.</p></header>SECTIONS</main></body></html>"""
    label = "Oracle mask fixtures · geometry diagnostics" if source == "oracle_fixture" else source
    (output / "index.html").write_text(page.replace("SOURCE", escape(label)).replace("SECTIONS", "\n".join(sections)))


def run(observations, masks, output, task, kinds, source, *, stationary_scene=False,
        backend="numpy", depth_ranges=None, semantic_manifest=None, calibration=None):
    image_records = {}
    if source == "semantic_prediction":
        if semantic_manifest is None or not calibration:
            raise ValueError("semantic replay requires its prediction manifest and acquisition calibration")
        from scripts.perception.sem42_predict import parse_cases

        report = json.loads((masks / "report.json").read_text())
        if report["manifest_sha256"] != sha256(semantic_manifest.read_bytes()).hexdigest():
            raise ValueError("semantic replay manifest mismatch")
        for case in parse_cases(json.loads(semantic_manifest.read_text())):
            for image in case["images"]:
                key = (case["scene"], image)
                if key in image_records:
                    raise ValueError("multiple semantic entries for one capture")
                image_records[key] = case["id"]
        archived = {(item["scene"], item["image"]): item for item in report["images"]}
        if (set(archived) != set(image_records) or len(archived) != len(report["images"])
                or any(item["case"] != image_records[key] for key, item in archived.items())):
            raise ValueError("semantic replay observation index mismatch")
    if backend not in ("numpy", "open3d"):
        raise ValueError("unsupported scene surface backend")
    native = None
    if backend == "open3d":
        from dexdemo.perception.open3d_geometry import filtered_surface
        native = filtered_surface
    output.mkdir(parents=True, exist_ok=False)
    sessions = {}
    pages = []
    for folder, prefix, paths, pair in observation_pairs(observations, expected_images=
            set(image_records) if source == "semantic_prediction" else None):
        scene = folder.name
        batches = {}
        for role, path in paths.items():
            frame = getattr(pair, role)
            artifact = masks / scene / path.name
            if source == "semantic_prediction":
                key = (scene, path.stem)
                artifact = masks / image_records[key] / path.stem / "semantic.npz"
                if sha256(artifact.read_bytes()).hexdigest() != archived[key]["semantic_sha256"]:
                    raise ValueError("semantic observation artifact changed after inference")
            batches[role] = read_masks(artifact, path, source, frame=frame, calibration=calibration)
        if scene not in sessions:
            sessions[scene] = SceneGeometry(task=task, kinds=kinds, source=source, stationary_scene=stationary_scene,
                                            surface_backend=native, depth_ranges=depth_ranges)
        elapsed = perf_counter()
        frame = sessions[scene].update(pair, batches["fixed"], batches["wrist"], source=source)
        elapsed_ms = 1e3 * (perf_counter() - elapsed)
        stage = output / scene / prefix
        stage.mkdir(parents=True)
        for role in ("fixed", "wrist"):
            colors = {key: COLORS[i % len(COLORS)] for i, node in enumerate(frame.nodes)
                      for camera, key in zip(node.views, node.view_ids) if camera == role}
            save_png(stage / f"{role}.png", view_panel(getattr(pair, role), batches[role], colors))
        depth_config = sessions[scene].depth_ranges
        ranges = {camera: asdict(depth_config.get(camera, DEFAULT_DEPTH_RANGE))
                  for camera in (pair.fixed.camera, pair.wrist.camera)}
        graph = write_snapshot(stage, frame, task, elapsed_ms, backend, depth_ranges_m=ranges)
        pages.append((scene, prefix, graph))
    write_workbench(output, pages, source)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observations", type=Path)
    parser.add_argument("masks", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--task", required=True, type=Path)
    parser.add_argument("--kinds", required=True, type=Path)
    parser.add_argument("--stationary-scene", action="store_true")
    parser.add_argument("--depth-ranges", type=Path, help="JSON camera names mapped to min_m and max_m")
    parser.add_argument("--backend", choices=("numpy", "open3d"), default="numpy")
    parser.add_argument("--source", choices=("semantic_prediction", "oracle_fixture", "test_fixture"),
                        default="semantic_prediction")
    parser.add_argument("--semantic-manifest", type=Path)
    parser.add_argument("--calibration")
    args = parser.parse_args()
    ranges = None
    if args.depth_ranges is not None:
        ranges = {camera: DepthRange(**limits)
                  for camera, limits in json.loads(args.depth_ranges.read_text()).items()}
    run(args.observations, args.masks, args.output, TaskSpec.model_validate_json(args.task.read_text()),
        json.loads(args.kinds.read_text()), args.source, stationary_scene=args.stationary_scene, backend=args.backend, depth_ranges=ranges,
        semantic_manifest=args.semantic_manifest, calibration=args.calibration)


if __name__ == "__main__":
    main()
