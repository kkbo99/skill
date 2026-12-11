"""Replay the restricted plate pair using the original acquisition clock and independent receipt."""
import argparse
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from dexdemo.core.task_spec import TaskSpec
from dexdemo.perception.geometry import reconstruct
from dexdemo.perception.occupancy import OccupancyConfig, OccupancyMap, ScanView
from dexdemo.perception.octomap_backend import OctomapBackend
from dexdemo.perception.rgbd import RGBDPair, load_observation
from dexdemo.perception.scene_geometry import SceneGeometry, filter_surface, planning_states
from dexdemo.perception.stereo_surface import cross_view_support
from dexdemo.perception.semantic_trust import load_trusted_semantic_run
from dexdemo.perception.reconstruction import ReconstructionConfig, ReconstructionSession
from scripts.perception.scene_replay import verify_geometry_evidence, write_snapshot
from scripts.perception.sem42_predict import checksum
from scripts.perception.sem45_publish import CALIBRATION, write


def export_simulated_bases(scene_xml, graph, output):
    """Transform reviewed visible samples using only static SDK mount calibration."""
    calibration = checksum(scene_xml)
    frozen = json.loads(Path("config/perception/sem44-matrix-lock.json").read_bytes())
    if graph.base != "world" or calibration != graph.scene_version or calibration != frozen["worker_c_scene_sha256"]:
        raise ValueError("simulation mount calibration differs from capture")
    root = ET.parse(scene_xml).getroot()
    for name in ("left_sdk_base", "right_sdk_base"):
        body, = root.findall(f"./worldbody/body[@name='{name}']")
        if body.find("joint") is not None or body.find("freejoint") is not None:
            raise ValueError("SDK mount is mobile")
        position = np.asarray(body.attrib["pos"].split(), dtype=float)
        w, x, y, z = map(float, body.attrib["quat"].split())
        rotation = Rotation.from_quat([x,y,z,w]).as_matrix()
        for i, node in enumerate(graph.nodes):
            points = (node.observed.xyz_m-position) @ rotation
            normals = node.observed.normals @ rotation
            np.savez_compressed(output/f"node-{i:03d}-{name}.npz", xyz_m=points, normals=normals,
                                world_R_base=rotation, world_t_base_m=position, calibration_sha256=calibration,
                                geometry_version=node.state.geometry_version, frame=name)


def replay(pred, portable, receipt, output, scene_xml, backend="numpy", resolution_m=0.03):
    start = perf_counter()
    run = load_trusted_semantic_run(pred, pred/"manifest.json", pred/"recipe.json", receipt)
    roles, frames, batches, timings = [], [], [], []
    output.mkdir(parents=True, exist_ok=False)
    for (scene, view), record in sorted(run.images.items()):
        if scene != "worker_c_c1" or view not in ("00-fixed", "00-wrist"):
            raise ValueError("unexpected capture")
        camera = view.removeprefix("00-")
        frame = load_observation(portable/"captures/worker_c/observations"/scene/(view+".npz"))
        artifact = run.load_artifact(pred/(record.case+".npz"), scene=scene, image=view)
        masks = artifact.to_instance_masks(frame, CALIBRATION)
        if frame.camera != camera or len(masks) != 1 or masks[0].label != "plate":
            raise ValueError("plate instance not unique in bound observation")
        mask = masks[0].mask
        surface = reconstruct(frame, mask)
        np.savez_compressed(output/(camera+".npz"), uv=surface.uv, xyz_m=surface.xyz_m,
                            normals=surface.normals, mask=mask, depth_m=frame.depth_m)
        Image.fromarray(frame.rgb).save(output/(camera+"-rgb.png"))
        Image.fromarray(mask).save(output/(camera+"-mask.png"))
        Image.fromarray(np.uint16(np.where(frame.valid,frame.depth_m,0)*1000)).save(output/(camera+"-depth-mm.png"))
        timing = json.loads((pred/(record.case+".json")).read_bytes())
        timings.append(dict(request=record.case, capture_ns=frame.times_ns, api_s=timing["api_seconds"],
                            sam_ms=timing["sam_ms"], semantic_digest=artifact.digest))
        roles.append(camera)
        frames.append(frame)
        batches.append(masks)
    if roles != ["fixed", "wrist"]:
        raise ValueError("missing stereo pair")
    task = TaskSpec(id="inspect-plate", action="grasp", timeout_s=1,
                    goals=[dict(kind="held", subject="plate:1", unit="bool")])
    graph_start = perf_counter()
    surface_backend = None
    if backend == "open3d":
        from dexdemo.perception.open3d_geometry import filtered_surface
        surface_backend = filtered_surface
    if backend in ("raw", "stereo"):
        def surface_backend(frame, mask):
            i = roles.index(frame.camera)
            raw = reconstruct(frame, mask)
            if backend == "raw":
                return raw
            filtered = filter_surface(raw)
            supported, reasons, delta = cross_view_support(filtered, frames[1-i],
                                                            batches[1-i][0].mask, .003)
            np.savez_compressed(output/(frame.camera+"-support.npz"), uv=supported.uv,
                                xyz_m=supported.xyz_m, normals=supported.normals, reasons=reasons,
                                depth_delta_m=delta, evaluated_uv=filtered.uv)
            return supported
    if backend == "stereo":
        # Establish a unique stereo identity on full masks before asking the opposite view for support.
        if np.linalg.norm(frames[0].T_base_optical[:3,3]-frames[1].T_base_optical[:3,3]) <= .003:
            raise ValueError("independent viewpoint required")
        pre = SceneGeometry(task=task, kinds={"plate":"rigid"})
        preliminary = pre.update(RGBDPair(*frames,20_000_000), *batches, source=pre.source)
        if len(preliminary.nodes) != 1 or len(preliminary.nodes[0].view_evidence) != 2:
            raise ValueError("unconfirmed stereo identity")
    scene = SceneGeometry(task=task, kinds={"plate":"rigid"}, surface_backend=surface_backend)
    graph = scene.update(RGBDPair(*frames,20_000_000), *batches, source=scene.source)
    graph_ms = (perf_counter()-graph_start)*1000
    write_snapshot(output, graph, task, graph_ms, backend)
    published = json.loads((output/"graph.json").read_bytes())
    for node in published["nodes"]:
        verify_geometry_evidence(published, node, output/node["cloud"])
    export_simulated_bases(scene_xml, graph, output)
    incremental = []
    for node in graph.nodes:
        session = ReconstructionSession(task, node.state.instance, CALIBRATION, ReconstructionConfig())
        for frame, batch in zip(frames, batches, strict=True):
            update = session.ingest_scene_view(graph, node, frame, batch[0], frame.camera,
                                              stationary=None, now_ns=graph.stamp_ns)
            incremental.append(dict(camera=frame.camera, reason=update.reason))
    config = OccupancyConfig(resolution_m=resolution_m)
    atlas = OccupancyMap(config, OctomapBackend(config.resolution_m))
    map_start = perf_counter()
    snap = atlas.update([ScanView(f) for f in frames], calibration=CALIBRATION, scene_graph=graph)
    map_ms = (perf_counter()-map_start)*1000
    replay_ns = graph.stamp_ns
    export_start = perf_counter()
    states = planning_states(graph, occupancy=atlas, occupancy_version=snap.version, now_ns=replay_ns)
    export_ms = (perf_counter()-export_start)*1000
    stale = {}
    for delay in (scene.max_age_ns+1, 6_610_000_000):
        try:
            planning_states(graph, occupancy=atlas, occupancy_version=snap.version, now_ns=replay_ns+delay)
        except ValueError as err:
            stale[str(delay)] = str(err)
        else:
            raise RuntimeError("delayed replay unexpectedly passed freshness validation")
    write(output/"consumption.json", dict(requests=timings, geometry_ms=graph_ms, resolution_m=resolution_m, occupancy_ms=map_ms,
          map_conflict_keys=[c.key for c in snap.entries if c.state=="conflict"], map_cells=len(snap.entries), map_conflicts=sum(c.state=="conflict" for c in snap.entries),
          elapsed_replay_ms=(perf_counter()-start)*1000, replay_clock_ns=replay_ns,
          occupancy_objects=[dict(instance=o.instance, status=o.status, keys=dict(Counter(snap.query(k) for k in o.keys))) for o in snap.objects],
          reconstruction=incremental, planning_export_ms=export_ms, occupancy_version=snap.version, stale_rejection=stale["6610000000"], stale_by_delay_ns=stale, receipt_sha256=checksum(receipt),
          read_only=[s.model_dump(mode="json") for s in states],
          view_evidence=[[asdict(v) for v in n.view_evidence] for n in graph.nodes]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("pred","portable","receipt","output","scene_xml"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--backend", choices=("numpy","open3d","raw","stereo"), default="numpy")
    parser.add_argument("--resolution-m", type=float, choices=(.02,.03), default=.03)
    replay(**vars(parser.parse_args()))
