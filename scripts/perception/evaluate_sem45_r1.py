"""Independently grade sealed, versioned stereo outputs. No reference goes to inference."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_erosion
from scipy.spatial import cKDTree

from dexdemo.perception.geometry import reconstruct
from dexdemo.perception.rgbd import load_observation
from scripts.perception.scene_replay import verify_geometry_evidence
from scripts.perception.sem42_predict import checksum
from scripts.perception.sem45_publish import write
from scripts.perception.sem53_astra import verify


def grade(root, portable, output):
    index = json.loads(verify((portable/"relative-oracle.json").read_bytes(),
                              "9d90a4bd3436601ccca43b34bf3a672c2f20fb3d07bea547358f37b95d6f0288"))
    rows = {r["id"]:r for r in index["rows"]}
    report = []
    hits = []
    rays = json.loads((root/"rays.json").read_bytes())
    for method in ("raw","numpy","stereo"):
        for mm in ("03","02"):
            path = root/(method+"."+mm)
            graph = json.loads((path/"graph.json").read_bytes())
            node, = graph["nodes"]
            verify_geometry_evidence(graph,node,path/node["cloud"])
            with np.load(path/node["cloud"]) as z:
                xyz, uv, normals = (z[k] for k in ("visible_xyz_m","visible_uv","visible_normals"))
            mapped = np.zeros(len(uv),int)
            run = json.loads((path/"consumption.json").read_bytes())
            for cam,rid in (("fixed","r0161"),("wrist","r0172")):
                key = rows[rid]
                truth_path = portable/"frozen/private"/key["truth"]
                capture = portable/key["observation"]
                if checksum(truth_path)!=key["truth_sha256"] or checksum(capture)!=key["observation_sha256"]:
                    raise ValueError("reference digest mismatch")
                frame = load_observation(capture)
                with np.load(truth_path) as gt:
                    truth = gt["instances"]>0
                with np.load(path/(cam+".npz")) as raw:
                    original = raw["mask"]
                    image = np.full((*truth.shape,3),np.nan)
                    x,y = raw["uv"].T
                    image[y,x] = raw["xyz_m"]
                u,v = uv.T
                selected = np.all(np.isclose(image[v,u],xyz,rtol=0,atol=1e-12), axis=1)
                mapped += selected
                u,v = uv[selected].T
                pts = xyz[selected]
                correct = truth[v,u]
                ref = reconstruct(frame,truth)
                target = np.zeros_like(truth)
                x,y = ref.uv.T
                target[y,x] = True
                contour = target & ~binary_erosion(target)
                edge = contour[v,u]
                distance,_ = cKDTree(ref.xyz_m).query(pts)
                ref_edge_distance,_ = cKDTree(pts).query(ref.xyz_m[contour[y,x]])
                stats = dict(method=method, resolution_m=run["resolution_m"],camera=cam,
                    n=len(pts), correct=int(correct.sum()), target_retention=correct.sum()/(original & target).sum(),
                    contamination=1-correct.mean(), coverage=correct.sum()/target.sum(),
                    boundary_coverage=edge.sum()/contour.sum(),
                    normals_available=np.isfinite(normals[selected]).all(1).mean(),
                    surface_p95_m=np.percentile(distance,95), surface_max_m=distance.max(),
                    reference_boundary_to_observed_p95_m=np.percentile(ref_edge_distance,95),
                    geometry_version=node["state"]["geometry_version"], planning_candidates=len(run["read_only"]),
                    map_cells=run["map_cells"],map_conflicts=run["map_conflicts"],object_cells=run["occupancy_objects"],
                    geometry_ms=run["geometry_ms"],occupancy_ms=run["occupancy_ms"],
                    pixel_footprint_m=float(np.median(frame.depth_m[target])/frame.K[0,0]))
                report.append(stats)
                if method=="raw" and mm=="03" and cam=="fixed":
                    oracle = portable/key["oracle"]
                    if checksum(oracle)!=key["oracle_sha256"]:
                        raise ValueError("invalid independent segmentation")
                    with np.load(oracle) as gt:
                        ids = gt["labels"][:,:,0]
                        types = gt["labels"][:,:,1]
                        names = gt["geom_name"]
                        for h in rays["cameras"][cam]["hits"]:
                            x,y = h["source"]["uv"]
                            hits.append(dict(uv=[x,y],target=bool(truth[y,x]),seg_type=int(types[y,x]),
                                geom=str(names[ids[y,x]]) if types[y,x]==5 else None,
                                target_pixels_in_3x3=int(truth[y-1:y+2,x-1:x+2].sum()),
                                other_depth_delta_m=h["other"]["delta_m"]))
            if not np.all(mapped==1):
                raise ValueError("published point-to-camera mapping ambiguous")
    write(output,dict(rows=report, hit_ownership=hits))


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("root","portable","output"):
        p.add_argument(name,type=Path)
    grade(**vars(p.parse_args()))
