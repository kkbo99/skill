"""Score already sealed semantic and visible geometry evidence against held-out pixel labels."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from dexdemo.perception.geometry import reconstruct
from dexdemo.perception.rgbd import load_observation
from dexdemo.perception.semantic_observation import load_semantic_observation
from scripts.perception.sem42_predict import checksum
from scripts.perception.sem45_publish import write
from scripts.perception.sem53_astra import verify


def evaluate(pred, portable, replay, output):
    index = json.loads(verify((portable/"relative-oracle.json").read_bytes(),
                              "9d90a4bd3436601ccca43b34bf3a672c2f20fb3d07bea547358f37b95d6f0288"))
    labels = {r["id"]:r for r in index["rows"]}
    consumption = json.loads((replay/"consumption.json").read_bytes())
    results = []
    for entry in json.loads((pred/"manifest.json").read_bytes())["rows"]:
        rid = entry["case"]
        key = labels[rid]
        path = pred/(rid+".npz")
        if checksum(path) != entry["semantic_sha256"]:
            raise ValueError("semantic artifact changed before evaluation")
        obs = load_semantic_observation(path)
        query, = obs.queries
        if query.prompt == "plate":
            outcome = "planning_exported" if consumption["read_only"] else "planning_rejected"
        elif query.label == "dishcloth":
            outcome = "depth_ownership_unverified"
        elif query.role == "part":
            outcome = "parent_instance_unverified"
        elif query.role == "negative":
            outcome = "negative_query"
        elif query.label == "plate":
            outcome = "synonym_not_a_distinct_physical_instance"
        else:
            outcome = "outside_reviewed_geometry_scope"
        row = dict(request=rid, view=key["view"], outcome=outcome, detections=len(obs.detections))
        if query.label == "dishcloth":
            oracle_path = portable/key["oracle"]
            if checksum(oracle_path) != key["oracle_sha256"]:
                raise ValueError("different surface-ownership reference")
            with np.load(oracle_path, allow_pickle=False) as oracle:
                table_id, = np.flatnonzero(oracle["geom_name"] == "tabletop")
                segmentation = oracle["labels"]
                tabletop = (segmentation[..., 0] == table_id) & (segmentation[..., 1] == 5)
                row["tabletop_fractions"] = [float(tabletop[d.mask].mean()) for d in obs.detections]
        if query.prompt == "plate":
            camera = obs.binding.camera
            truth_path = portable/"frozen/private"/key["truth"]
            if checksum(truth_path) != key["truth_sha256"]:
                raise ValueError("invalid reference plane")
            with np.load(truth_path, allow_pickle=False) as data:
                truth = data["instances"] > 0
            frame = load_observation(portable/key["observation"])
            reference = reconstruct(frame,truth)
            with np.load(replay/(camera+".npz"), allow_pickle=False) as data:
                uv, points, normals = (data[k] for k in ("uv","xyz_m","normals"))
                if not np.array_equal(obs.detections[0].mask,data["mask"]):
                    raise ValueError("different replay mask")
            correct = truth[uv[:,1],uv[:,0]]
            distances, nearest = cKDTree(reference.xyz_m).query(points)
            reference_normals = reference.normals[nearest]
            both = np.isfinite(normals).all(1) & np.isfinite(reference_normals).all(1)
            cosine = np.sum(normals[both]*reference_normals[both],axis=1)
            row.update(points=len(points), background_fraction=float(1-correct.mean()),
                       visible_surface_coverage=float(correct.sum()/len(reference.xyz_m)),
                       center_error_m=float(np.linalg.norm(points.mean(0)-reference.xyz_m.mean(0))),
                       reference_surface_p95_m=float(np.percentile(distances,95)),
                       normal_fraction=float(np.isfinite(normals).all(1).mean()),
                       paired_normals=int(both.sum()),
                       reference_normal_p95_deg=float(np.percentile(np.degrees(np.arccos(np.clip(cosine,-1,1))),95)))
        results.append(row)
    write(output,dict(reference="Oracle instance pixels with the same acquisition depth; conditional surface errors",
                      rows=results, total=len(results), exported=sum(r["outcome"]=="planning_exported" for r in results)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("pred","portable","replay","output"):
        parser.add_argument("--"+name,type=Path,required=True)
    evaluate(**vars(parser.parse_args()))
