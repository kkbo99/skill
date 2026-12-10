"""Associate Astra boxes to original SAM masks. This RGB-only stage consumes no labels."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from dexdemo.perception.rgbd import array_digest
from dexdemo.perception.semantic_observation import SemanticDetection
from dexdemo.perception.semantic_association import associate_boxes
from scripts.perception.sem42_diagnostics import normalized_box
from scripts.perception.sem42_predict import CHECKPOINT_SHA256, META_REVISION, POLICY, checksum
from scripts.perception.sem53_astra import MODEL, PLAN_HASH, validate, verify


def candidates(row, root, boxes):
    """Recover the exact native plane and the contributing proposals for each E0 representative."""
    returned = {}
    planes = {}
    decisions = row["result"]["decisions"]
    for call in row["result"]["calls"]:
        if call["status"] != "returned":
            raise ValueError("incomplete SAM call")
        if not call["terminal"]:
            continue
        pid = call["proposal_id"]
        if pid not in boxes or call["step"] != "box":
            raise ValueError("unbound terminal box prompt")
        expected = normalized_box(boxes[pid], (row["height"], row["width"]))
        if tuple(call["prompt"]) != expected:
            raise ValueError("SAM box differs from source proposal")
        path = (root / call["artifact"]).resolve()
        if not path.is_relative_to(root.resolve()) or checksum(path) != call["sha256"]:
            raise ValueError("native return mismatch")
        with np.load(path, allow_pickle=False) as raw:
            for item in call["returns"]:
                mid, index = item["mask_id"], item["index"]
                mask = raw["masks"][index]
                if (mid in returned or mask.dtype != bool or mask.shape != (row["height"],row["width"])
                        or array_digest(mask) != item["mask_digest"] or float(raw["scores"][index]) != item["score"]):
                    raise ValueError("mask score, identity or original pixels changed")
                returned[mid] = dict(mask_id=mid, native_index=index, call_id=call["call_id"],
                                     proposal_id=call["proposal_id"], file=call["artifact"], sha256=call["sha256"],
                                     mask_digest=item["mask_digest"], sam_score=item["score"])
                if decisions[mid]["reason"]=="kept_for_diagnosis":
                    planes[mid] = mask
    if set(returned)!=set(decisions):
        raise ValueError("missing terminal SAM return")
    lineage = {mid: dict(native=returned[mid], sources=[returned[s] for s in decisions[mid]["sources"]])
               for mid in planes}
    return planes, lineage


def bind(row, api_path):
    raw = verify(api_path.read_bytes(),row["api_sha256"])
    api = json.loads(raw)
    if (row["image_index"] != 0 or api["arm"] != "box" or row["arm"]!="box"
            or api["image_inputs"] != [row["image_sha256"]]
            or any(api[f]!=row[f] for f in ("id","query","image_sha256"))
            or row["api_status"] != api["status"]):
        raise ValueError("locator request binding mismatch")
    if api["status"]!="completed":
        if row["proposals"]:
            raise ValueError("failed API response with proposals")
        return {}
    if api["model"]!=MODEL or api["raw"]["model"]!=MODEL or api["raw"]["status"]!="completed":
        raise ValueError("unexpected locator model or incomplete response")
    text = "".join(p["text"] for item in api["raw"]["output"] if item["type"]=="message"
                   for p in item["content"] if p["type"]=="output_text")
    parsed = validate(json.loads(text),"box",row["width"],row["height"])
    proposals = [p | dict(proposal_id=f"{row['id']}-box-p{i}") for i,p in enumerate(parsed["instances"])]
    if parsed!=api["parsed"] or row["locator_status"]!=parsed["status"] or proposals!=row["proposals"]:
        raise ValueError("proposals differ from raw response")
    return {p["proposal_id"]:p["coordinates"] for p in proposals}


def apply(row, root, api_path, thresholds):
    boxes = bind(row,api_path)
    planes, lineage = candidates(row,root,boxes)
    start = perf_counter()
    assignments = associate_boxes(boxes,planes,thresholds)
    assoc_ms = (perf_counter()-start)*1000
    detections = {}
    for pid, decision in assignments.items():
        if decision["reason"]!="matched":
            continue
        mid = decision["mask_id"]
        mask = planes[mid]
        yy,xx = np.nonzero(mask)
        extent = (int(xx.min()),int(yy.min()),int(xx.max())+1,int(yy.max())+1)
        detections[pid] = SemanticDetection(pid,0,mask,extent,lineage[mid]["native"]["sam_score"])
    return assignments, detections, lineage, assoc_ms


def run(args):
    policy_data = args.policy.read_bytes()
    thresholds = json.loads(policy_data)["thresholds"]
    plan = json.loads(verify(args.plan.read_bytes(),PLAN_HASH))
    report = json.loads((args.sam/"report.json").read_bytes())
    if (report["schema"] != "sem53-sam-1" or report["model_revision"]!=META_REVISION or report["checkpoint_sha256"]!=CHECKPOINT_SHA256
            or report["policy"]!=POLICY or report["plan_sha256"]!=PLAN_HASH):
        raise ValueError("unexpected SAM recipe")
    records = [r for r in map(json.loads,verify((args.sam/"rows.jsonl").read_bytes(),report["rows_sha256"]).splitlines())
               if r["arm"]=="box"]
    if [r["id"] for r in records]!=[q["id"] for q in plan["queries"]]:
        raise ValueError("incomplete or reordered C1 queries")
    args.output.mkdir(parents=True,exist_ok=False)
    with (args.output/"rows.jsonl").open("x") as stream:
        for row, req in zip(records,plan["queries"],strict=True):
            if any(req[k]!=row[k] for k in req):
                raise ValueError("unexpected input query")
            assignments, detections, lineage, ms = apply(row,args.sam,args.api/("box-"+row["id"]+".json"),thresholds)
            path = args.output/(row["id"]+".npz")
            np.savez_compressed(path,**{pid:d.mask for pid,d in detections.items()})
            stored = dict(id=row["id"], query=row["query"], image_sha256=row["image_sha256"], image_index=0,
                          api_sha256=row["api_sha256"], api_status=row["api_status"], locator_status=row["locator_status"],
                          sam_status=row["result"]["status"], parent_instance="unverified", scope="rgb_instance_diagnosis",
                          proposals=row["proposals"], lineage=lineage, assignments=assignments,
                          selected={k:dict(mask_id=assignments[k]["mask_id"], bbox=d.box_xyxy,
                                     score=d.score,mask_digest=d.mask_digest) for k,d in detections.items()},
                          masks_file=path.name,masks_sha256=checksum(path),association_ms=ms,
                          stage_sum_ms=row["api_seconds"]*1000+row["sam_wall_ms"]+ms)
            stream.write(json.dumps(stored,allow_nan=False)+"\n")
    (args.output/"report.json").write_text(json.dumps(dict(policy_sha256=sha256(policy_data).hexdigest(),
        rows_sha256=checksum(args.output/"rows.jsonl"),sam_report_sha256=checksum(args.sam/"report.json"),
        api_requests_added=0,cloud_cost_usd_added=0),indent=2))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for key in ("api","sam","plan","policy","output"):
        cli.add_argument("--"+key,type=Path,required=True)
    run(cli.parse_args())
