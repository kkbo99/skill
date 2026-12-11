"""Historical detector-independent transfer check, using frozen V2/V4 boxes and native SAM masks."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from dexdemo.perception.semantic_association import associate_boxes
from scripts.perception.evaluate_sem44 import artifact_masks, checked_file, key_digest, load_truth_planes, read_rows, unique
from scripts.perception.evaluate_sem49_concept import classify
from scripts.perception.sem42_predict import checksum


def main(args):
    root=args.historical
    policy=json.loads(args.policy.read_bytes())["thresholds"]
    requests=read_rows(root/"frozen/inputs/rows.jsonl")
    args.output.mkdir(parents=True,exist_ok=False)
    data={}
    for route,loc in (("v2",args.qwen),("v4",root/"artifacts/v3/candidates.jsonl")):
        folder=root/"sam"/route
        report=json.loads((folder/"report.json").read_bytes())
        if checksum(loc)!=report["proposals_sha256"]:
            raise ValueError("locator provenance mismatch")
        proposals=read_rows(loc)
        rows=read_rows(checked_file(folder,"rows.jsonl",report["rows_sha256"]))
        if rows.keys()!=proposals.keys() or rows.keys()!=requests.keys() or len(rows)!=227:
            raise ValueError("partial historical run")
        decisions={}
        for i,req in requests.items():
            row=rows[i]
            pre=proposals[i]
            if any(row[k]!=req[k] or pre[k]!=req[k] for k in ("query","image_sha256")):
                raise ValueError("wrong historical observation")
            masks=artifact_masks(row,folder,(req["height"],req["width"]))
            boxes={str(j):p["bbox_xyxy"] for j,p in enumerate(pre["candidates"])}
            assignment=associate_boxes(boxes,dict(zip(map(str,row["kept"]),masks,strict=True)),policy)
            decisions[i]=dict(id=i,image_sha256=req["image_sha256"],query=req["query"],assignments=assignment,
                              native_file=row["file"],native_sha256=row["sha256"],mapping="legacy_mapping_unavailable")
        (args.output/(route+"-decisions.json")).write_text(json.dumps(decisions))
        data[route]=(folder,rows,decisions)
    # Evaluation begins after the selection ledger has been persisted for both full runs.
    keyfile=root/"frozen/private/oracle.json"
    ks=json.loads(keyfile.read_bytes())["rows"]
    lock=json.loads(Path("config/perception/sem44-matrix-lock.json").read_bytes())
    if key_digest(ks)!=lock["key_sha256"]:
        raise ValueError("historical oracle key drift")
    keys=unique(ks)
    truths,_,_=load_truth_planes(keys,keyfile,lock,root/"flex-key-v3")
    for route,(folder,rows,decisions) in data.items():
        metrics=[]
        for i,req in requests.items():
            row=rows[i]
            masks=artifact_masks(row,folder,(req["height"],req["width"]))
            idx={str(j):m for j,m in zip(row["kept"],masks,strict=True)}
            new=[idx[a["mask_id"]] for a in decisions[i]["assignments"].values() if a["reason"]=="matched"]
            plane=truths[i]
            rec=dict(id=i,split=keys[i]["split"],scored=plane is not None,role=keys[i]["role"],label=keys[i]["label"])
            if plane is not None:
                n=len(np.unique(plane[plane>0]))
                for arm,candidates in (("baseline",masks),("associated",new)):
                    outcome=classify(candidates,plane,None,{},keys[i]["role"])
                    tp=sum(v["outcome"]=="tp" for v in outcome)
                    rec[arm]=dict(tp=tp,fp=len(candidates)-tp,fn=n-tp)
            metrics.append(rec)
        summary={}
        for split in ["all",*sorted({r["split"] for r in metrics})]:
            subset=[r for r in metrics if split=="all" or r["split"]==split]
            summary[split]=dict(rows=len(subset),scored=sum(r["scored"] for r in subset))
            for arm in ("baseline","associated"):
                counts=Counter()
                for r in subset:
                    counts.update(r.get(arm,{}))
                summary[split][arm]=dict(counts)
        (args.output/(route+"-scores.json")).write_text(json.dumps(dict(rows=metrics,summary=summary),indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("historical","qwen","policy","output"):
        p.add_argument("--"+key,type=Path,required=True)
    main(p.parse_args())
