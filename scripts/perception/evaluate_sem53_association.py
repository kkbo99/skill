"""Offline-only scoring of sealed associations. Oracle masks never enter the selector."""
import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np
from PIL import Image

from dexdemo.perception.rgbd import array_digest
from scripts.perception.evaluate_sem44 import checked_file, key_digest, load_truth_planes, read_rows, unique
from scripts.perception.evaluate_sem49_concept import classify
from scripts.perception.evaluate_sem53_sam import pair, selected, summarize, visualize
from scripts.perception.sem42_predict import checksum


def run(args):
    keyfile=args.historical/"frozen/private/oracle.json"
    keys=unique(json.loads(keyfile.read_bytes())["rows"])
    lock=json.loads(Path("config/perception/sem44-matrix-lock.json").read_bytes())
    if key_digest(list(keys.values()))!=lock["key_sha256"]:
        raise ValueError("unregistered evaluation set")
    keys={i:k for i,k in keys.items() if k["scene"]=="worker_c_c1"}
    truths,parents,_=load_truth_planes(keys,keyfile,lock,args.historical/"flex-key-v3")
    inputs=read_rows(args.historical/"frozen/inputs/rows.jsonl")
    meta=json.loads((args.e2/"report.json").read_bytes())
    if checksum(args.sam/"report.json")!=meta["sam_report_sha256"]:
        raise ValueError("different baseline run")
    decisions=read_rows(checked_file(args.e2,"rows.jsonl",meta["rows_sha256"]))
    source=checked_file(args.sam,"rows.jsonl",json.loads((args.sam/"report.json").read_bytes())["rows_sha256"])
    base=unique([r for r in map(json.loads,source.read_text().splitlines()) if r["arm"]=="box"])
    if not base.keys()==decisions.keys()==keys.keys() or len(keys)!=22:
        raise ValueError("incomplete paired C1 ledger")
    args.output.mkdir(parents=True,exist_ok=False)
    rows=[]
    for i,k in keys.items():
        r,d=base[i],decisions[i]
        if any(r[f]!=d[f] for f in ("id","api_sha256","query","image_sha256")):
            raise ValueError("different source requests")
        bm=selected(r,args.sam)
        with np.load(checked_file(args.e2,d["masks_file"],d["masks_sha256"]),allow_pickle=False) as npz:
            if set(npz.files)!=set(d["selected"]):
                raise ValueError("incorrect selection")
            am=[]
            for pid,entry in d["selected"].items():
                mask=npz[pid]
                native=d["lineage"][entry["mask_id"]]["native"]
                if array_digest(mask)!=entry["mask_digest"] or entry["mask_digest"]!=native["mask_digest"]:
                    raise ValueError("mask clipped or replaced")
                am.append(mask)
        plane=truths[i]
        parent=parents.get((k["split"],k["case"],k["view"],k["parent"]))
        others={v["label"]:truths[j] for j,v in keys.items() if v["view"]==k["view"] and
                v["label"]!=k["label"] and v["role"]!="negative"}
        before,after=[classify(m,plane,parent,others,k["role"]) for m in (bm,am)]
        rows.append(dict(id=i,label=k["label"],view=k["view"],role=k["role"],query=r["query"],
                         targets=len(np.unique(plane[plane>0])),scores=dict(e0=before,e2=after),
                         paired=pair(before,after,bm,am),
                         reasons=[v["reason"] for v in d["assignments"].values()],
                         locator=d["locator_status"],api=d["api_status"],sam=d["sam_status"],
                         association_ms=d["association_ms"],stage_sum_ms=d["stage_sum_ms"]))
        if any(v["outcome"]=="fp" for v in before) or len(am)!=len(bm):
            img=checked_file(args.historical/"frozen/inputs",inputs[i]["image"],r["image_sha256"])
            with Image.open(img) as image:
                for arm,masks in (("e0",bm),("e2",am)):
                    visualize(args.output/f"{i}-{arm}.png",image,plane,masks,f"{arm} | "+r["query"])
    def stats(subset):
        return {arm:summarize(subset,arm) for arm in ("e0","e2")}
    summary=dict(all=stats(rows),paired={k:sum(len(r["paired"][k]) for r in rows) for k in rows[0]["paired"]},
                 association_status=dict(Counter(s for r in rows for s in r["reasons"])),
                 locator=dict(Counter(r["locator"] for r in rows)),api=dict(Counter(r["api"] for r in rows)),
                 sam=dict(Counter(r["sam"] for r in rows)))
    for axis in ("view","label","role"):
        summary[axis]={v:stats([r for r in rows if r[axis]==v]) for v in sorted({r[axis] for r in rows})}
    for timing in ("association_ms","stage_sum_ms"):
        summary[timing]=dict(zip(("p50","p95"),np.percentile([r[timing] for r in rows],[50,95])))
    for name,content in (("rows",rows),("summary",summary)):
        (args.output/(name+".json")).write_text(json.dumps(content,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for key in ("sam","e2","historical","output"):
        cli.add_argument("--"+key,type=Path,required=True)
    run(cli.parse_args())
