"""Pair the two frozen C1 runs by request, source image, prompt and native SAM return."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from scripts.perception.evaluate_sem53_sam import pair, selected
from scripts.perception.sem53_astra import ZONE_CONTEXT
from scripts.perception.sem53_usage import tokens


def load(path):
    return json.loads(path.read_bytes())


def sam_outputs(paths):
    result = {}
    for path in paths:
        data = (path / "rows.jsonl").read_bytes()
        if sha256(data).hexdigest() != load(path / "report.json")["rows_sha256"]:
            raise ValueError("SAM ledger changed")
        for row in map(json.loads, data.splitlines()):
            result[row["id"],row["arm"]] = (row, path)
    return result


def compare(original, zones):
    baseline = sam_outputs([original/"sam/point-out",original/"sam/box-out"])
    experiment = sam_outputs([zones/"sam"])
    a, b = [load(p) for p in (original/"sam/final/rows.json",zones/"score/rows.json")]
    changes = []
    stats = Counter()
    statuses = Counter()
    for old, new in zip(a,b,strict=True):
        if (old["id"],old["targets"],old["query"]) != (new["id"],new["targets"],new["query"]):
            raise ValueError("mismatched evaluation rows")
        key = old["id"]
        for arm in ("point","point_repeat","box"):
            api_arm = "point" if arm.startswith("point") else "box"
            masks = []
            records = []
            for root, index in ((original,baseline),(zones,experiment)):
                row, path = index[key,arm]
                api = root/"api"/f"{api_arm}-{key}.json"
                if row["api_sha256"] != sha256(api.read_bytes()).hexdigest():
                    raise ValueError("SAM no longer matches API response")
                records.append(load(api))
                masks.append(selected(row,path))
            first, second = records
            if (second["prompt"] != ZONE_CONTEXT+first["prompt"] or
                any(first[k]!=second[k] for k in ("arm","id","query","image_inputs","reasoning","detail","max_output_tokens","sdk"))):
                raise ValueError("uncontrolled experimental difference")
            if arm!="point_repeat":
                statuses[second["status"]]+=1
                if "raw" in second:
                    stats.update(tokens(second["raw"]["usage"]))
            changes.append(dict(id=key,query=old["query"],arm=arm,view=old["view"],
                                **pair(old["scores"][arm],new["scores"][arm],*masks)))
    if len(changes)!=66 or sum(statuses.values())!=44:
        raise ValueError("incomplete experiment")
    return dict(usage=dict(stats),status=dict(statuses),rows=changes)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("original","zones","output"):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    args.output.write_text(json.dumps(compare(args.original,args.zones),indent=2))
