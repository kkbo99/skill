"""Reconstruct the approved C1 request index from frozen inference-side records only."""
import argparse
import json
from pathlib import Path

from scripts.perception.sem53_astra import MODEL, PLAN_HASH, REVIEW_HASH, verify


def freeze(batch, presentations):
    requests = json.loads(verify(batch.read_bytes(), "289c4826fef428acb292cbba162785a8e34b1bb7c9a383a0a48c3373659a432d"))["rows"]
    ids = {f"r{i:04d}" for i in range(161,183)}
    queries = [{k:r[k] for k in ("id","image_sha256","width","height","query")} for r in requests if r["id"] in ids]
    reviews = map(json.loads, verify(presentations.read_bytes(),REVIEW_HASH).splitlines())
    review_ids = [r["id"] for r in reviews if r["request_id"] in ids]
    plan = dict(model=MODEL,reasoning="medium",detail="high",max_output_tokens=2048,timeout_seconds=90,max_retries=0,
                cap_usd=50,point_requests=len(queries),box_requests=len(queries),review_requests=len(review_ids),
                queries=queries,review_ids=review_ids)
    return verify(json.dumps(plan,indent=2).encode(),PLAN_HASH)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for field in ("batch","presentations","output"):
        p.add_argument(field,type=Path)
    a=p.parse_args()
    a.output.write_bytes(freeze(a.batch,a.presentations))
