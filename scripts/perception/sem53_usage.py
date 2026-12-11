"""Reconcile one frozen Astra run from Responses API usage records (standard pricing)."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from scripts.perception.sem53_astra import MODEL, PLAN_HASH, verify


def tokens(usage):
    details = usage["input_tokens_details"]
    cached = details.get("cached_tokens", 0)
    writes = details.get("cache_write_tokens_details") or {}
    short = writes.get("ttl_30m_tokens", 0)
    long = writes.get("ttl_12h_tokens", 0)
    if short + long != details.get("cache_write_tokens", 0):
        raise ValueError("unpriced cache tier")
    regular = usage["input_tokens"] - cached - short - long
    if regular < 0:
        raise ValueError("invalid token accounting")
    output = usage["output_tokens"]
    estimated = (regular*8 + cached*.4 + short*10 + long*20 + output*40)/1e6
    return dict(input=usage["input_tokens"], output=output, reasoning=usage["output_tokens_details"]["reasoning_tokens"],
                cached_input=cached, cache_write=short+long, estimated_usd=estimated)


def report(plan_path, raw_dir, smoke_path):
    plan = json.loads(verify(plan_path.read_bytes(), PLAN_HASH))
    expected = {arm+"-"+r["id"] for r in plan["queries"] for arm in ("point","box")}
    expected.update("review-"+key for key in plan["review_ids"])
    files = {p.stem:p for p in raw_dir.glob("*.json")}
    if files.keys() != expected:
        raise ValueError("incomplete request ledger")
    rows, ids = [], set()
    for name, path in sorted(files.items()):
        r = json.loads(path.read_bytes())
        if name != r["arm"]+"-"+r["id"]:
            raise ValueError("request key mismatch")
        row = dict(key=name, arm=r["arm"], status=r["status"], seconds=r["seconds"])
        if "raw" in r:
            raw = r["raw"]
            if raw["model"] != MODEL or r["request_id"] in ids or not r["request_id"]:
                raise ValueError("unexpected or duplicate response")
            ids.add(r["request_id"])
            row.update(tokens(raw["usage"]))
        rows.append(row)
    smoke = json.loads(smoke_path.read_bytes())
    rows.append(dict(key="smoke", arm="smoke", status=smoke["status"], seconds=smoke["seconds"], **tokens(smoke["usage"])))
    groups = {}
    for group in ("point","box","review","smoke","all"):
        subset = [r for r in rows if r["arm"]==group or group=="all"]
        times = [r["seconds"] for r in subset]
        total = Counter()
        for r in subset:
            total.update({k:r.get(k,0) for k in ("input","output","reasoning","cached_input","cache_write","estimated_usd")})
        groups[group] = dict(requests=len(subset), without_usage=sum("input" not in r for r in subset),
                             status=dict(Counter(r["status"] for r in subset)),
                             p50_s=float(np.median(times)), p95_s=float(np.quantile(times,.95)), **total)
    return dict(model=MODEL,billing="estimated from observed usage, standard tier, USD",groups=groups,rows=rows)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for field in ("plan","raw","smoke","output"):
        p.add_argument(field,type=Path)
    a=p.parse_args()
    a.output.write_text(json.dumps(report(a.plan,a.raw,a.smoke),indent=2))
