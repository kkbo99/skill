"""Native SAM return provenance and per-arm deduplication for diagnostic semantic candidates."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from .rgbd import array_digest


def spatial_relation(mask, box=None, point=None):
    if mask.ndim != 2 or mask.dtype != bool:
        raise ValueError("expected native Boolean mask")
    area = int(mask.sum())
    height, width = mask.shape
    fraction = None
    if box is not None:
        x1, y1, x2, y2 = box
        if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
            raise ValueError("invalid native exemplar")
        inside = mask[int(np.floor(y1)):int(np.ceil(y2)), int(np.floor(x1)):int(np.ceil(x2))]
        fraction = float(inside.sum() / area) if area else None
    hit = None
    if point is not None:
        x, y = point
        if not (0 <= x < width and 0 <= y < height):
            raise ValueError("invalid native point")
        hit = bool(mask[int(y), int(x)])
    return dict(mask_area=area, mask_fraction_in_box=fraction, point_in_mask=hit)


def deduplicate(returns, masks, minimum_score, duplicate_iou):
    """Keep native score order; retain every eligible source mapped to its representative."""
    if len(returns) != len(masks) or len({r["mask_id"] for r in returns}) != len(returns):
        raise ValueError("native mask identity mismatch")
    kept = []
    decisions = {}
    for index in sorted(range(len(returns)), key=lambda i: -returns[i]["score"]):
        record, mask = returns[index], masks[index]
        identity = record["mask_id"]
        if array_digest(mask) != record["mask_digest"]:
            raise ValueError("native mask digest mismatch")
        if not mask.any() or record["score"] < minimum_score:
            decisions[identity] = dict(reason="empty" if not mask.any() else "below_threshold")
            continue
        for rep in kept:
            if (mask & masks[rep]).sum() >= duplicate_iou * (mask | masks[rep]).sum():
                representative = returns[rep]["mask_id"]
                decisions[representative]["sources"].append(identity)
                decisions[identity] = dict(reason="duplicate", representative=representative)
                break
        else:
            kept.append(index)
            decisions[identity] = dict(reason="kept_for_diagnosis", sources=[identity])
    return decisions


def _checked_artifact(root, name, expected):
    path = (root / name).resolve()
    if not path.is_relative_to(root) or sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError("lineage evidence path or digest mismatch")
    return path


def resolve_concept_mask(directory, report_sha256, request_id, arm, mask_id, image_sha256, query):
    """Replay one diagnostic candidate from an externally pinned lineage report.

    The caller owns frame/recipe authorization and observation binding. This evidence
    identifies a concept return and all duplicate contributions in its own arm.
    """
    root = Path(directory).resolve()

    report = json.loads(_checked_artifact(root, "report.json", report_sha256).read_bytes())
    if report.get("schema") != "sem49-concept-lineage-1":
        raise ValueError("unsupported concept lineage version")
    rows = [json.loads(l) for l in _checked_artifact(root, "rows.jsonl", report["rows_sha256"]).read_text().splitlines()]
    selected = [r for r in rows if r["request_id"] == request_id]
    if len(selected) != 1:
        raise ValueError("ambiguous or missing request")
    row, = selected
    if (row["query"], row["image_sha256"], row["image_index"], row["query_scope"]) != (
            query, image_sha256, 0, "concept_discovery"):
        raise ValueError("query/image/scope binding mismatch")
    branches = [b for b in row["arms"] if b["arm"] == arm]
    if len(branches) != 1 or branches[0]["status"] != "evaluated":
        raise ValueError("arm missing or incomplete")
    branch, = branches
    decision = branch["decisions"].get(mask_id, {})
    if decision.get("reason") != "kept_for_diagnosis":
        raise ValueError("mask is not a selected representative")
    expected = decision["sources"]
    returned = {}
    mask = None
    for call in branch["calls"]:
        if not call["terminal"]:
            continue
        for item in call["returns"]:
            identity = item["mask_id"]
            if identity not in expected:
                continue
            path = _checked_artifact(root, call["artifact"], call["sha256"])
            with np.load(path, allow_pickle=False) as artifact:
                native = artifact["masks"][item["index"]]
            if (native.dtype != bool or list(native.shape[::-1]) != row["size_wh"]
                    or array_digest(native) != item["mask_digest"] or identity in returned):
                raise ValueError("mask content or identity mismatch")
            returned[identity] = dict(mask_id=identity, mask_digest=item["mask_digest"],
                                      call_id=call["call_id"], proposal_id=call["proposal_id"],
                                      native_index=item["index"], file=call["artifact"], sha256=call["sha256"])
            if identity == mask_id:
                mask = native
    if mask is None or len(expected) != len(set(expected)) or set(expected) != returned.keys():
        raise ValueError("incomplete deduplicated source set")
    return mask, [returned[k] for k in expected]


def resolve_legacy_mask(directory, report_sha256, request_id, mask_index, image_sha256, query):
    """Resolve one kept #44 SAM output for staged replay. Its per-proposal map is unknown."""
    root = Path(directory).resolve()

    report = json.loads(_checked_artifact(root, "report.json", report_sha256).read_bytes())
    if report.get("schema") != "sem44-sam-1" or not report.get("proposals_sha256"):
        raise ValueError("expected a legacy joint SAM run")
    rows = [json.loads(l) for l in _checked_artifact(root, "rows.jsonl", report["rows_sha256"]).read_text().splitlines()]
    rows = [r for r in rows if r["id"] == request_id]
    if len(rows) != 1 or type(mask_index) != int:
        raise ValueError("ambiguous or invalid legacy mask identity")
    r, = rows
    if r["image_sha256"] != image_sha256 or r["query"] != query or mask_index not in r["kept"]:
        raise ValueError("legacy image/query/mask binding mismatch")
    with np.load(_checked_artifact(root, r["file"], r["sha256"]), allow_pickle=False) as f:
        m = f["masks"][mask_index]
    if m.ndim != 2 or m.dtype != bool or not m.any():
        raise ValueError("invalid native legacy mask")
    return m, dict(request_id=request_id, mask_index=mask_index, mask_digest=array_digest(m),
                   file=r["file"], sha256=r["sha256"], mapping="legacy_mapping_unavailable",
                   scope="staged_replay_only")
