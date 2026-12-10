"""Independent proposal-to-mask association within one bound image and query."""
from collections import Counter
from math import hypot, isfinite

import numpy as np

from .semantic_lineage import spatial_relation


def _pair(box, mask, bounds, policy):
    relation = spatial_relation(mask, box)
    containment = relation["mask_fraction_in_box"]
    out = dict(mask_area=relation["mask_area"], mask_bbox_xyxy=bounds, containment=containment,
               outside_ratio=None, bbox_iou=0., center_distance=None, eligible=False)
    if bounds is None:
        return out
    x1, y1, x2, y2 = box
    a, b, c, d = bounds
    intersection = max(0, min(c, x2) - max(a, x1)) * max(0, min(d, y2) - max(b, y1))
    union = (c-a)*(d-b) + (x2-x1)*(y2-y1) - intersection
    iou = intersection / union
    distance = hypot((a+c-x1-x2)/2, (b+d-y1-y2)/2) / hypot(x2-x1, y2-y1)
    eligible = (iou >= policy["min_bbox_iou"] and containment >= policy["min_containment"]
                and distance <= policy["max_center_distance"])
    out.update(outside_ratio=1-containment, bbox_iou=iou, center_distance=distance, eligible=eligible)
    return out


def associate_boxes(proposals, masks, policy):
    """Compare all representatives in one query. Return decisions and every pair's geometry.

    The caller binds native, half-open boxes and deduplicated Boolean masks to the
    same observation/query. Conflicts abstain, including a claim from an ambiguous
    proposal. Return identities refer to original, full-resolution mask arrays.
    """
    if not (0 < policy["min_bbox_iou"] <= 1 and 0 < policy["min_containment"] <= 1
            and isfinite(policy["max_center_distance"]) and policy["max_center_distance"] >= 0):
        raise ValueError("invalid spatial association thresholds")
    bounds = {}
    shape = None
    for identity, mask in masks.items():
        if mask.ndim != 2 or mask.dtype != bool or (shape is not None and shape != mask.shape):
            raise ValueError("expected same-shape native Boolean masks")
        shape = mask.shape
        ys, xs = np.nonzero(mask)
        bounds[identity] = [int(xs.min()), int(ys.min()), int(xs.max()+1), int(ys.max()+1)] if xs.size else None

    rows, claims = {}, Counter()
    for identity, box in proposals.items():
        x1, y1, x2, y2 = [float(v) for v in box]
        if not (all(map(isfinite, (x1, y1, x2, y2))) and 0 <= x1 < x2 and 0 <= y1 < y2):
            raise ValueError("invalid proposal box")
        candidates = {key: _pair((x1, y1, x2, y2), mask, bounds[key], policy) for key, mask in masks.items()}
        eligible = [key for key, pair in candidates.items() if pair["eligible"]]
        claims.update(eligible)
        reason = "no_match" if not eligible else "ambiguous" if len(eligible) > 1 else "matched"
        rows[identity] = dict(reason=reason, mask_id=eligible[0] if reason == "matched" else None,
                              candidates=candidates)
    for row in rows.values():
        if row["reason"] == "matched" and claims[row["mask_id"]] > 1:
            row.update(reason="contested", mask_id=None)
    return rows
