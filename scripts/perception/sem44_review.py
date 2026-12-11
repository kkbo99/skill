"""Construct independent semantic review requests and apply their exact bound decisions."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from PIL import Image

from dexdemo.perception.grounding_evidence import ImageView
from dexdemo.perception.rgbd import array_digest
from scripts.perception.sem42_predict import checksum
from scripts.perception.sem44_joint import read_rows


def review_requests(inputs, joint_dir):
    frozen = read_rows(inputs)
    report = json.loads((joint_dir / "report.json").read_bytes())
    rows_file = joint_dir / "rows.jsonl"
    if (report["requests_sha256"] != checksum(inputs) or report["rows_sha256"] != checksum(rows_file)
            or not report["proposals_sha256"]):
        raise ValueError("review requires an intact joint prediction run")
    joint = read_rows(rows_file)
    if frozen.keys() != joint.keys():
        raise ValueError("incomplete joint prediction index")
    requests = []
    for key, request in frozen.items():
        row = joint[key]
        image = (inputs.parent / request["image"]).resolve()
        if (checksum(image), row["image_sha256"], row["query"]) != (
                request["image_sha256"], request["image_sha256"], request["query"]):
            raise ValueError("candidate image or task mismatch")
        path = (joint_dir / row["file"]).resolve()
        if not path.is_relative_to(joint_dir.resolve()) or checksum(path) != row["sha256"]:
            raise ValueError("candidate mask artifact mismatch")
        with np.load(path, allow_pickle=False) as artifact:
            for index in row["kept"]:
                mask = artifact["masks"][index]
                if mask.dtype != bool or mask.shape != (request["height"], request["width"]):
                    raise ValueError("candidate mask shape or type mismatch")
                y, x = np.nonzero(mask)
                box = [int(x.min()), int(y.min()), int(x.max())+1, int(y.max())+1]
                with Image.open(image) as original:
                    crop_digest = sha256(original.convert("RGB").crop(box).tobytes()).hexdigest()
                fingerprint = array_digest(mask)
                identity = sha256(json.dumps([key, index, fingerprint, row["sha256"]]).encode()).hexdigest()
                requests.append(dict(id=identity, mode="review", query=request["query"], image=str(image),
                                     image_sha256=row["image_sha256"], width=request["width"], height=request["height"],
                                     bbox_xyxy=box, crop_rgb_sha256=crop_digest, request_id=key, mask_index=index, mask_digest=fingerprint))
    return requests


def reviewed_masks(requests, reviews):
    if {row["id"] for row in requests} != reviews.keys():
        raise ValueError("review coverage mismatch")
    decisions = {}
    for request in requests:
        record = reviews[request["id"]]
        if any(record.get(k) != request[k] for k in ("id", "mode", "query", "image_sha256", "bbox_xyxy", "crop_rgb_sha256")):
            raise ValueError("unbound semantic review")
        size = (request["width"], request["height"])
        left, top, right, bottom = request["bbox_xyxy"]
        view = ImageView(1, size, (left, top, right, bottom), (right-left, bottom-top))
        if (record.get("image_index") != 0 or
                view.to_original(record.get("crop_image_index"), (0, 0, *view.size)) != tuple(request["bbox_xyxy"])):
            raise ValueError("review crop transform mismatch")
        decision = record.get("decision", "unknown")
        if decision not in ("yes", "no", "unknown") or (decision == "yes" and record["status"] != "yes"):
            raise ValueError("invalid review decision")
        decisions[(request["request_id"], request["mask_index"])] = decision
    return decisions


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("inputs", "joint_dir", "output"):
        p.add_argument(key, type=Path)
    args = p.parse_args()
    rows = review_requests(args.inputs, args.joint_dir)
    with args.output.open("x") as output:
        for row in rows:
            output.write(json.dumps(row) + "\n")
