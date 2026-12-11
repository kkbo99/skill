"""Render the two actual reviewer views and bind them to each frozen V4 mask."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

from scripts.perception.sem44_qwen import digest
from scripts.perception.sem44_review import review_requests
from scripts.perception.sem44_joint import read_rows
from dexdemo.perception.rgbd import array_digest


def render(scene, mask):
    if (
        mask.dtype != bool
        or mask.shape != (scene.height, scene.width)
        or not mask.any()
    ):
        raise ValueError("invalid original-frame candidate")
    y, x = np.nonzero(mask)
    x0, y0, x1, y1 = int(x.min()), int(y.min()), int(x.max()) + 1, int(y.max()) + 1
    pad_x, pad_y = max(8, (x1 - x0 + 1) // 2), max(8, (y1 - y0 + 1) // 2)
    box = [
        max(0, x0 - pad_x),
        max(0, y0 - pad_y),
        min(scene.width, x1 + pad_x),
        min(scene.height, y1 + pad_y),
    ]
    fill = Image.fromarray(mask.astype(np.uint8) * 255)
    outline = np.asarray(fill.filter(ImageFilter.MaxFilter(5))) > 0
    opacity = Image.fromarray(
        np.where(mask, 24, np.where(outline, 224, 0)).astype(np.uint8)
    )
    marked = Image.composite(
        Image.new("RGB", scene.size, (0, 255, 255)), scene, opacity
    )
    return [(marked, [0, 0, scene.width, scene.height]), (marked.crop(box), box)]


def build(inputs, joint, output):
    requests = review_requests(inputs, joint)
    rows = read_rows(joint / "rows.jsonl")
    output.mkdir(parents=True, exist_ok=False)
    with (output / "requests.jsonl").open("x") as ledger:
        for request in requests:
            row = rows[request["request_id"]]
            with np.load(joint / row["file"], allow_pickle=False) as artifact:
                mask = artifact["masks"][request["mask_index"]]
            if array_digest(mask) != request["mask_digest"]:
                raise ValueError("mask digest changed")
            with Image.open(request["image"]) as original:
                images = render(original.convert("RGB"), mask)
            views = []
            for i, (im, box) in enumerate(images):
                path = output / f"{request['id']}-{i}.png"
                im.save(path)
                views.append(
                    dict(
                        index=i,
                        file=path.name,
                        sha256=digest(path),
                        original_box_xyxy=box,
                        size=list(im.size),
                        rgb_sha256=sha256(im.tobytes()).hexdigest(),
                    )
                )
            data = {
                k: request[k]
                for k in (
                    "id",
                    "request_id",
                    "mask_index",
                    "mask_digest",
                    "query",
                    "image_sha256",
                    "width",
                    "height",
                    "bbox_xyxy",
                )
            }
            data.update(
                views=views,
                mask_artifact_sha256=row["sha256"],
                style="cyan-fill24-outer2-alpha224-v1",
            )
            ledger.write(json.dumps(data) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("inputs", "joint", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    build(args.inputs, args.joint, args.output)
