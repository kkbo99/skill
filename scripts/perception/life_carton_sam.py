"""Class-agnostic SAM 3.1 candidates for the carton. Identity is decided later by the known shape."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from dexdemo.perception.rgbd import load_observation
from scripts.perception.sam31_experiment import meta_model, verify_checkpoint
from scripts.perception.sem42_predict import _native_arrays

PROMPTS = ("milk carton", "box", "cardboard box", "house")
MIN_SCORE, DUPLICATE_IOU, PIXELS = .05, .8, (60, 6000)
# Fixed image regions of the two calibrated cameras that cover the tableware half of the table.
REGIONS = {"third_top": (150, 330, 690, 650), "third_oblique": (380, 180, 720, 420)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("--checkpoint", type=Path, required=True)
    args = parser.parse_args()
    import torch
    from sam3.model.sam3_image_processor import Sam3Processor

    verify_checkpoint(args.checkpoint)
    output = args.capture / "candidates"
    output.mkdir()
    model = meta_model(args.checkpoint, "cuda", output / "audit.jsonl")
    processor = Sam3Processor(model.model.detector, resolution=1008, device="cuda", confidence_threshold=MIN_SCORE)
    for case in json.loads((args.capture / "manifest.json").read_text())["cases"]:
        for camera in case["images"]:
            rgb = load_observation(args.capture / "observations" / case["id"] / f"{camera}.npz").rgb
            x0, y0, x1, y1 = REGIONS[camera]
            found = []
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                state = processor.set_image(Image.fromarray(rgb[y0:y1, x0:x1].copy()))
                for prompt in PROMPTS:
                    masks, _, scores = _native_arrays(processor.set_text_prompt(prompt, state), (y1 - y0, x1 - x0))
                    for mask, score in zip(masks, scores):
                        if PIXELS[0] <= mask.sum() <= PIXELS[1]:
                            whole = np.zeros(rgb.shape[:2], bool)
                            whole[y0:y1, x0:x1] = mask
                            found.append((float(score), prompt, whole))
            kept = []
            for row in sorted(found, key=lambda r: -r[0]):
                if all((row[2] & k[2]).sum() / (row[2] | k[2]).sum() < DUPLICATE_IOU for k in kept):
                    kept.append(row)
            np.savez_compressed(output / f"{case['id']}-{camera}.npz",
                                masks=np.array([k[2] for k in kept]).reshape(-1, *rgb.shape[:2]),
                                scores=[k[0] for k in kept], prompts=[k[1] for k in kept])
            print(case["id"], camera, len(kept), flush=True)


if __name__ == "__main__":
    main()
