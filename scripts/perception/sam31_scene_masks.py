"""Bind already-recorded SAM 3.1 image results to a captured RGB-D observation."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import cv2
import numpy as np

from dexdemo.perception.rgbd import load_observation
from scripts.perception.sam31_experiment import CHECKPOINT_SHA256


def export(run, case, observation, output, mapping):
    report = json.loads((run / "report.json").read_text())
    if report["mode"] != "image" or report["checkpoint_sha256"] != CHECKPOINT_SHA256:
        raise ValueError("expected saved SAM 3.1 image inference")
    rows = [r for r in report["rows"] if r["case"] == case]
    prompts = [r["prompt"] for r in rows]
    if len(set(prompts)) != len(prompts) or not set(mapping) <= set(prompts):
        raise ValueError("ambiguous or missing recorded prompt")
    frame = load_observation(observation)
    masks, labels, ids = [], [], []
    for i, row in enumerate(rows):
        prompt = row["prompt"]
        if prompt not in mapping:
            continue
        record = run / case / f"{i:02d}"
        image = cv2.imread(str(record / "rgb.png"))
        if image is None or not np.array_equal(image[..., ::-1], frame.rgb):
            raise ValueError("SAM image does not match observation RGB")
        with np.load(record / "predictions.npz", allow_pickle=False) as p:
            expected = (row["instances"], *frame.valid.shape)
            values, numbers = p["masks"], p["ids"]
            if (values.shape != expected or values.dtype != bool
                    or numbers.tolist() != row["ids"] or len(set(numbers.tolist())) != len(numbers)):
                raise ValueError("SAM masks and IDs do not match recorded result")
            masks.extend(values)
            labels.extend([mapping[prompt]] * len(values))
            ids.extend(f"prompt-{i}:{number}" for number in numbers)
    fingerprint = sha256(observation.read_bytes()).hexdigest()
    array = np.stack(masks) if masks else np.empty((0, *frame.valid.shape), bool)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as stream:
        np.savez_compressed(stream, source="semantic_prediction", observation_sha256=fingerprint,
                            masks=array, labels=np.array(labels, dtype=str), local_ids=np.array(ids, dtype=str))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("case")
    parser.add_argument("observation", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--labels", type=Path, required=True, help="JSON mapping from recorded prompt to label")
    args = parser.parse_args()
    export(args.run, args.case, args.observation, args.output, json.loads(args.labels.read_text()))


if __name__ == "__main__":
    main()
