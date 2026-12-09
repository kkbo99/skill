"""Score saved SAM 3.1 outputs against separately held simulation labels."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from dexdemo.perception.rgbd import load_observation
from scripts.perception.evaluate import mask_metrics


SPOON = ("spoon_handle_proxy", "spoon_bowl_proxy")
TARGETS = {
    "cup": (("tool_visual",), ("second_cup_visual",)),
    "bottle": (("bottle_visual",),),
    "plate": (("plate_proxy",),),
    "spoon": (SPOON,),
    "banana": (),
    "stapler": (),
    "trash can": (("bin_shell_proxy", "lid_proxy"),),
    "trash can lid": (("lid_proxy",),),
    "bowl": (("holdout_bowl_visual",),),
}


def target_labels(oracle, prompt):
    geom_names = oracle["geom_name"]
    plane = oracle["labels"]
    labels = np.zeros(plane.shape[:2], dtype=np.int32)
    for idx, group in enumerate(TARGETS[prompt], 1):
        names = np.flatnonzero(np.isin(geom_names, group))
        labels[np.isin(plane[..., 0], names) & (plane[..., 1] == 5)] = idx
    return labels


def score_frame(path, obs_path, oracle_path, prompt):
    image = cv2.imread(str(path / "rgb.png"))
    observed = load_observation(obs_path)
    if (image is None or not np.array_equal(image[..., ::-1], observed.rgb)):
        raise ValueError("prediction image differs from the observation")
    with np.load(oracle_path, allow_pickle=False) as oracle:
        if oracle["observation_sha256"].item() != sha256(obs_path.read_bytes()).hexdigest():
            raise ValueError("Oracle digest differs from observation")
        labels = target_labels(oracle, prompt)
    with np.load(path / "predictions.npz", allow_pickle=False) as artifact:
        masks, ids = artifact["masks"], artifact["ids"]
    counts = mask_metrics(list(masks), labels)
    targets = [label for label in np.unique(labels) if label > 0]
    iou = np.zeros((len(masks), len(targets)))
    for i, predicted in enumerate(masks):
        for j, label in enumerate(targets):
            actual = labels == label
            iou[i, j] = np.count_nonzero(predicted & actual) / np.count_nonzero(predicted | actual)
    eligible = iou >= .5
    rows, cols = linear_sum_assignment(np.where(eligible, 1 + min(iou.shape) + iou, 0.), maximize=True)
    boundaries, mapping = [], {}
    kernel = np.ones((3, 3), np.uint8)
    for i, j in zip(rows, cols):
        if not eligible[i, j]:
            continue
        mapping[int(targets[j])] = int(ids[i])
        pred, target = masks[i].astype(np.uint8), (labels == targets[j]).astype(np.uint8)
        pe = pred ^ cv2.erode(pred, kernel)
        te = target ^ cv2.erode(target, kernel)
        precision = np.count_nonzero(pe & cv2.dilate(te, kernel)) / max(1, np.count_nonzero(pe))
        recall = np.count_nonzero(te & cv2.dilate(pe, kernel)) / max(1, np.count_nonzero(te))
        boundaries.append(2 * precision * recall / (precision + recall) if precision + recall else 0.)
    return dict(**counts, boundary_f_1px=boundaries, truth_to_prediction=mapping)


def require_manifest_alignment(cases, report):
    tracking = report["mode"] == "tracking"
    if tracking:
        expected = [(case["id"], index) for case in cases if case.get("tracking")
                    for index, _ in enumerate(case["images"])]
        observed = [(row["case"], row["frame"]) for row in report["rows"]]
    else:
        expected = [(case["id"], prompt) for case in cases if not case.get("tracking")
                    for prompt in case["prompts"]]
        observed = [(row["case"], row["prompt"]) for row in report["rows"]]
    if observed != expected:
        raise ValueError("result rows do not match the evaluation manifest")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("capture", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    cases = json.loads(args.manifest.read_text())["cases"]
    report = json.loads((args.run / "report.json").read_text())
    require_manifest_alignment(cases, report)
    tracking = report["mode"] == "tracking"
    results, switches = [], 0
    for case in cases:
        if bool(case.get("tracking")) != tracking:
            continue
        entries = enumerate(case["images"] if tracking else case["prompts"])
        prior_map = {}
        for index, entry in entries:
            name, prompt = ((entry, case["prompts"][0]) if tracking else (case["images"][0], entry))
            record = args.run / case["id"] / f"{index:02d}"
            archive = Path(case["scene"]) / (name + ".npz")
            if prompt not in TARGETS:
                results.append(dict(case=case["id"], prompt=prompt, reason="no independent part mask"))
                continue
            result = score_frame(record, args.capture / "observations" / archive,
                                 args.capture / "oracle" / archive, prompt)
            mapping = result["truth_to_prediction"]
            if tracking:
                switches += sum(instance in prior_map and prior_map[instance] != prediction
                                for instance, prediction in mapping.items())
                prior_map.update(mapping)
            results.append(dict(case=case["id"], prompt=prompt, image=name, **result))
    tp, fp, fn = (sum(r.get(k, 0) for r in results)
                  for k in ("true_positives", "false_positives", "false_negatives"))
    args.output.write_text(json.dumps(dict(rows=results, true_positives=tp, false_positives=fp,
                                          false_negatives=fn, id_switches=switches if tracking else None),
                                      indent=2) + "\n")


if __name__ == "__main__":
    main()
