"""Freeze image-only requests and a separate offline evaluation key."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import cv2
import numpy as np

from dexdemo.perception.rgbd import load_observation
from scripts.perception.evaluate_sem42 import normalize_prompt, read_oracle, target_plane


CONFIG = Path("config/perception")
PROBES = [
    ("plate", "plate", "object"),
    ("flat dish used to serve a meal", "plate", "object"),
    ("trash can", "trash_can", "object"),
    ("garbage bin lid", "trash_can_lid", "part"),
    ("the hinged cover that closes the waste container", "trash_can_lid", "part"),
    ("banana peel", "banana_peel", "object"),
    ("discarded skin of a banana", "banana_peel", "object"),
    ("dishcloth", "dishcloth", "object"),
    ("fabric used to wipe the table", "dishcloth", "object"),
    ("scissors", "scissors", "negative"),
    ("a striped oven mitt", "oven_mitt", "negative"),
]


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def new_cases(layouts):
    prompts = [
        dict(text=q, label=label, role=role, parent="trash_can" if role == "part" else None)
        for q, label, role in PROBES
    ]
    return [dict(id=name, scene=name, images=["00-fixed", "00-wrist"], prompts=prompts) for name in layouts]


def new_truth(oracle, seg, names, scene, label, role):
    if role == "negative":
        if any(label in n for n in names):
            raise ValueError("negative query matches a geometry")
        return np.zeros(seg.shape[:2], dtype=np.uint8)
    if scene == "worker_c_c1":
        prefixes = {
            "plate": ["plate_1_"],
            "trash_can": ["dry_waste_bin_", "wet_waste_bin_"],
            "trash_can_lid": ["dry_waste_bin_lid_", "wet_waste_bin_lid_"],
            "banana_peel": ["banana_peel_1_"],
            "dishcloth": [],
        }
    else:
        prefixes = {
            "plate": ["porcelain_"],
            "trash_can": [("shell_", "lid_panel")],
            "trash_can_lid": ["lid_panel"],
            "banana_peel": ["peel_"],
            "dishcloth": ["dishcloth"],
        }
    truth = np.zeros(seg.shape[:2], dtype=np.uint8)
    for instance, prefix in enumerate(prefixes[label], 1):
        indices = [i for i, n in enumerate(names) if n.startswith(prefix)]
        if not indices:
            raise ValueError(f"missing geometry for {scene} {label}")
        truth[(seg[..., 1] == 5) & np.isin(seg[..., 0], indices)] = instance
    if scene == "worker_c_c1" and label in {"dishcloth", "banana_peel"}:
        with np.load(oracle, allow_pickle=False) as source:
            if label == "dishcloth":
                truth[source["cloth_visible"]] = 1
            else:
                ids = [i for i, n in enumerate(source["skin_name"]) if n.startswith("banana_peel_1_")]
                truth[(seg[..., 1] == 11) & np.isin(seg[..., 0], ids)] = 1
    return truth


def freeze(output, regression, previous, new):
    splits = [
        ("historical", regression, json.loads((CONFIG / "sam31-v1.json").read_bytes())["cases"]),
        ("development", regression, json.loads((CONFIG / "sem42-development.json").read_bytes())["cases"]),
        ("prior_holdout", previous, json.loads((CONFIG / "sem42-holdout.json").read_bytes())["cases"]),
        ("worker_c", new, new_cases(["worker_c_c1"])),
        ("independent", new, new_cases(["amber_table", "sage_table"])),
    ]
    output.mkdir(parents=True, exist_ok=False)
    public, private = output / "inputs", output / "private"
    for directory in (public / "images", private / "truth"):
        directory.mkdir(parents=True)
    batch, key, skipped, context = [], [], [], []
    for split, root, cases in splits:
        for case in cases:
            if case.get("tracking"):
                skipped.append([split, case["id"]])
                continue
            for view in case["images"]:
                rel = Path(case["scene"]) / (view + ".npz")
                obs = (root / "observations" / rel).resolve()
                oracle = (root / "oracle" / rel).resolve()
                frame = load_observation(obs)
                obs_sha = digest(obs)
                seg, names, oracle_sha = read_oracle(oracle, frame, obs_sha)
                ok, encoded = cv2.imencode(".png", frame.rgb[..., ::-1])
                if not ok:
                    raise ValueError("PNG encoding failed")
                image_sha = sha256(encoded.tobytes()).hexdigest()
                image = Path("images") / (image_sha + ".png")
                (public / image).write_bytes(encoded.tobytes())
                for i, raw in enumerate(case["prompts"]):
                    p = normalize_prompt(raw)
                    ident = f"r{len(batch):04d}"
                    batch.append(
                        dict(
                            id=ident,
                            image=str(image),
                            image_sha256=image_sha,
                            query=p["text"],
                            width=frame.rgb.shape[1],
                            height=frame.rgb.shape[0],
                        )
                    )
                    record = dict(
                        id=ident,
                        split=split,
                        case=case["id"],
                        scene=case["scene"],
                        view=view,
                        prompt_index=i,
                        label=p["label"],
                        role=p["role"],
                        parent=p["parent"],
                        observation=str(obs),
                        oracle=str(oracle),
                        observation_sha256=obs_sha,
                        oracle_sha256=oracle_sha,
                    )
                    context.append(
                        dict(
                            id=ident,
                            split=split,
                            case=case["id"],
                            scene=case["scene"],
                            view=view,
                            observation=str(obs),
                            observation_sha256=obs_sha,
                            label=p["label"],
                            parent=p["parent"],
                            query=p["text"],
                        )
                    )
                    if split in {"independent", "worker_c"}:
                        truth = new_truth(oracle, seg, names, case["scene"], p["label"], p["role"])
                    else:
                        truth = target_plane(seg, names, p)
                    record.update(scorable=truth is not None, truth=None, truth_sha256=None)
                    if truth is not None:
                        path = private / "truth" / (ident + ".npz")
                        np.savez_compressed(path, instances=truth.astype(np.uint16))
                        record.update(truth=str(path.relative_to(private)), truth_sha256=digest(path))
                    key.append(record)
    manifest = public / "batch.json"
    manifest.write_text(json.dumps(dict(rows=batch), indent=2) + "\n")
    (public / "rows.jsonl").write_text("".join(json.dumps(row) + "\n" for row in batch))
    (output / "context.json").write_text(
        json.dumps(dict(batch_sha256=digest(manifest), rows=context), indent=2) + "\n"
    )
    (private / "oracle.json").write_text(
        json.dumps(dict(batch_sha256=digest(manifest), rows=key, excluded_video_cases=skipped), indent=2)
        + "\n"
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("output", "regression", "previous", "new"):
        cli.add_argument(name, type=Path)
    args = cli.parse_args()
    freeze(**vars(args))
