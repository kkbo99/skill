"""Generate and score explicit Oracle mask fixtures for geometry diagnostics."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from dexdemo.perception.rgbd import load_observation


OBJECTS = {
    "cup_A": ("cup", ("tool_visual",)),
    "cup_B": ("cup", ("second_cup_visual",)),
    "bottle": ("bottle", ("bottle_visual",)),
    "bowl": ("bowl", ("holdout_bowl_visual",)),
    "plate": ("plate", ("plate_proxy",)),
    "spoon": ("spoon", ("spoon_handle_proxy", "spoon_bowl_proxy")),
    "litter": ("litter", ("trash_proxy",)),
    "lemon": ("lemon", ("discarded_lemon_visual",)),
    "tray": ("tray", tuple(f"tray_bin_{i}" for i in range(4))),
    "bin": ("bin", ("bin_shell_proxy",)),
    "lid": ("lid", ("lid_proxy",)),
    "novel": ("novel", ("novel_base", "novel_step", "novel_cap")),
}


def oracle_record(path, observation):
    fingerprint = sha256(observation.read_bytes()).hexdigest()
    with np.load(path, allow_pickle=False) as f:
        if f["schema_version"].item() != "oracle-1" or f["observation_sha256"].item() != fingerprint:
            raise ValueError("Oracle record does not bind to the requested observation")
        return fingerprint, {name: f[name] for name in
                             ("labels", "geom_name", "geom_position_m", "geom_half_size_m")}


def prepare(capture, output):
    output.mkdir(parents=True, exist_ok=False)
    truth = {}
    for obs in sorted((capture / "observations").glob("*/*.npz")):
        name = obs.relative_to(capture / "observations")
        fingerprint, oracle = oracle_record(capture / "oracle" / name, obs)
        frame = load_observation(obs)
        label_array = oracle["labels"]
        visible, names, ids, refs = [], [], [], {}
        rng = np.random.default_rng(int(fingerprint[:12], 16))
        keys = [name for name, (_, parts) in OBJECTS.items()
                if name != "novel" or np.isin(oracle["geom_name"], parts).any()]
        keys = rng.permutation(keys)
        for identity in keys:
            label, geometries = OBJECTS[identity]
            geom_ids = np.flatnonzero(np.isin(oracle["geom_name"], geometries))
            mask = np.isin(label_array[..., 0], geom_ids) & (label_array[..., 1] == 5)
            if np.count_nonzero(mask) < 8:
                continue
            view_id = f"region-{rng.integers(1, 2**48):012x}"
            visible.append(mask)
            names.append(label)
            ids.append(view_id)
            refs[view_id] = dict(truth_id=str(identity), eligible=bool(
                np.count_nonzero(mask & frame.valid) >= max(8, .3*np.count_nonzero(mask))))
        filename = output / "masks" / name
        filename.parent.mkdir(parents=True, exist_ok=True)
        masks = np.stack(visible) if visible else np.empty((0, *frame.valid.shape), bool)
        np.savez_compressed(filename, source="oracle_fixture", observation_sha256=fingerprint,
                            masks=masks, labels=np.array(names, dtype=str), local_ids=np.array(ids, dtype=str))
        truth[name.as_posix()] = refs
    if not truth:
        raise ValueError("no Oracle capture samples to prepare")
    (output / "evaluation-identities.json").write_text(json.dumps(truth, indent=2) + "\n")


def surface_error(points, position, half_size):
    box_distance = np.abs(points - position) - half_size
    return np.abs(np.linalg.norm(np.maximum(box_distance, 0.), axis=1) +
                  np.minimum(box_distance.max(axis=1), 0.))


def evaluate(capture, replay, fixture, output):
    truth = json.loads((fixture / "evaluation-identities.json").read_text())
    rows, seen = [], set()
    track_to_truth = {}
    for path in sorted(replay.glob("*/*/graph.json")):
        case, prefix = path.parent.relative_to(replay).parts
        key_a, key_b = (f"{case}/{prefix}-{view}.npz" for view in ("fixed", "wrist"))
        one, two = truth[key_a], truth[key_b]
        seen.update((key_a, key_b))
        record = json.loads(path.read_text())
        if record["source"] != "oracle_fixture" or record["arch01"]["candidate_objects"]:
            raise ValueError("fixture results contain planning candidates or incorrect source")
        possible = ({v["truth_id"] for v in one.values() if v["eligible"]} &
                    {v["truth_id"] for v in two.values() if v["eligible"]})
        correct, wrong, confirmed = [], [], set()
        for link in record["stereo"]:
            identity_a, identity_b = one[link["fixed"]]["truth_id"], two[link["wrist"]]["truth_id"]
            if identity_a == identity_b:
                correct.append(link["nearest_p50_m"])
                confirmed.add(identity_a)
            else:
                wrong.append([identity_a, identity_b])
        inconsistent, error = [], []
        for node in record["nodes"]:
            if node["status"] != "visible":
                continue
            refs = [dict(fixed=one, wrist=two)[role][view_id]["truth_id"]
                    for role, view_id in zip(node["views"], node["view_ids"])]
            if len(set(refs)) != 1:
                continue
            identity = refs[0]
            key = (case, node["state"]["instance"])
            previous = track_to_truth.setdefault(key, identity)
            if previous != identity:
                inconsistent.append([key[1], previous, identity])
            if identity == "litter":
                name = Path(key_a)
                _, oracle = oracle_record(capture / "oracle" / name, capture / "observations" / name)
                i, = np.flatnonzero(oracle["geom_name"] == "trash_proxy")
                with np.load(path.parent / node["cloud"], allow_pickle=False) as cloud:
                    error.extend(surface_error(cloud["visible_xyz_m"], oracle["geom_position_m"][i],
                                               oracle["geom_half_size_m"][i]).tolist())
        rows.append(dict(case=case, pair=prefix, suitable_ground_truth=len(possible),
                         correct=len(correct), wrong=wrong, missed=sorted(possible-confirmed),
                         track_identity_switches=inconsistent,
                         matched_neighbor_p50_m=correct,
                         litter_surface_p95_m=float(np.quantile(error, .95)) if error else None,
                         reasons=record["rejections"], geometry_ms=record["geometry_ms"]))
    if not rows or seen != set(truth):
        raise ValueError("replay does not cover the paired fixture matrix")
    results = dict(source="oracle_fixture", pairs=len(rows),
                   eligible=sum(r["suitable_ground_truth"] for r in rows),
                   stereo_correct=sum(r["correct"] for r in rows), stereo_wrong=sum(len(r["wrong"]) for r in rows),
                   stereo_missed=sum(len(r["missed"]) for r in rows),
                   track_identity_switches=sum(len(r["track_identity_switches"]) for r in rows),
                   rows=rows)
    output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    for name in ("prepare", "evaluate"):
        cli = modes.add_parser(name)
        cli.add_argument("capture", type=Path)
        if name == "evaluate":
            cli.add_argument("replay", type=Path)
            cli.add_argument("fixture", type=Path)
        cli.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.mode == "prepare":
        prepare(args.capture, args.output)
    else:
        evaluate(args.capture, args.replay, args.fixture, args.output)


if __name__ == "__main__":
    main()
