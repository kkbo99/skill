"""Re-evaluate corrected native B2 on frozen clouds and replay B4 as an invariance check."""

import argparse
import json
import os
from pathlib import Path
from shutil import copytree
import subprocess
import sys

from scripts.perception.pose46_benchmark import digest, freeze


def audit(source, output):
    source = source.resolve()
    original = json.loads((source / "sha256.json").read_text())
    if any(digest(source / p) != d for p, d in original.items()):
        raise ValueError("Input matrix digest mismatch")
    old = json.loads((source / "freeze.json").read_text())
    new = freeze()
    core = "dexdemo/perception/pose_geometry.py"
    if not all(old[k] == new[k] for k in old.keys() - {"sources"}):
        raise ValueError("Environment changed since original evaluation")
    changed = {
        p
        for p in old["sources"].keys() | new["sources"].keys()
        if old["sources"].get(p) != new["sources"].get(p)
    }
    if changed != {core}:
        raise ValueError(f"Unexpected change set: {changed}")
    output.mkdir(parents=True, exist_ok=False)
    env = dict(
        os.environ,
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        VECLIB_MAXIMUM_THREADS="1",
    )
    manifest = dict(
        original_manifest_sha256=digest(source / "sha256.json"),
        frozen=old["sources"][core],
        corrected=new["sources"][core],
        audit_script_sha256=digest(Path(__file__)),
        splits={},
    )
    for split in ("development", "holdout"):
        src = source / split
        dst = output / split
        copytree(src, dst)
        for baseline in ("B2", "B4"):
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "scripts.perception.pose46_predict",
                    dst / "fixture",
                    baseline,
                ],
                check=True,
                env=env,
            )

        def results(path):
            return [
                (r["key"], r["views"], r["prediction"])
                for r in json.loads(path.read_text())["rows"]
            ]

        original_b4 = results(src / "B4.json")
        replay = results(dst / "B4.json")
        if original_b4 != replay:
            raise RuntimeError("B4 replay predictions differ")
        # Keep original baseline cost and unchanged outputs in the comparison.
        (dst / "B4.json").rename(dst / "B4-replay.json")
        (dst / "B4.json").write_bytes((src / "B4.json").read_bytes())
        subprocess.run(
            [sys.executable, "-m", "scripts.perception.pose46_evaluate", dst],
            check=True,
            env=env,
        )
        for other in ("B0", "B1", "B3", "B4"):
            if digest(src / f"{other}.json") != digest(dst / f"{other}.json"):
                raise RuntimeError(f"Changed preserved baseline {other}")
        manifest["splits"][split] = dict(
            identical_b4_predictions=len(replay),
            corrected_b2_sha256=digest(dst / "B2.json"),
            summary_sha256=digest(dst / "summary.json"),
        )
    (output / "audit.json").write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    audit(args.source, args.output)
