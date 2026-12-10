"""Freeze the experiment before any split and record fingerprints for all raw files."""

import argparse
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

CONFIG = Path("config/perception/pose46-matrix.json")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def freeze():
    from dexdemo.perception import pose_pcl

    sources = [
        CONFIG,
        *Path("scripts/perception").glob("pose46_*.py"),
        Path("scripts/perception/capture.py"),
        Path("scripts/perception/spec36_capture.py"),
        Path("dexdemo/perception/rgbd.py"),
        Path("dexdemo/perception/geometry.py"),
        Path("dexdemo/perception/pose_geometry.py"),
        Path("dexdemo/perception/pose_pcl.py"),
        Path("scripts/perception/pcl/bridge.cpp"),
    ]
    try:
        bridge = digest(Path(pose_pcl.library()._name))
    except pose_pcl.PCLUnavailable:
        bridge = None
    return {
        "sources": {str(p): digest(p) for p in sorted(sources)},
        "native_bridge_sha256": bridge,
        "platform": platform.platform(),
        "python": sys.version,
        "packages": {
            name: version(name)
            for name in ("mujoco", "numpy", "scipy", "open3d", "opencv-python-headless")
        },
    }


def benchmark(output):
    output.mkdir(parents=True, exist_ok=False)
    frozen = freeze()
    (output / "freeze.json").write_text(json.dumps(frozen, indent=2))
    env = dict(
        os.environ,
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        VECLIB_MAXIMUM_THREADS="1",
    )

    def run(module, *args):
        subprocess.run(
            [sys.executable, "-m", "scripts.perception.pose46_" + module, *args],
            check=True,
            env=env,
        )

    for split in ("development", "holdout"):
        if freeze() != frozen:
            raise RuntimeError("Frozen code, configuration or dependency changed")
        directory = output / split
        run("capture", output, split)
        run("fixture", directory)
        for baseline in ("B0", "B1", "B2", "B3", "B4"):
            run("predict", directory / "fixture", baseline)
        run("evaluate", directory)
    if freeze() != frozen:
        raise RuntimeError("Frozen code changed during evaluation")
    hashes = {
        str(p.relative_to(output)): digest(p)
        for p in sorted(output.rglob("*"))
        if p.is_file()
    }
    (output / "sha256.json").write_text(json.dumps(hashes, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    benchmark(p.parse_args().output)
