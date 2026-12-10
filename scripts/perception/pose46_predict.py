"""Run one baseline in a fresh process. Inputs contain observed world-frame points and task tags only."""

import argparse
import json
import resource
import sys
import time
from pathlib import Path

START = time.perf_counter()
import numpy as np
from dexdemo.perception.pose_geometry import estimate


def run(folder, baseline, config):
    rows = []
    tolerance = json.loads(config.read_text())["tolerance_m"]
    for case in json.loads((folder / "manifest.json").read_text()):
        key = case["key"]
        fixed, wrist = (
            np.load(folder / f"{key}-{view}.npy") for view in ("fixed", "wrist")
        )
        for views, points in (
            ("fixed", fixed),
            ("fixed+wrist", np.vstack((fixed, wrist))),
        ):
            before = time.perf_counter()
            before_cpu = time.process_time()
            result = estimate(points, case["task"], baseline, tolerance)
            cpu_ms = (time.process_time() - before_cpu) * 1000
            elapsed_ms = (time.perf_counter() - before) * 1000
            rows.append(
                dict(
                    key=key,
                    views=views,
                    points=len(points),
                    cpu_ms=cpu_ms,
                    elapsed_ms=elapsed_ms,
                    prediction=result,
                )
            )
            if len(rows) == 1:
                cold_ms = (time.perf_counter() - START) * 1000
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    payload = dict(
        baseline=baseline,
        rows=rows,
        cold_first_estimate_ms=cold_ms,
        peak_rss_mib=peak / (1024**2 if sys.platform == "darwin" else 1024),
    )
    (folder.parent / f"{baseline}.json").write_text(
        json.dumps(payload, indent=2, allow_nan=False)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("baseline", choices=[f"B{i}" for i in range(5)])
    parser.add_argument(
        "--config", type=Path, default=Path("config/perception/pose46-matrix.json")
    )
    args = parser.parse_args()
    run(args.fixture, args.baseline, args.config)
