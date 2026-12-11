"""Independent #50 D2 contour comparison. Run with the reviewed #51 package on PYTHONPATH."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from dexdemo.perception.object_boundary import compare_boundary_views
from dexdemo.perception.rgbd import RGBDPair, load_observation


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("captures","replay","output"):
        p.add_argument(name,type=Path)
    args = p.parse_args()
    frames, masks = [], []
    for cam in ("fixed","wrist"):
        frames.append(load_observation(args.captures/f"00-{cam}.npz"))
        with np.load(args.replay/(cam+".npz")) as data:
            masks.append(data["mask"])
    result = {}
    for first,second in ((0,1),(1,0)):
        pair = RGBDPair(frames[first],frames[second],20_000_000)
        contour = compare_boundary_views(pair,masks[first],masks[second],[-10.]*3,[10.]*3,tolerance_m=.003)
        result[pair.fixed.camera] = dict(counts=dict(Counter(r["cross_view"] for r in contour["samples"])),
                                         evidence=contour)
    args.output.write_text(json.dumps(result, allow_nan=False))
