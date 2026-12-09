"""Ablate simulated friction, holding the selected input fixed."""
import json
import numpy as np
from .search import OUT, metrics, held
from dexdemo.simulation.o6_grasp import O6Grasp


def main():
    best = json.loads((OUT/"best.json").read_text())
    r = json.loads((OUT/"trials.json").read_text())[best["index"]]
    results = []
    for mu in (None,.8,.4,.2):
        h = O6Grasp()
        if mu is not None:
            h.m.geom_friction[h.geoms+[h.probe],0] = mu
        frames = list(h.rollout(np.array(r["x"]),r["squeeze"],1440))
        q = np.array([f["qpos"][:11] for f in frames])
        lo,hi = h.m.jnt_range[:11].T
        report = metrics(frames,r["x"])
        results.append(dict(sliding_override=mu, held=held(report),
                            max_limit_violation_rad=float(max(0,(lo-q).max(),(q-hi).max())),
                            min_loaded_links_after_closure=min(len({c["link"] for c in f["contacts"]})
                                                               for f in frames[24:]), **report))
    print(json.dumps(results,indent=2,allow_nan=False))


if __name__ == "__main__":
    main()
