"""Generate collision-free seeds and sample actual closure contacts for Dexonomy."""
import json
from pathlib import Path
from itertools import product
import numpy as np
from dexdemo.simulation.o6_grasp import O6Grasp

OUT = Path("docs/evidence/p4r/a")


def metrics(frames, x):
    pose = np.array([f["qpos"][11:] for f in frames])
    last = frames[-240:]
    return dict(max_shift_m=float(np.linalg.norm(pose[:,:3]-x[6:], axis=1).max()),
                last_drift_m=float(np.linalg.norm(pose[-240:,:3]-pose[-1,:3], axis=1).max()),
                max_rotation_rad=float(2*np.arccos(np.clip(abs(pose[:,3]).min(),0,1))),
                min_links=min(len({c["link"] for c in f["contacts"]}) for f in last),
                peak_coupling_rad=max(f["coupling"] for f in frames),
                self_contact=any(f["self_contact"] for f in frames),
                max_depth_m=max((c["depth"] for f in frames for c in f["contacts"]), default=0))


def held(r):
    return (r["max_shift_m"] < .01 and r["last_drift_m"] < .001 and r["min_links"] >= 2
            and r["max_rotation_rad"] < .35 and r["peak_coupling_rad"] < .02
            and not r["self_contact"] and r["max_depth_m"] < .002)


def main():
    h = O6Grasp()
    trials = []
    for thumb, z, squeeze in product([.04,.19,.4], [.07,.082,.09], [.003,.006,.008]):
        seed = [thumb,1.26,1.,1.,1.,1.,.04,0,z]
        x = h.optimize(seed)
        row = dict(seed=seed, x=x.tolist(), squeeze=squeeze, gap=h.distances(x).tolist())
        trials.append(row)
        try:
            frames = list(h.rollout(x,squeeze,480))
        except ValueError as err:
            if str(err) != "initial collision":
                raise
            row["rejected"] = str(err)
            continue
        row.update(metrics(frames,x))
        row["samples"] = [frames[i] for i in (119,239,479)]
        row["physical_screen"] = held(row)
        print(len(trials)-1, row["physical_screen"], *(round(row[k],5) for k in
              ["max_shift_m","last_drift_m","max_rotation_rad","peak_coupling_rad","max_depth_m"]),
              row["min_links"], row["self_contact"])
    OUT.mkdir(exist_ok=True,parents=True)
    (OUT/"trials.json").write_text(json.dumps(trials,allow_nan=False))


if __name__ == "__main__":
    main()
