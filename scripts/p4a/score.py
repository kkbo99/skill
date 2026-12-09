"""Run inside the pinned Dexonomy environment. No device APIs."""
import json
import sys
import hashlib
from pathlib import Path
import numpy as np
from dexonomy.qp.qp_single import ContactQP


def score(trials):
    qp = ContactQP(miu_coef=[.6,.02])
    rows = []
    for i,r in enumerate(trials):
        if not r.get("physical_screen"):
            continue
        errors = []
        for f in r["samples"]:
            c = f["contacts"]
            if len(c) < 2:
                break
            # Same inward normal convention as Dexonomy MuJoCo_OptEnv.
            pos = np.array([a["point"] for a in c])
            normal = np.array([a["inward"] for a in c])
            forces,e = qp.solve(pos,normal,np.array([0,0,-.06*9.81,0,0,0]),
                                np.array(f["qpos"][11:14]))
            if forces is None or not np.isfinite(forces).all() or not np.isfinite(e):
                break
            errors.append(float(e))
        rows.append(dict(index=i, errors=errors, accepted=len(errors)==3 and max(errors)<.001))
    return rows


if __name__ == "__main__":
    data = Path(sys.argv[1]).read_bytes()
    print(json.dumps(dict(trials_sha256=hashlib.sha256(data).hexdigest(),
                          rows=score(json.loads(data))),indent=2,allow_nan=False))
