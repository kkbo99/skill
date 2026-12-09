"""Read only trusted locally generated NPY outputs. Count actual files, not exit codes."""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np


def summarize(root, backend="bodex"):
    result = {}
    for exp in ("scales_shadow", "scales_compat_shadow"):
        base = root / "dexonomy" / exp
        stats = {}
        for stage in ("init_data", "grasp_data", "succ_grasp"):
            files = sorted((base / stage).rglob("*.npy"))
            if not files:
                raise ValueError(f"missing {exp}/{stage}")
            for p in files:
                if not p.resolve().is_relative_to(base.resolve()) or not p.is_file():
                    raise ValueError(p)
                record = np.load(p, allow_pickle=True).item()
                if not np.isfinite(record["grasp_qpos"]).all():
                    raise ValueError(p)
                scale = p.parent.name
                stats.setdefault(scale, dict(init_data=0, grasp_data=0, succ_grasp=0)).setdefault(stage, 0)
                stats[scale][stage] += 1
        if set(stats) != {"scale006", "scale008", "scale010", "scale012"}:
            raise ValueError(f"unexpected scales in {exp}")
        result[exp] = stats
    rows = []
    for p in sorted((root / backend).rglob("*.npy")):
        data = np.load(p, allow_pickle=True).item()
        row = {"name": str(p.relative_to(root)), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
        valid = np.ones(20, dtype=bool)
        for key in ("robot_pose", "contact_point", "contact_frame", "contact_force", "grasp_error", "dist_error"):
            a = np.asarray(data[key])
            if not a.size or a.shape[:2] != (1, 20):
                raise ValueError(f"invalid {key} shape in {p}")
            finite = np.isfinite(a)
            valid &= finite.reshape(20, -1).all(axis=1)
            row[key] = {"shape": a.shape, "nonfinite": int((~finite).sum())}
        row["finite_candidates"] = int(valid.sum())
        row["rejected_indices"] = np.flatnonzero(~valid).tolist()
        if not valid.any():
            raise ValueError(f"no finite candidates in {p}")
        rows.append(row)
    expected = {f"scale{i:03}_grasp.npy" for i in (6, 8, 10, 12)}
    if len(rows) != 4 or {Path(r["name"]).name for r in rows} != expected:
        raise ValueError(f"expected 4 BODex results, got {len(rows)}")
    result[backend] = rows
    return result


if __name__ == "__main__":
    print(json.dumps(summarize(Path(sys.argv[1]), *sys.argv[2:]), indent=2))
