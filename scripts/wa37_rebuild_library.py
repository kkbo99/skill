"""Invoke from the integrated repo; PYTHONPATH=. and WA37_GRASP_RUNS must be set."""

import json
import os
from pathlib import Path
from dexdemo.planning import wa37_grasp as api
from dexdemo.planning.wa37_assets import dish_asset

output = Path(os.environ["WA37_GRASP_RUNS"])
output.mkdir(parents=True, exist_ok=True)
cases = [
    ("box", "surface", "v04_a", 3, None),
    ("cylinder", "surface", "v04_a", 2, None),
    ("box", "surface", "phy01", 3, None),
]
pose = dict(frame="world", position=[0.0, 0.0, 0.0005], xyzw=[0.0, 0.0, 0.0, 1.0])
for instance, region in (("spoon_1", "handle"), ("plate_1", "plate_1_wall_00")):
    cases.append((dish_asset(instance, region), region, "geometric", 2, pose))
summary = []
for asset, region, template, budget, object_pose in cases:
    batch = api.generate_grasps(
        asset_ref=asset,
        region_ref=region,
        robot_version="o6_right",
        seed=0,
        templates=[template],
        budget=budget,
        object_pose=object_pose,
    )
    if not batch["ok"]:
        raise RuntimeError(batch)
    for candidate in batch["candidates"]:
        r = api.validate_grasp(
            grasp_id=candidate["grasp_id"],
            scene_ref=candidate["scene_revision"],
            physical_profile=candidate["physics_profile"],
            seed=0,
        )
        if "run_id" not in r:
            raise RuntimeError(r)
        summary.append(
            dict(
                asset=candidate["asset_id"],
                region=region,
                grasp_id=candidate["grasp_id"],
                run_id=r["run_id"],
                ok=r["ok"],
                results=r["results"],
            )
        )
        print(candidate["grasp_id"], r["run_id"], r["reason_code"], flush=True)
        (output / "library-summary.json").write_text(
            json.dumps(summary, allow_nan=False, indent=2)
        )
