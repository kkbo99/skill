"""Build the bounded geometric O6 wrist library for the C1 trials."""

import argparse
import json
from pathlib import Path
from dexdemo.planning.wa37_assets import dish_asset
from dexdemo.planning.wa37_grasp import generate_grasps, storage, validate_grasp


def build(side, power=False):
    rows = []
    for obj in ["cup_1", "bowl_1", "plate_1", "spoon_1"]:
        region = "handle" if obj == "spoon_1" else "wall"
        asset = dish_asset(obj, region)
        if side and region == "wall":
            # Front face of the circular rim, facing the robot at negative world y.
            from dexdemo.planning.wa37_assets import _read_dish

            _, geoms = _read_dish(obj, region, None)
            region = min(
                (g for g in geoms if g.get("name") in asset["contact_geoms"]),
                key=lambda g: float(g.get("pos").split()[1]),
            ).get("name")
            asset = dish_asset(obj, region)
        pose = {
            **asset["source_world_pose"],
            "position": [0.0, 0.0, asset["source_world_pose"]["position"][2] - 0.75],
        }
        batch = generate_grasps(
            asset_ref=asset,
            region_ref=region,
            robot_version="o6_right",
            templates=[
                "geometric_power"
                if power
                else "geometric_side"
                if side
                else "geometric"
            ],
            budget=8 if power else 6,
            seed=0,
            object_pose=pose,
        )
        if not batch["ok"]:
            raise ValueError(batch)
        for c in batch["candidates"]:
            result = validate_grasp(
                grasp_id=c["grasp_id"],
                scene_ref=c["scene_revision"],
                physical_profile=c["physics_profile"],
                seed=0,
            )
            rows.append(
                dict(
                    asset=obj,
                    id=c["grasp_id"],
                    ok=result["ok"],
                    run=result.get("run_id"),
                    reason=result.get("reason_code"),
                )
            )
            (
                storage()
                / (
                    "power-results.json"
                    if power
                    else "side-results.json"
                    if side
                    else "wrist-results.json"
                )
            ).write_text(json.dumps(rows, indent=2))
        print(obj, len(rows), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--side", action="store_true")
    p.add_argument("--power", action="store_true")
    a = p.parse_args()
    build(a.side, a.power)
