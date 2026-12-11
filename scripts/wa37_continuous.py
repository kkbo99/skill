"""Drive registered bin-opening, carton handling and cleaning on one C1 timeline."""

import argparse
import json
from pathlib import Path
from dexdemo.toolbox import simulation_toolbox


def run(output, grasp_id, bin_name="dry_waste_bin", lid_retries=1):
    if not 0 <= lid_retries <= 5:
        raise ValueError("ExpectedZeroToFiveRetries")
    box = simulation_toolbox(output)
    results = []

    def call(name, args):
        request = f"step-{len(results)}"
        row = box.call(name, args, request)
        state = box.snapshot()
        cached = box.call(name, args, request)
        if row != cached or state != box.snapshot():
            raise ValueError("IdempotencyFailure")
        results.append(row)
        (box.output / "results.json").write_text(
            json.dumps(results, indent=2, allow_nan=False)
        )
        print(
            box.output.name,
            name,
            row.get("reason_code"),
            row["data"]["time_s"],
            flush=True,
        )
        return row

    def handle_carton():
        call("PickObject", {"instance": "milk_carton_1", "grasp_id": grasp_id})
        call("PlaceObject", {"instance": "milk_carton_1", "receiver": "dry_waste_bin"})

    try:
        lid_args = {"receiver": bin_name}
        opened = call("OpenLid", lid_args)
        handle_carton()
        for _ in range(lid_retries):
            if opened["ok"]:
                break
            previous = opened["data"]["diagnostics"].get("end_hinge_rad")
            opened = call("OpenLid", lid_args)
            current = opened["data"]["diagnostics"].get("end_hinge_rad")
            if opened["ok"]:
                handle_carton()
                break
            if current is None or previous is None or current - previous < 0.01:
                break
        call("WipeSurface", {})
    finally:
        box.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("grasp_id")
    p.add_argument("--bin", default="dry_waste_bin")
    p.add_argument("--lid-retries", type=int, default=1)
    a = p.parse_args()
    run(a.output, a.grasp_id, a.bin, a.lid_retries)
