"""Run the registered skill for every C1 dish candidate against an explicit receiver."""

import argparse
import json
from pathlib import Path
from dexdemo.planning.wa37_grasp import index_data
from dexdemo.toolbox import Toolbox


def run(output, receiver=None):
    from dexdemo.planning.wa37_c1_tasks import competition_tasks

    binding = competition_tasks()["receiver_by_instance"]
    output.mkdir(exist_ok=False, parents=True)
    box = Toolbox(output / "operations.sqlite")
    rows = []
    try:
        for key, item in index_data()["entries"].items():
            r = item["record"]
            if not isinstance(r["asset_ref"], dict):
                continue
            target = receiver or binding[r["asset_id"]]
            args = dict(
                asset_ref=r["asset_ref"],
                grasp_id=key,
                receiver=target,
                scene_version=r["asset_ref"]["version"],
            )
            args["task_spec"] = dict(
                id="store-" + r["asset_id"],
                action="rigid",
                timeout_s=120.0,
                goals=[
                    dict(
                        kind="inside",
                        subject=r["asset_id"],
                        reference=target,
                        unit="bool",
                    )
                ],
            )
            result = box.call("pick_place", args)
            rows.append(dict(input=args, result=result))
            (output / "results.json").write_text(
                json.dumps(rows, indent=2, allow_nan=False)
            )
            print(
                r["asset_id"],
                key,
                result.get("reason_code"),
                result.get("data", {}).get("diagnostics"),
                flush=True,
            )
    finally:
        box.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--receiver",
        help="Explicit receiver; the registered skill verifies the task binding",
    )
    a = p.parse_args()
    run(a.output, a.receiver)
