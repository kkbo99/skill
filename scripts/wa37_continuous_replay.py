"""Replay C1 actuator traces in journal order and compare every operation boundary."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path

import mujoco as mj
import numpy as np

from dexdemo.simulation.wa37_c1_scene import competition_model


def replay(directory):
    source = Path(os.environ["DEXDEMO_WORKER_C_ROOT"]) / "generated/scene.xml"
    model = competition_model(source, sha256(source.read_bytes()).hexdigest())
    data = mj.MjData(model)
    mj.mj_resetDataKeyframe(model, data, model.key("home").id)
    arm = [model.actuator(f"right_j{i}").id for i in range(1, 8)]
    hand = [
        i
        for i in range(model.nu)
        if model.actuator(i).name.startswith("right_") and i not in arm
    ]
    model.actuator_forcelimited[hand] = True
    model.actuator_forcerange[hand] = [-4.0, 4.0]
    mj.mj_forward(model, data)
    operations = json.loads((directory / "results.json").read_text())
    rows = []
    for row in operations:
        folder = directory / row["data"]["trace"]
        raw = (folder / "operation.json").read_bytes()
        if sha256(raw).hexdigest() != row["data"]["trace_sha256"]:
            raise ValueError("OperationEvidenceMismatch")
        operation = json.loads(raw)

        def check(boundary):
            expected = operation[boundary]
            for key, measured in (
                ("qpos", data.qpos),
                ("qvel", data.qvel),
                ("ctrl", data.ctrl),
                ("time_s", data.time),
                ("force", data.actuator_force),
            ):
                np.testing.assert_allclose(measured, expected[key], rtol=0.0, atol=1e-9)

        check("before")
        samples = 0
        peak_error = 0.0
        diagnostics = row["data"].get("diagnostics", {})
        if "trace" in diagnostics and operation["skill"] == "OpenLid":
            path = folder / diagnostics["trace"]
            if sha256(path.read_bytes()).hexdigest() != diagnostics["trace_sha256"]:
                raise ValueError("LidTraceMismatch")
            with np.load(path, allow_pickle=False) as f:
                controls, positions = f["ctrl_arm"], f["qpos"]
            indices = arm
        elif "trial" in diagnostics and operation["skill"] in (
            "PickObject",
            "PlaceObject",
        ):
            with np.load(
                folder / diagnostics["trial"]["trace"], allow_pickle=False
            ) as f:
                controls, positions = f["ctrl"][1:], f["qpos"][1:]
            indices = slice(None)
        else:
            controls, positions, indices = (), (), ()
        for command, expected in zip(controls, positions, strict=True):
            data.ctrl[indices] = command
            mj.mj_step(model, data)
            mj.mj_forward(model, data)
            peak_error = max(peak_error, float(np.max(abs(data.qpos - expected))))
            samples += 1
        if peak_error > 1e-9:
            raise ValueError("SimulationReplayMismatch")
        check("after")
        rows.append(
            dict(
                operation=row["operation_id"],
                samples=samples,
                end_s=data.time,
                max_qpos_error=peak_error,
                reason=row["reason_code"],
            )
        )
    return dict(
        scene_sha256=sha256(source.read_bytes()).hexdigest(),
        mujoco=mj.__version__,
        numpy=np.__version__,
        operations=rows,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path)
    args = parser.parse_args()
    result = replay(args.session)
    (args.session / "replay.json").write_text(
        json.dumps(result, indent=2, allow_nan=False)
    )
    print(json.dumps(result))
