"""Native continuous operator session, including idempotent calls after physical motion."""

import json
import os
from pathlib import Path

import numpy as np
import pytest

mj = pytest.importorskip("mujoco")
from dexdemo.toolbox import simulation_toolbox


@pytest.fixture
def box(tmp_path):
    root = os.getenv("DEXDEMO_WORKER_C_ROOT")
    if not root or not (Path(root) / "generated/scene.xml").is_file():
        pytest.skip("Worker C competition scene required")
    box = simulation_toolbox(tmp_path)
    yield box
    box.close()


def test_physical_interlocks_and_retry_continue_same_scene(box):
    assert all(spec.moves for spec in box.registry.specs.values())
    data = box.data
    mj.mj_step(box.model, data, nstep=12)
    mj.mj_forward(box.model, data)
    start = data.qpos.copy()
    args = dict(instance="milk_carton_1", receiver="dry_waste_bin")
    placed = box.call("PlaceObject", args, "drop")
    assert placed["verification_level"] == "simulation"
    assert placed["reason_code"] == "LidOpeningRequired"
    assert box.call("PlaceObject", args, "drop") == placed
    assert (
        box.call("PickObject", dict(instance="cloth"), "cloth")["reason_code"]
        == "NoVerifiedClothGrasp"
    )
    wipe = box.call("WipeSurface", {}, "wipe")
    assert wipe["reason_code"] == "CleaningPrerequisitesIncomplete"
    assert set(wipe["data"]["diagnostics"]["pending"]) == set(
        box.rules["receiver_by_instance"]
    )
    assert box.world.revision == 3
    assert data is box.data and data.time == pytest.approx(0.012)
    np.testing.assert_array_equal(data.qpos, start)
    evidence = json.loads((box.output / "drop/operation.json").read_text())
    assert evidence["before"] == evidence["after"]


def test_new_request_after_step_uses_measured_state(box):
    args = dict(instance="milk_carton_1", receiver="dry_waste_bin")
    first = box.call("PlaceObject", args, "first")
    mj.mj_step(box.model, box.data, nstep=17)
    mj.mj_forward(box.model, box.data)
    second = box.call("PlaceObject", args, "second")
    assert first["reason_code"] == second["reason_code"] == "LidOpeningRequired"
    assert first["data"]["time_s"] == [0.0, 0.0]
    assert second["data"]["time_s"] == pytest.approx([0.017, 0.017])
    assert (
        first["data"]["diagnostics"]["angle_rad"]
        != second["data"]["diagnostics"]["angle_rad"]
    )
    assert box.call("PlaceObject", args, "first") == first


def test_cloth_requires_dynamic_evidence_and_rechecks_contacts(box, monkeypatch):
    from dexdemo.simulation import wa37_cloth_hold

    no_pinch = box.call("PickObject", {"instance": "cloth"}, "probe")
    assert not no_pinch["ok"]
    assert (
        no_pinch["data"]["diagnostics"]["scope"]
        == "verify_and_lift_existing_opposed_pinch"
    )
    assert not no_pinch["data"]["diagnostics"]["contact"]["opposed"]
    assert box.cloth_hold is None
    # Unit-level dispatch fixture only. The native cloth contact observer above
    # and the fresh check in lower_cloth below both see the untouched scene.
    monkeypatch.setattr(
        wa37_cloth_hold,
        "verify_cloth",
        lambda m, d, p: (None, {"start_palm_m": [0, 0, 0]}),
    )
    assert box.call("PickObject", {"instance": "cloth"}, "unit-hold")["ok"]
    assert (
        box.call("WipeSurface", {}, "wait")["reason_code"]
        == "CleaningPrerequisitesIncomplete"
    )
    monkeypatch.setitem(box.rules, "receiver_by_instance", {})
    assert box.call("WipeSurface", {}, "lost")["reason_code"] == "LostClothPinch"
    assert box.world.holding == "unknown" and box.cloth_hold is None


@pytest.mark.parametrize("location", ["operation_file", "journal_finish"])
def test_recording_failure_latches_simulation_without_masking_error(
    box, monkeypatch, location
):
    def storage_failure(*args, **kwargs):
        raise OSError("recording fault")

    with monkeypatch.context() as broken:
        if location == "operation_file":
            broken.setattr(Path, "write_bytes", storage_failure)
        else:
            broken.setattr(box._runtime.store, "finish", storage_failure)
        with pytest.raises(OSError, match="recording fault"):
            box.call("PickObject", {"instance": "cloth"}, "recording-failed")

    assert box.gw.latched == "operation outcome uncertain"
    assert box.world.holding == "unknown" and box.cloth_hold is None
    before = box.snapshot()
    row = box.call("OpenLid", {"receiver": "dry_waste_bin"}, "after-fault")
    assert row["reason_code"] == "SimulationStateUncertain"
    assert box.snapshot() == before
