import numpy as np
import pytest


class Replay:
    hand_type = "right"
    hand_joint = "O6"

    def __init__(self):
        self.raw = np.arange(40).reshape(10, 4)

    def range_to_arc_right(self, channels, model):
        return np.linspace(0, 1, len(channels))

    def get_state(self):
        return [0, 12, 52, 99, 204, 255]

    def __getattr__(self, name):
        if name in {f"get_{finger}_matrix_touch" for finger in ("thumb", "index", "middle", "ring", "little")}:
            return lambda: self.raw
        raise AssertionError(name)


def test_readonly_sdk_copies_buffers():
    from dexdemo.adapters.o6 import O6SDKAdapter
    sdk = Replay()
    reader = O6SDKAdapter(sdk)
    frame = reader.read()
    sdk.raw[:] = -1
    assert frame.channels[-1] == 255 and frame.tactile["thumb"][9][3] == 39
    assert len(frame.tactile) == 5 and frame.device_stamp is None
    assert frame.received_at >= frame.started_at
    assert not hasattr(reader, "execute") and not hasattr(reader, "finger_move")
    with pytest.raises(ValueError):
        reader.read()


def test_reject_other_model_and_bad_frames():
    from dexdemo.adapters.o6 import O6SDKAdapter
    sdk = Replay()
    sdk.hand_type = "left"
    with pytest.raises(ValueError):
        O6SDKAdapter(sdk)
    sdk.hand_type = "right"
    for bad in (None, [1] * 5, [True] * 6, [256] * 6, [float("nan")] * 6):
        sdk.get_state = lambda: bad
        with pytest.raises(ValueError):
            O6SDKAdapter(sdk).read()
    for bad in (None, np.zeros((4, 10)), np.full((10, 4), np.inf)):
        sdk = Replay()
        sdk.raw = bad
        with pytest.raises(ValueError):
            O6SDKAdapter(sdk).read()


def test_mujoco_right_hand():
    pytest.importorskip("mujoco")
    from dexdemo.simulation.o6 import O6Simulation, ROOT
    if not (ROOT / "o6_right.xml").is_file():
        pytest.skip("O6 assets missing")
    sim = O6Simulation()
    assert (sim.model.nu, sim.model.nq, sim.model.neq, sim.model.nmesh) == (6, 11, 5, 24)
    assert sim.channels[:2] == ("rh_thumb_cmc_pitch", "rh_thumb_cmc_yaw")
    assert sim.check_fk() < 1e-6
    before = sim.positions()
    for _ in range(120):
        sim.step([100, 100, 80, 100, 100, 100])
    assert sim.data.time == pytest.approx(.25)
    assert sim.positions()["rh_index_mcp_pitch"] > before["rh_index_mcp_pitch"]
    assert sim.positions()["rh_index_dip"] > before["rh_index_dip"]
    assert sim.data.ctrl[sim.model.actuator("rh_index_mcp_pitch_drive").id] == pytest.approx(.32)
    sim.reset()
    assert sim.data.time == 0
    for bad in ([255]*6, [1]*5, [float("nan")]*6, [True]*6):
        with pytest.raises(ValueError):
            sim.step(bad)
    assert sim.data.time == 0


def test_official_sdk_dispatch_without_device(monkeypatch):
    from pathlib import Path
    from dexdemo.adapters.o6 import O6SDKAdapter
    path = Path("third_party/linkerhand-python-sdk/LinkerHand")
    if not path.is_dir():
        pytest.skip("optional pinned vendor SDK source not installed")
    monkeypatch.syspath_prepend(str(path.resolve()))
    from linker_hand_api import LinkerHandApi

    class BusReplay(Replay):
        def get_current_status(self):
            return self.get_state()

        def __getattr__(self, name):
            read = super().__getattr__(name)
            return lambda sleep_time=0: read()

    # Bypass the vendor constructor entirely. It would initialize hardware.
    api = object.__new__(LinkerHandApi)
    api.hand_joint, api.hand_type, api.hand = "O6", "right", BusReplay()
    frame = O6SDKAdapter(api).read()
    assert frame.radians == pytest.approx(api.range_to_arc_right(list(frame.channels), "O6"))
    assert frame.radians[0] == pytest.approx(.58)
    assert frame.radians[-1] == 0
    assert frame.tactile["little"][0] == (0, 1, 2, 3)
