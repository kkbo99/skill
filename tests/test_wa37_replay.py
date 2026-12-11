import mujoco as mj
import numpy as np
import pytest

from scripts.wa37_replay import replay


def test_replay_reintegrates_and_rejects_state_or_command_tampering(tmp_path):
    m = mj.MjModel.from_xml_string("""<mujoco><worldbody><body><joint name="axis" type="slide"/>
        <geom type="sphere" size=".03" mass=".05"/></body></worldbody><actuator>
        <motor joint="axis"/></actuator></mujoco>""")
    model = tmp_path / "model.mjb"
    mj.mj_saveModel(m, str(model), None)
    d = mj.MjData(m)
    mj.mj_forward(m, d)
    rows = [(d.time, d.qpos.copy(), d.qvel.copy(), d.ctrl.copy())]
    for command in (0.3, 0.5, 0.6):
        d.ctrl[:] = command
        mj.mj_step(m, d)
        mj.mj_forward(m, d)
        rows.append((d.time, d.qpos.copy(), d.qvel.copy(), d.ctrl.copy()))
    arrays = dict(zip(("time_s", "qpos", "qvel", "ctrl"), map(np.asarray, zip(*rows))))
    trace = tmp_path / "trajectory.npz"
    np.savez(trace, **arrays)
    assert replay(model, trace)["max_abs_error"] == 0
    for key in ("qpos", "ctrl"):
        corrupt = arrays[key].copy()
        corrupt[2, 0] += 0.1
        np.savez(trace, **{**arrays, key: corrupt})
        with pytest.raises(ValueError, match="IndependentReplayMismatch"):
            replay(model, trace)
