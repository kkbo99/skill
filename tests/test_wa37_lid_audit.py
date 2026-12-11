import numpy as np
import pytest


@pytest.mark.parametrize("active", [True, False])
def test_front_edge_arc_is_passive_geometric_reference(active):
    mj = pytest.importorskip("mujoco")
    from scripts.wa37_lid_audit import edge_arc

    drive = '<actuator><motor joint="bin_hinge"/></actuator>' if active else ""
    model = mj.MjModel.from_xml_string(f"""<mujoco><compiler angle="radian"/>
       <worldbody><body name="lid" pos=".2 .3 .4">
       <joint name="bin_hinge" type="hinge" axis="-1 0 0" range="0 1.57079632679"/>
       <geom type="box" size=".07 .075 .004" pos="0 -.075 0"/>
       <site name="bin_lid_front_edge" pos="0 -.145 0"/>
       </body></worldbody>{drive}</mujoco>""")
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    original = data.qpos.copy()
    start = data.site("bin_lid_front_edge").xpos.copy()
    if active:
        with pytest.raises(ValueError, match="ExpectedPassiveLidHinge"):
            edge_arc(model, data, "bin", start, np.eye(3))
    else:
        arc = edge_arc(model, data, "bin", start, np.eye(3))
        assert len(arc["palm_targets"]) == 13
        np.testing.assert_allclose(arc["palm_targets"][0]["position"], start)
        np.testing.assert_allclose(
            arc["palm_targets"][-1]["position"], [0.2, 0.3, 0.545], atol=1e-8
        )
        assert arc["evidence_level"] == "geometric_reference"
    np.testing.assert_array_equal(data.qpos, original)


def test_preview_requires_terminal_gain_over_measured_start_and_passive_control():
    from scripts.wa37_lid_audit import advancing_prefix

    trial = dict(
        reason="PrefixEnded",
        max_hinge_rad=1.1,
        loaded_steps=30,
        no_motion_max_rad=0.72,
        end_hinge_rad=0.8,
    )
    assert advancing_prefix(trial, 0.7)
    for adjustment in (
        {"end_hinge_rad": 0.69},
        {"end_hinge_rad": 0.724},
        {"reason": "RobotCollision"},
        {"loaded_steps": 0},
    ):
        assert not advancing_prefix(trial | adjustment, 0.7)
