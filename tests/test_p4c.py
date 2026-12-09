import pytest

mj = pytest.importorskip("mujoco")
from dexdemo.simulation.arm_o6 import ROOT, URDF, build_model, validate


@pytest.mark.skipif(not (URDF.is_file() and (ROOT / "o6_right.xml").is_file()), reason="authorized seven-axis assets missing")
def test_combined():
    model = build_model()
    assert (model.nq, model.nu, model.neq) == (18, 13, 5)
    assert model.body("rh_hand_base_link").parentid[0] == model.body("joint7_Link").id
    assert validate(model)["max_fk_error"] < 1e-6


@pytest.mark.skipif(not (URDF.is_file() and (ROOT / "o6_right.xml").is_file()), reason="authorized seven-axis assets missing")
def test_vendor_limits_and_hand_couplings():
    from xml.etree import ElementTree as ET
    import numpy as np
    from dexdemo.simulation.o6 import O6Simulation

    model = build_model()
    hand = O6Simulation().model
    for i, joint in enumerate(ET.parse(URDF).findall("joint")):
        assert model.joint(i).name == joint.get("name")
        assert model.actuator_trnid[i, 0] == i
        limits = [float(joint.find("limit").get(k)) for k in ("lower", "upper")]
        np.testing.assert_allclose(model.jnt_range[i], limits)
        np.testing.assert_allclose(model.actuator_ctrlrange[i], limits)
    np.testing.assert_array_equal(model.actuator_trnid[7:, 0], hand.actuator_trnid[:, 0] + 7)
    np.testing.assert_array_equal(model.eq_obj1id, hand.eq_obj1id + 7)
    np.testing.assert_array_equal(model.eq_obj2id, hand.eq_obj2id + 7)
    np.testing.assert_allclose(model.eq_data, hand.eq_data)
