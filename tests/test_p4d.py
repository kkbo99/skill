import pytest

mj = pytest.importorskip("mujoco")


def test_free_tool_settles_on_both_rails_and_reopens():
    from dexdemo.simulation.tweezers import load, scene, probe
    m = mj.MjModel.from_xml_string(scene(load()))
    assert m.neq == m.nu == 0
    assert m.joint("tool_free").type[0] == mj.mjtJoint.mjJNT_FREE
    result, data = probe(m)
    assert result["initial_contacts"] == 0
    assert set(result["rails"]) == {"rear", "front"}
    assert 0.0119 < result["rest_gap_m"] < 0.0121
    assert 0 < result["loaded_gap_m"] < 0.009
    assert 0.011 < result["released_gap_m"] < result["rest_gap_m"]
    assert not any(w.number for w in data.warning)


def test_parameters_change_physics_and_regions_track_motion():
    from dexdemo.simulation.tweezers import load, scene, regions, probe
    cfg = load()
    cfg.update(mass_kg=0.021, friction=0.34, stiffness_Nm_rad=0.5, length_m=0.14)
    m = mj.MjModel.from_xml_string(scene(cfg))
    assert m.body_subtreemass[m.body("tool").id] == pytest.approx(0.021)
    assert m.geom("left_tip").friction[0] == pytest.approx(0.34)
    assert m.joint("left_flex").stiffness[0] == pytest.approx(0.5)
    result, data = probe(m)
    assert result["loaded_gap_m"] > 0.009
    r = regions(m, data)
    assert r["left_tip"]["center_world_m"][0] == pytest.approx(0.134, abs=0.0002)
    assert r["grip"]["role"] == "hold"
    assert r["right_pad"]["role"] == "press"


@pytest.mark.parametrize("key,value", [("mass_kg", -1), ("friction", float("nan")),
                                        ("length_m", 0.03), ("gap_m", True)])
def test_invalid_assumptions_rejected(key, value):
    from dexdemo.simulation.tweezers import load, scene
    with pytest.raises(ValueError):
        scene(dict(load(), **{key: value}))


def test_free_springs_return_to_rest_without_rail_friction():
    from dexdemo.simulation.tweezers import load, scene, probe
    m = mj.MjModel.from_xml_string(scene(load()))
    m.opt.gravity[:] = 0
    result, _ = probe(m)
    assert result["rails"] == []
    assert result["loaded_gap_m"] < 0.006
    assert result["released_gap_m"] == pytest.approx(0.012, abs=1e-6)
