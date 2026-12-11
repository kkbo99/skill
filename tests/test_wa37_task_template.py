"""Object-specific O6 template conversion against private C1 collision geometry."""
import json
import os
from pathlib import Path

import numpy as np
import pytest


@pytest.mark.parametrize(("instance", "region"), [("cup_1", "wall"), ("milk_carton_1", "body")])
def test_template_uses_target_surfaces_and_o6_linkage(tmp_path, monkeypatch, instance, region):
    mj = pytest.importorskip("mujoco")
    pytest.importorskip("trimesh")
    yaml = pytest.importorskip("yaml")
    from dexdemo.planning import wa37_upstream
    from dexdemo.planning.wa37_assets import dish_asset
    from dexdemo.simulation.o6 import ROOT
    from dexdemo.simulation.o6_grasp import O6Grasp

    c1 = Path(os.getenv("DEXDEMO_WORKER_C_ROOT", Path.home() / "Downloads/worker_c_c1"))
    if not (c1 / "generated/scene.xml").is_file() or not (ROOT / "o6_right.xml").is_file():
        pytest.skip("C1 and O6 simulation assets required")

    monkeypatch.setenv("DEXDEMO_WORKER_C_ROOT", str(c1))
    monkeypatch.setattr(wa37_upstream, "read_source", lambda: pytest.fail("box archive accessed"))
    asset = dish_asset(instance, region)
    pose = dict(asset["source_world_pose"], position=[0., 0., .0005])
    dest = tmp_path / instance
    wa37_upstream.prepare(dest, (asset, pose))
    profile = json.loads((dest / "template-profile.json").read_text())
    name = json.loads((dest / "object-profile.json").read_text())["template"]
    assert profile["asset"] == asset and profile["object_pose"] == pose
    assert name == profile["template"] and name.startswith(f"{instance}_{region}_")
    raw = yaml.safe_load((dest / "raw_anno" / f"{name}.yaml").read_text())
    hand = O6Grasp()
    assert np.allclose(raw["qpos"], hand.expand([profile["controls"][n] for n in hand.names]))
    assert set(raw["contact"]) == set(profile["patches"])
    assert "rh_thumb_distal" in raw["contact"] and len(raw["contact"]) >= 2
    kp = yaml.safe_load((dest / "keypoint.yaml").read_text())
    hand.d.qpos[:11] = raw["qpos"]
    mj.mj_forward(hand.m, hand.d)
    normals = {link: hand.d.xmat[hand.m.body(link).id].reshape(3,3) @ values["patch"][3:]
               for link, values in kp.items()}
    dots = {link: normals["rh_thumb_distal"] @ normal for link,normal in normals.items()
            if link != "rh_thumb_distal"}
    assert min(dots.values()) <= -.35
    assert dots == pytest.approx(profile["thumb_dot"])
    for patch in profile["patches"].values():
        assert patch["region"] in asset["contact_geoms"]
        assert 0 <= patch["distance_m"] <= .002 and 0 < patch["outward_alignment"] <= 1.000001
