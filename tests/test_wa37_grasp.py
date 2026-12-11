import json

import pytest

from dexdemo.planning import wa37_grasp as api


def test_empty_version_and_budget(tmp_path, monkeypatch):
    monkeypatch.setenv("WA37_GRASP_RUNS", str(tmp_path))
    query = dict(object_id="box", scene_revision=api.SCENE)
    assert api.retrieve_grasps(**query)["reason_code"] == "EmptyLibrary"
    assert not api.retrieve_grasps(**query, physical_profile="unknown")["ok"]
    assert not api.retrieve_grasps(**query, min_level="real_verified")["ok"]
    assert not api.generate_grasps(asset_ref="box", region_ref="surface", robot_version="o6_right",
                                   templates=["grasp_admm"], budget=True, seed=0)["ok"]


def test_o6_projected_contact_jacobian_and_wrench():
    mj = pytest.importorskip("mujoco")
    import numpy as np
    from dexdemo.planning.wa37_o6 import O6Linkage
    from dexdemo.simulation.o6 import ROOT
    if not (ROOT / "o6_right.xml").exists():
        pytest.skip("O6 model required")
    a = O6Linkage()
    h = a.hand
    u = h.bounds.mean(axis=1)
    body = h.m.body("rh_thumb_distal").id
    local = np.array([.001, .002, .009])

    def point(u):
        h.d.qpos[:11] = h.expand(u)
        mj.mj_forward(h.m, h.d)
        return h.d.xpos[body] + h.d.xmat[body].reshape(3, 3) @ local

    position = point(u)
    force = np.array([-.2, .4, .6])
    center = np.array([.03, -.01, .091])
    wrench = np.r_[force, np.cross(position - center, force)]
    target, torque = a.squeeze(u, [("rh_thumb_distal", position, wrench)], center)
    eps = 1e-6
    jac = np.column_stack([(point(u+x) - point(u-x))/(2*eps) for x in np.eye(6)*eps])
    np.testing.assert_allclose(jac.T @ force, torque, atol=1e-9)
    assert not np.allclose(torque, 0.)
    np.testing.assert_allclose(h.expand(target), a.matrix @ target)
    with pytest.raises(ValueError):
        h.expand(h.bounds[:, 1] + .01)


def test_archive_validation_and_index_tampering(tmp_path, monkeypatch):
    pytest.importorskip("mujoco")
    if not (api.archive() / "report.json").exists():
        pytest.skip("pinned offline archive required")
    monkeypatch.setenv("WA37_GRASP_RUNS", str(tmp_path))
    query = dict(object_id="box", scene_revision=api.SCENE)
    assert not api.retrieve_grasps(**query)["ok"]
    candidate = api.generate_grasps(asset_ref="box", region_ref="surface", robot_version="o6_right",
                                    templates=["v04_a_box"], budget=1, seed=0)
    assert candidate["candidates"][0]["validation_level"] == "generated"
    assert not api.retrieve_grasps(**query)["ok"]
    result = api.validate_grasp(grasp_id=api.GRASP, scene_ref=api.SCENE, physical_profile=api.PROFILE, seed=0)
    assert result["ok"], result
    assert result["results"]["nominal_release"]["success"]
    assert not result["results"]["open"]["success"]
    assert api.retrieve_grasps(**query)["candidates"][0]["validation_level"] == "sim_verified"
    index = json.loads((tmp_path / "index.json").read_text())
    path = tmp_path / index["run_id"] / "nominal.npz"
    with path.open("ab") as stream:
        stream.write(b"tampered")
    assert not api.retrieve_grasps(**query)["ok"]
    index["run_id"] = "../../../elsewhere"
    (tmp_path / "index.json").write_text(json.dumps(index))
    assert not api.retrieve_grasps(**query)["ok"]


def test_multi_candidate_top_k_and_independent_new_id(tmp_path, monkeypatch):
    pytest.importorskip("mujoco")
    if not (api.archive() / "report.json").exists():
        pytest.skip("pinned archive required")
    monkeypatch.setenv("WA37_GRASP_RUNS", str(tmp_path))
    params = dict(asset_ref="box", region_ref="surface", robot_version="o6_right", seed=0)
    generated = api.generate_grasps(**params, templates=["v04_a_box"], budget=3)
    assert generated["ok"], generated
    candidates = generated["candidates"]
    assert len({row["grasp_id"] for row in candidates}) == 3
    lookup = dict(object_id="box", scene_revision=api.SCENE, min_level="generated")
    assert len(api.retrieve_grasps(**lookup, top_k=2)["candidates"]) == 2
    imported = dict(candidates[0], grasp_id="external/review/alternate-id", validation_level="sim_verified")
    inserted = api.generate_grasps(**params, templates=["import"], budget=1, candidates=[imported])
    assert inserted["ok"] and inserted["candidates"][0]["validation_level"] == "generated"
    run = api.validate_grasp(grasp_id=imported["grasp_id"], scene_ref=api.SCENE,
                             physical_profile=api.PROFILE, seed=0)
    assert run["ok"] and "ObjectSlip" in run["results"]["open"]["failures"], run
    result = api.retrieve_grasps(object_id="box", scene_revision="seven_axis_v1", action="pick_place",
                                 min_level="generated", allow_prior=True)
    assert result["ok"]
    assert result["candidates"][0]["validation_level"] == "generated"
    assert not api.retrieve_grasps(object_id="box", scene_revision="seven_axis_v1", action="pick_place",
                                   min_level="sim_verified", allow_prior=True)["ok"]


def test_wrist_level_is_scoped_even_when_task_and_scene_names_match(tmp_path, monkeypatch):
    pytest.importorskip("mujoco")
    if not (api.archive() / "report.json").exists():
        pytest.skip("pinned archive required")
    monkeypatch.setenv("WA37_GRASP_RUNS", str(tmp_path))
    assert api.validate_grasp(grasp_id=api.GRASP, scene_ref=api.SCENE,
                              physical_profile=api.PROFILE, seed=0)["ok"]
    query = dict(object_id="box", scene_revision=api.SCENE, validation_scope="seven_axis")
    assert not api.retrieve_grasps(**query, min_level="sim_verified", allow_prior=True)["ok"]
    candidate = api.retrieve_grasps(**query, min_level="generated", allow_prior=True)["candidates"][0]
    assert candidate["prior_only"] and candidate["source_validation_level"] == "sim_verified"


def test_import_inconsistent_pose_is_rejected(tmp_path, monkeypatch):
    pytest.importorskip("mujoco")
    if not (api.archive() / "report.json").exists():
        pytest.skip("pinned archive required")
    monkeypatch.setenv("WA37_GRASP_RUNS", str(tmp_path))
    params = dict(asset_ref="box", region_ref="surface", robot_version="o6_right", seed=0, budget=1)
    row = api.generate_grasps(**params, templates=["v04_a"])["candidates"][0]
    row["grasp_id"] = "backend/trial"
    row["T_object_palm"][0][0] += .5
    assert not api.generate_grasps(**params, templates=["import"], candidates=[row])["ok"]


def test_worker_c_versioned_region_and_rotated_pose(tmp_path, monkeypatch):
    import os
    import numpy as np
    from scipy.spatial.transform import Rotation
    assets = pytest.importorskip("dexdemo.planning.wa37_assets")
    if not os.environ.get("DEXDEMO_WORKER_C_ROOT"):
        pytest.skip("requires the local C1 source")
    monkeypatch.setenv("WA37_GRASP_RUNS", str(tmp_path))
    ref = assets.dish_asset("spoon_1", "handle")
    pose = dict(frame="world", position=[.03, -.01, .0005],
                xyzw=Rotation.from_euler("z", .7).as_quat().tolist())
    args = dict(asset_ref=ref, region_ref="handle", robot_version="o6_right", seed=0,
                templates=["geometric"], budget=2, scene_revision="rotated-spoon", object_pose=pose)
    batch = api.generate_grasps(**args)
    assert batch["reason_code"] == "ContactPrecheckFailed"
    assert batch["candidates"] == [] and len(batch["diagnostic_candidates"]) == 2
    assert not api.index_data()["entries"]
    row = batch["diagnostic_candidates"][0]
    assert not row["contact_precheck"]["ok"]
    assert row["contact_regions"] == ["spoon_1_handle"]
    world = np.eye(4)
    world[:3, :3] = Rotation.from_quat(pose["xyzw"]).as_matrix()
    world[:3, 3] = pose["position"]
    expected = world @ row["T_object_palm"]
    np.testing.assert_allclose(expected[:3, 3], row["source_palm_pose_world"]["position"], atol=1e-12)
    assert not api.generate_grasps(**dict(args, asset_ref=dict(ref, version="outdated")))["ok"]
    assert not api.retrieve_grasps(object_id="spoon_1", asset_ref=ref, region="handle",
                                   scene_revision="rotated-spoon", min_level="sim_verified")["ok"]
