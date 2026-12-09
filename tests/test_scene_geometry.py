from dataclasses import replace

import numpy as np
import pytest

from dexdemo.core.task_spec import Predicate, TaskSpec
from dexdemo.perception.geometry import Surface
from dexdemo.perception.rgbd import RGBDFrame, RGBDPair


def surface(offset=0., stamp=0):
    x, y = np.meshgrid(np.arange(4)*.005, np.arange(4)*.005)
    xyz = np.column_stack((x.ravel()+offset, y.ravel(), np.ones(x.size)))
    return Surface(xyz, np.tile([0., 0., -1.], (len(xyz), 1)), np.zeros((len(xyz), 2), int),
                   1., "world", "simulation", "table", stamp)


def pair(stamp=0, *, missing=False):
    rgb = np.zeros((14, 30, 3), np.uint8)
    valid = np.ones(rgb.shape[:2], bool)
    k = np.array([[100., 0, 15], [0, 100., 7], [0, 0, 1.]])
    fixed = RGBDFrame(rgb, np.ones(valid.shape), valid, k, np.eye(4), "fixed", "world",
                      "simulation", stamp, stamp, stamp, "table")
    wrist = replace(fixed, camera="wrist", valid=np.zeros_like(valid) if missing else valid)
    return RGBDPair(fixed, wrist, 0)


def test_radius_filter_removes_isolated_sample_and_preserves_alignment():
    from dexdemo.perception.scene_geometry import filter_surface

    original = surface()
    noisy = replace(original, xyz_m=np.vstack((original.xyz_m, [3., 4., 5.])),
                    normals=np.vstack((original.normals, [0., 0., 1.])),
                    uv=np.vstack((original.uv, [100, 100])))
    result = filter_surface(noisy, .012, 3)
    np.testing.assert_array_equal(result.xyz_m, original.xyz_m)
    np.testing.assert_array_equal(result.normals, original.normals)
    np.testing.assert_array_equal(result.uv, original.uv)


def test_association_uses_geometry_instead_of_input_order_and_rejects_ties():
    from dexdemo.perception.scene_geometry import AssociationPolicy, associate

    policy = AssociationPolicy()
    left = [("cup", surface()), ("cup", surface(.25))]
    right = [("cup", surface(.25)), ("cup", surface(.004))]
    links, uncertain_left, uncertain_right = associate(left, right, policy)
    assert [(m.left, m.right) for m in links] == [(0, 1), (1, 0)]
    assert not uncertain_left and not uncertain_right
    links, uncertain_left, uncertain_right = associate(left[:1], [right[1], right[1]], policy)
    assert not links
    assert uncertain_left == {0} and uncertain_right == {0, 1}


def test_scene_graph_fuses_task_target_and_preserves_unknown_pose():
    from dexdemo.perception.scene_geometry import InstanceMask, SceneGeometry

    task = TaskSpec(id="inspect", action="grasp", timeout_s=1.,
                    goals=[Predicate(kind="held", subject="cup:1", unit="bool")])
    graph = SceneGeometry(task=task, kinds={"cup": "rigid"}, source="oracle_fixture", stationary_scene=True)
    mask = np.zeros((14, 30), bool)
    mask[2:10, 3:11] = True
    a = InstanceMask("cup", "view-one", mask)
    b = InstanceMask("cup", "view-two", mask)
    first = graph.update(pair(), [a], [b], source="oracle_fixture")
    assert len(first.nodes) == 1
    node = first.nodes[0]
    assert node.state.instance == "cup:1"
    assert node.state.source == "unknown" and node.state.pose is None
    assert node.state.mass_kg is None and node.state.friction is None
    assert node.views == ("fixed", "wrist")
    assert len(node.task_xyz_m)
    second = graph.update(pair(100, missing=True), [a], [b], source="oracle_fixture")
    assert second.nodes[0].state.instance == node.state.instance
    assert second.nodes[0].views == ("fixed",)
    assert second.rejections[0]["reason"] == "insufficient_depth"
    with pytest.raises(ValueError, match="increasing"):
        graph.update(pair(100), [a], [b], source="oracle_fixture")
    stale = graph.update(pair(500_000_000), [], [], source="oracle_fixture")
    assert stale.nodes[0].status == "stale"
    assert not len(stale.nodes[0].task_xyz_m)
    with pytest.raises(ValueError, match="source"):
        graph.update(pair(600_000_000), [a], [b], source="semantic_prediction")


def test_oracle_fixture_cannot_be_replayed_as_semantic_prediction(tmp_path):
    from hashlib import sha256
    from dexdemo.perception.rgbd import save_observation
    from dexdemo.perception.scene_geometry import InstanceMask, SceneGeometry, planning_states
    from scripts.perception.scene_replay import read_masks

    observation = tmp_path / "frame.npz"
    one = pair()
    save_observation(observation, one.fixed)
    fixture = tmp_path / "mask.npz"
    shape = one.fixed.valid.shape
    mask = np.ones(shape, bool)
    digest = sha256(observation.read_bytes()).hexdigest()
    np.savez(fixture, source="oracle_fixture", observation_sha256=digest,
             masks=mask[None], labels=["cup"], local_ids=["arbitrary"])
    with pytest.raises(ValueError, match="source"):
        read_masks(fixture, observation, "semantic_prediction")
    assert len(read_masks(fixture, observation, "oracle_fixture")) == 1
    save_observation(observation, one.wrist)
    with pytest.raises(ValueError, match="observation"):
        read_masks(fixture, observation, "oracle_fixture")
    task = TaskSpec(id="inspect", action="grasp", timeout_s=1.,
                    goals=[Predicate(kind="held", subject="cup:1", unit="bool")])
    graph = SceneGeometry(task=task, kinds={"cup": "rigid"}, source="oracle_fixture", stationary_scene=True)
    diagnostic = graph.update(one, [InstanceMask("cup", "one", mask)],
                               [InstanceMask("cup", "two", mask)], source="oracle_fixture")
    with pytest.raises(ValueError, match="diagnostics only"):
        planning_states(diagnostic)


def test_fixture_box_error_is_metre_distance_to_surface():
    from scripts.perception.scene_geometry_fixture import surface_error

    values = surface_error(np.array([[0., 0., .01], [.02, 0., 0.], [.019, .028, 0.]]),
                           np.zeros(3), np.array([.01, .02, .01]))
    np.testing.assert_allclose(values, [0., .01, .01204159458])


def test_same_class_task_identity_does_not_depend_on_mask_order():
    from dexdemo.perception.scene_geometry import InstanceMask, SceneGeometry

    task = TaskSpec(id="inspect", action="grasp", timeout_s=1.,
                    goals=[Predicate(kind="held", subject="cup:1", unit="bool")])
    mask_a = np.zeros((14, 30), bool)
    mask_a[2:10, 2:9] = True
    mask_b = np.zeros_like(mask_a)
    mask_b[2:10, 20:27] = True
    a = InstanceMask("cup", "a", mask_a)
    b = InstanceMask("cup", "b", mask_b)
    for order in ([a, b], [b, a]):
        graph = SceneGeometry(task=task, kinds={"cup": "rigid"}, source="oracle_fixture", stationary_scene=True)
        first = graph.update(pair(), order, order[::-1], source="oracle_fixture")
        target = first.nodes[0]
        assert target.state.instance == "cup:1"
        assert np.median(target.observed.xyz_m[:, 0]) < 0
        assert target.fusion_rejection == "ambiguous_task_target"
        graph.select_task_target("cup:1", revision=target.state.revision)
        second = graph.update(pair(100), order[::-1], order, source="oracle_fixture")
        assert len(second.nodes[0].task_xyz_m)
        assert not len(second.nodes[1].task_xyz_m)


def test_scene_reconstruction_requires_stationary_scene_evidence():
    from dexdemo.perception.scene_geometry import InstanceMask, SceneGeometry

    task = TaskSpec(id="inspect", action="grasp", timeout_s=1.,
                    goals=[Predicate(kind="held", subject="cup:1", unit="bool")])
    bundle = [InstanceMask("cup", "mask", np.ones((14, 30), bool))]
    graph = SceneGeometry(task=task, kinds={"cup": "rigid"}, source="test_fixture")
    node, = graph.update(pair(), bundle, bundle, source="test_fixture").nodes
    assert node.fusion_rejection == "stationary_scene_unverified"
    assert not len(node.task_xyz_m)


def scene_for_depth(backend):
    if backend == "numpy":
        return None
    pytest.importorskip("open3d")
    from dexdemo.perception.open3d_geometry import filtered_surface
    return filtered_surface


@pytest.mark.parametrize("backend", ["numpy", "open3d"])
@pytest.mark.parametrize(("depth_m", "accept"), [(0.6, True), (600., False), (.0006, False), (3.01, False)],
                         ids=["metres", "millimetres-as-metres", "double-conversion", "outside-range"])
def test_paired_metric_units(backend, depth_m, accept):
    from dexdemo.perception.scene_geometry import InstanceMask, SceneGeometry

    task = TaskSpec(id="inspect", action="grasp", timeout_s=1.,
                    goals=[Predicate(kind="held", subject="cup:1", unit="bool")])
    graph = SceneGeometry(task=task, kinds={"cup": "rigid"}, source="test_fixture",
                          stationary_scene=True, surface_backend=scene_for_depth(backend))
    one = pair()
    one = RGBDPair(*(replace(frame, depth_m=np.full(frame.valid.shape, depth_m))
                     for frame in (one.fixed, one.wrist)), 0)
    bundle = [InstanceMask("cup", "mask", np.ones(one.fixed.valid.shape, bool))]
    result = graph.update(one, bundle, bundle, source="test_fixture")
    if accept:
        node, = result.nodes
        assert node.observed.valid_fraction == 1. and len(node.task_xyz_m)
        assert 800 <= len(node.observed.xyz_m) <= 840
        np.testing.assert_allclose(node.observed.xyz_m[:, 2], .6, atol=1e-7, rtol=0)
    else:
        assert not result.nodes, [(len(n.observed.xyz_m), len(n.task_xyz_m)) for n in result.nodes]
        assert [item["reason"] for item in result.rejections] == ["outside_metric_depth"] * 2


def test_geometry_version_detects_changed_visible_point_with_fusion():
    from dexdemo.perception.scene_geometry import geometry_version

    observation = surface()
    task_points = observation.xyz_m[:5].copy()
    visible = observation.xyz_m.copy()
    visible[9, 0] += .002
    assert geometry_version(observation, task_points) != geometry_version(
        replace(observation, xyz_m=visible), task_points)


@pytest.mark.parametrize("backend", ["numpy", "open3d"])
def test_paired_mixed_depth_and_camera_specific_ranges(backend):
    from dexdemo.perception.geometry import DepthRange
    from dexdemo.perception.scene_geometry import InstanceMask, SceneGeometry

    task = TaskSpec(id="inspect", action="grasp", timeout_s=1.,
                    goals=[Predicate(kind="held", subject="cup:1", unit="bool")])
    one = pair()
    valid = one.fixed.valid.copy()
    valid[:, 24:] = False
    depth = np.full(valid.shape, np.nan)
    depth[:, :18] = 600 * .001
    depth[:, 18:21] = .0006
    depth[:, 21:24] = 600.
    depth[:, 24] = .6
    one = RGBDPair(replace(one.fixed, depth_m=depth, valid=valid),
                   replace(one.wrist, depth_m=depth, valid=valid), 0)
    bundle = [InstanceMask("cup", "mask", np.ones(valid.shape, bool))]
    options = dict(task=task, kinds={"cup": "rigid"}, source="test_fixture",
                   surface_backend=scene_for_depth(backend), stationary_scene=True)
    graph = SceneGeometry(**options, depth_ranges={"fixed": DepthRange(.6, .8),
                                                   "wrist": DepthRange(.4, .6)})
    result = graph.update(one, bundle, bundle, source="test_fixture")
    node, = result.nodes
    assert not result.rejections
    assert node.observed.valid_fraction == .6
    assert 480 <= len(node.observed.xyz_m) <= 504 and len(node.task_xyz_m)
    assert node.observed.uv[:, 0].max() == 17
    np.testing.assert_allclose(node.observed.xyz_m[:, 2], .6, atol=1e-7, rtol=0)
    from dexdemo.perception.geometry import reconstruct
    project = reconstruct
    if backend == "open3d":
        from dexdemo.perception.open3d_geometry import backproject
        project = backproject
    for frame in (one.fixed, one.wrist):
        projected = project(frame, depth_range=DepthRange(.4, .6))
        assert len(projected.xyz_m) == 252
        np.testing.assert_array_equal(projected.uv[:, 0], np.tile(np.arange(18), 14))
    graph = SceneGeometry(**options, depth_ranges={"wrist": DepthRange(.1, .59)})
    result = graph.update(one, bundle, bundle, source="test_fixture")
    assert not result.nodes
    assert dict(reason="outside_metric_depth", camera="wrist", local_id="mask") in result.rejections


@pytest.mark.parametrize("key", ["visible_xyz_m", "visible_normals", "visible_uv", "task_xyz_m", "stamp_ns"])
def test_exported_geometry_rejects_modified_evidence(tmp_path, key):
    from scripts.perception import scene_replay
    from dexdemo.perception.scene_geometry import InstanceMask, SceneGeometry

    task = TaskSpec(id="inspect", action="grasp", timeout_s=1.,
                    goals=[Predicate(kind="held", subject="cup:1", unit="bool")])
    session = SceneGeometry(task=task, kinds={"cup": "rigid"}, source="oracle_fixture", stationary_scene=True)
    bundle = [InstanceMask("cup", "mask", np.ones((14, 30), bool))]
    first = session.update(pair(), bundle, bundle, source="oracle_fixture")
    graph = scene_replay.write_snapshot(tmp_path, first, task, 0., "numpy")
    node, = graph["nodes"]
    assert graph["arch01"]["candidate_objects"] == []
    cloud = tmp_path / node["cloud"]
    scene_replay.verify_geometry_evidence(graph, node, cloud)
    if key == "stamp_ns":
        node["observed_stamp_ns"] += 1
    else:
        with np.load(cloud, allow_pickle=False) as data:
            arrays = {name: data[name] for name in data.files}
        arrays[key][len(arrays[key]) // 2, 0] = 1 if key == "visible_normals" else arrays[key][0, 0] + 2
        np.savez_compressed(cloud, **arrays)
    with pytest.raises(ValueError, match="geometry version mismatch"):
        scene_replay.verify_geometry_evidence(graph, node, cloud)
    stale_dir = tmp_path / "stale"
    stale_dir.mkdir()
    stale = session.update(pair(500_000_000), [], [], source="oracle_fixture")
    stale_graph = scene_replay.write_snapshot(stale_dir, stale, task, 0., "numpy")
    node, = stale_graph["nodes"]
    assert node["status"] == "stale" and node["task_voxels"] == 0
    scene_replay.verify_geometry_evidence(stale_graph, node, stale_dir / node["cloud"])
