from dataclasses import replace

import numpy as np
import pytest

from dexdemo.core.task_spec import Predicate, TaskSpec
from dexdemo.perception.geometry import Surface, TaskReconstruction


TASK = TaskSpec(id="spec36", action="grasp", timeout_s=2.,
                goals=[Predicate(kind="held", subject="object:1", unit="bool")])


def sample(x, stamp=0):
    xyz = np.array([[xx, .001, .101] for xx in x])
    return Surface(xyz, np.tile([0., 0., -1.], (len(x), 1)), np.zeros((len(x), 2), int),
                   1., "world", "sim", "table", stamp)


@pytest.mark.parametrize(("method", "expected"), [("first_hit", .001), ("centroid", .004),
                                                 ("representative", .003)])
def test_fusion_policies_preserve_original_or_measured_support(method, expected):
    arrays = [sample([.001, .003]), sample([.008])]
    outputs = []
    for order in (arrays, arrays[::-1]):
        engine = TaskReconstruction(TASK, method=method)
        for i, value in enumerate(order):
            result = engine.integrate(replace(value, stamp_ns=i), "object:1")
        outputs.append(result.xyz_m[0, 0])
    assert outputs[0] == pytest.approx(expected)
    assert outputs[1] == pytest.approx(.008 if method == "first_hit" else expected)


def test_non_first_hit_budget_rejects_atomically():
    engine = TaskReconstruction(TASK, method="representative", max_samples=3)
    engine.integrate(sample([.001, .003]), "object:1")
    assert engine.integrate(sample([.005, .006], 2), "object:1").reason == "sample_capacity_exceeded"
    accepted = engine.integrate(sample([.008], 1), "object:1")
    assert accepted.reason is None
    np.testing.assert_allclose(accepted.xyz_m[:, 0], [.003])


def rgbd(camera="fixed", stamp=0, scene="table", shift=0.):
    from dexdemo.perception.rgbd import RGBDFrame

    transform = np.eye(4)
    transform[0, 3] = shift
    return RGBDFrame(np.zeros((24, 32, 3), np.uint8), np.full((24, 32), .6),
                     np.ones((24, 32), bool), np.array([[150., 0, 15.5], [0, 145., 11.5], [0, 0, 1.]]),
                     transform, camera, "world", "sim", stamp, stamp, stamp, scene)


def test_session_rejects_reuse_stale_unknown_and_binding_conflicts():
    from dexdemo.perception.reconstruction import ReconstructionConfig, ReconstructionSession

    session = ReconstructionSession(TASK, "object:1", "calib-v1", ReconstructionConfig())
    a = rgbd(stamp=20)
    assert session.ingest(a, a.valid, "a", stationary=None).reason == "stationary_scene_unverified"
    assert session.ingest(a, a.valid, "a", stationary=True).reason is None
    assert session.ingest(a, a.valid, "other", stationary=True).reason == "duplicate_observation"
    b = rgbd("wrist", 10, shift=.01)
    assert session.ingest(b, b.valid, "b", stationary=True).reason == "stale_observation"
    c = rgbd("wrist", 30, shift=.01)
    assert session.ingest(c, c.valid, "c", stationary=True).reason is None
    assert len(session.records) == 2
    assert session.ingest(c, c.valid, "c", stationary=False).reason == "scene_motion_detected"
    assert not len(session.points)
    assert session.ingest(c, c.valid, "c", stationary=True).reason == "session_invalid"


def test_native_incremental_tsdf_matches_batch_and_rejects_before_mutation():
    pytest.importorskip("open3d")
    from scipy.spatial import cKDTree
    from dexdemo.perception.open3d_geometry import tsdf_points
    from dexdemo.perception.reconstruction import ReconstructionConfig, ReconstructionSession

    a, b = rgbd(), rgbd("wrist", 1, shift=.01)
    config = ReconstructionConfig(backend="tsdf", voxel_m=.01, truncation_m=.03)
    session = ReconstructionSession(TASK, "object:1", "calib", config)
    assert session.ingest(a, a.valid, "a", stationary=True).reason is None
    assert session.ingest(b, b.valid, "b", stationary=True).reason is None
    result = session.points
    batch = tsdf_points([(a, None), (b, None)], stationary_scene=True)
    assert len(result) == len(batch) > 0
    np.testing.assert_allclose(cKDTree(batch).query(result)[0], 0., atol=1e-7)
    assert session.ingest(b, b.valid, "b", stationary=True).reason == "duplicate_observation"
    np.testing.assert_allclose(cKDTree(result).query(session.points)[0], 0., atol=1e-7)
    tiny = ReconstructionSession(TASK, "object:1", "calib", replace(config, max_blocks=1))
    assert tiny.ingest(a, a.valid, "a", stationary=True).reason == "capacity_exceeded"
    assert not tiny.records and not len(tiny.points)


def test_opposed_thin_layers_have_no_midpoint_measurement():
    lower = sample([.001])
    lower = replace(lower, xyz_m=np.array([[.001, .001, .101]]))
    upper = replace(lower, xyz_m=np.array([[.001, .001, .109]]), normals=-lower.normals)
    results = {}
    for method in ("centroid", "representative"):
        engine = TaskReconstruction(TASK, method=method)
        engine.integrate(lower, "object:1")
        results[method] = engine.integrate(upper, "object:1").xyz_m[0, 2]
    assert results["centroid"] == pytest.approx(.105)
    assert results["representative"] in (.101, .109)


def test_adaptive_rejects_low_coverage_and_requests_on_missing_support():
    from dexdemo.perception.reconstruction import ReconstructionConfig, ReconstructionSession, select_geometry

    a, b = rgbd(), rgbd("wrist", 1, shift=.035)
    baseline = ReconstructionSession(TASK, "object:1", "calib", ReconstructionConfig())
    alternative = ReconstructionSession(TASK, "object:1", "calib", ReconstructionConfig(voxel_m=.003))
    for session in (baseline, alternative):
        for frame, name in ((a, "a"), (b, "b")):
            assert session.ingest(frame, frame.valid, name, stationary=True).reason is None
    # A candidate concentrated on one patch may look accurate at those points.
    alternative._points = alternative.points[:10]
    chosen, decision = select_geometry([baseline, alternative], latest_rejection="no_valid_depth")
    assert chosen is baseline
    assert decision["action"] == "request_observation" and "no_new_support" in decision["reasons"]
    assert decision["scores"][1]["worst_view"] < decision["scores"][0]["worst_view"]


def test_calibrated_roi_time_and_view_budgets():
    from dexdemo.perception.reconstruction import ReconstructionConfig, ReconstructionSession

    config = ReconstructionConfig.resolve({"task": {"max_views": 1}, "objects": {"object:1": {
        "defaults": {"voxel_m": .002}, "regions": {"target": {"roi_m": [[-.02,-.02,.55],[.02,.02,.65]]}},
    }}}, "object:1", "target")
    a = rgbd()
    session = ReconstructionSession(TASK, "object:1", "calib", config)
    assert session.ingest(a, a.valid, "a", now_ns=500_000_001, stationary=True).reason == "stale_observation"
    initial = session.ingest(a, a.valid, "a", stationary=True)
    assert initial.geometry_version and (abs(session.points[:, :2]) <= .02).all()
    shifted = rgbd("wrist", 1, shift=.01)
    assert session.ingest(shifted, shifted.valid, "b", stationary=True).reason == "view_capacity_exceeded"
    assert initial.geometry_version == session.evidence_version()


def test_scene_geometry_identity_bridge_and_evidence_update():
    from dexdemo.perception.reconstruction import ReconstructionConfig, ReconstructionSession
    from dexdemo.perception.rgbd import RGBDPair
    from dexdemo.perception.scene_geometry import InstanceMask, SceneGeometry

    a, b = rgbd(), rgbd("wrist", shift=.01)
    mask_a, mask_b = [InstanceMask("object", frame.camera, frame.valid) for frame in (a, b)]
    graph = SceneGeometry(task=TASK, kinds={"object": "rigid"}, source="oracle_fixture")
    result = graph.update(RGBDPair(a, b, 0), [mask_a], [mask_b], source="oracle_fixture")
    node, = result.nodes
    live = ReconstructionSession(TASK, "object:1", "v1", ReconstructionConfig())
    assert live.ingest_scene_view(result, node, a, mask_a, "a", stationary=True).reason == "scene_identity_mismatch"
    audit = ReconstructionSession(TASK, "object:1", "v1", ReconstructionConfig(), source="oracle_fixture")
    first = audit.ingest_scene_view(result, node, a, mask_a, "a", stationary=True)
    assert first.reason is None
    assert audit.ingest_scene_view(result, node, b, mask_a, "b", stationary=True).reason == "scene_identity_mismatch"
    second = audit.ingest_scene_view(result, node, b, mask_b, "b", stationary=True)
    assert second.reason is None
    assert first.geometry_version != second.geometry_version


@pytest.mark.parametrize("backend", ["representative", "tsdf"])
def test_checkpoint_recovers_only_identical_bound_inputs(backend):
    if backend == "tsdf":
        pytest.importorskip("open3d")
    from dexdemo.perception.reconstruction import ReconstructionConfig, ReconstructionSession

    a, b = rgbd(), rgbd("wrist", 1, shift=.01)
    inputs = {"a": (a, a.valid), "b": (b, b.valid)}
    session = ReconstructionSession(TASK, "object:1", "calib", ReconstructionConfig(backend=backend))
    for name, (frame, mask) in inputs.items():
        assert session.ingest(frame, mask, name, stationary=True).reason is None
    checkpoint = session.checkpoint()
    restored = ReconstructionSession.restore(checkpoint, inputs.__getitem__)
    assert restored.evidence_version() == session.evidence_version()
    assert restored.ingest(b, b.valid, "b", stationary=True).reason == "duplicate_observation"
    inputs["b"] = (replace(b, T_base_optical=a.T_base_optical), b.valid)
    with pytest.raises(ValueError, match="checkpoint observation mismatch"):
        ReconstructionSession.restore(checkpoint, inputs.__getitem__)


def bridge_fixture(stamp=0, scene="table"):
    from dexdemo.perception.rgbd import RGBDPair
    from dexdemo.perception.scene_geometry import InstanceMask

    a, b = rgbd(stamp=stamp, scene=scene), rgbd("wrist", stamp=stamp, scene=scene, shift=.01)
    left = np.zeros_like(a.valid)
    left[:, :16] = True
    return RGBDPair(a, b, 0), [InstanceMask("object", "same-id", left.copy()) for _ in range(2)]


@pytest.mark.parametrize(("change", "reason"), [
    ("mask", "scene_mask_mismatch"), ("depth", "scene_observation_mismatch"),
    ("rgb", "scene_observation_mismatch"), ("stamp", "scene_observation_mismatch"),
    ("superseded", "stale_scene_node"), ("age", "stale_scene_node"),
])
def test_scene_bridge_rejects_substituted_or_expired_evidence(change, reason):
    from dexdemo.perception.reconstruction import ReconstructionConfig, ReconstructionSession
    from dexdemo.perception.scene_geometry import SceneGeometry

    scene = SceneGeometry(task=TASK, kinds={"object": "rigid"})
    pair, (left, right) = bridge_fixture()
    graph = scene.update(pair, [left], [right], source=scene.source)
    node, = graph.nodes
    original = pair.fixed
    now = 500_000_001 if change == "age" else 0
    if change == "mask":
        left = replace(left, mask=~left.mask)
    if change == "depth":
        original = replace(original, depth_m=original.depth_m + .001)
    if change == "rgb":
        original = replace(original, rgb=np.ones_like(original.rgb))
    if change == "stamp":
        original = rgbd(stamp=1)
    if change == "superseded":
        later, masks = bridge_fixture(5)
        scene.update(later, [masks[0]], [masks[1]], source=scene.source)
    session = ReconstructionSession(TASK, "object:1", "v1", ReconstructionConfig())
    kwargs = {"now_ns": now} if change == "age" else {}
    result = session.ingest_scene_view(graph, node, original, left, "same-observation-id",
                                       stationary=True, **kwargs)
    assert result.reason == reason, (result.reason, len(session.points))
    assert not len(session.points) and not session.records


@pytest.mark.parametrize("conflict", ["scene", "calibration", "intrinsics"])
def test_archived_holdout_current_result_is_revoked_after_conflict(conflict):
    import json
    import os
    from pathlib import Path
    from scripts.perception.spec36_benchmark import profiles, read_views
    from dexdemo.perception.reconstruction import ReconstructionSession, select_geometry

    root = Path(os.environ.get("SPEC36_HOLDOUT_ROOT", "logs/perception-v1/issue36/holdout-novel"))
    if not root.is_dir():
        pytest.skip("local archived holdout; see remediation evidence bundle")
    matrix = json.loads((root / "matrix.json").read_text())
    case = next(case for case in matrix["cases"] if case["id"] == "independent")
    a, b, c, _ = list(read_views(root / case["id"] / "input", "oracle_fixture"))
    config = profiles(matrix, case)["representative-5mm"]
    session = ReconstructionSession(TASK, "object:1", matrix["calibration"], config, source="oracle_fixture")
    for frame, mask, key in (a, b):
        assert session.ingest(frame, mask, key, stationary=True).reason is None
    old = session.points
    assert len(old) == 530
    assert select_geometry([session], **matrix["strategy"])[1]["action"] == "retain"
    frame, mask, key = c
    options = {}
    if conflict == "scene":
        frame = replace(frame, scene_version="changed")
    elif conflict == "calibration":
        options["calibration"] = "changed"
    else:
        intrinsics = b[0].K.copy()
        intrinsics[0, 0] += 1
        frame = replace(frame, camera=b[0].camera, K=intrinsics)
    expected = "scene_changed" if conflict == "scene" else "calibration_changed"
    assert session.ingest(frame, mask, key, stationary=True, **options).reason == expected
    selection, decision = select_geometry([session], **matrix["strategy"])
    assert selection is None and decision["action"] == "request_observation"
    assert decision["latest_rejection"] == expected and not len(session.points)
    np.testing.assert_array_equal(session.historical_points, old)
    with pytest.raises(ValueError, match="invalid"):
        session.checkpoint()
    assert session.ingest(*c, stationary=True).reason == "session_invalid"


def test_existing_scene_binding_tracks_current_revision_and_revokes_lost_instance():
    from dexdemo.perception.reconstruction import ReconstructionConfig, ReconstructionSession, select_geometry
    from dexdemo.perception.rgbd import RGBDPair
    from dexdemo.perception.scene_geometry import SceneGeometry

    scene = SceneGeometry(task=TASK, kinds={"object": "rigid"})
    session = ReconstructionSession(TASK, "object:1", "v1", ReconstructionConfig())
    first, (left, right) = bridge_fixture()
    graph = scene.update(first, [left], [right], source=scene.source)
    node, = graph.nodes
    assert session.ingest_scene_view(graph, node, first.fixed, left, "a", stationary=True).reason is None
    assert session.records[-1]["scene_view"]["instance_revision"] == 0
    assert session.ingest(first.wrist, right.mask, "raw", stationary=True).reason == "scene_evidence_required"
    later, _ = bridge_fixture(20)
    pose = later.fixed.T_base_optical.copy()
    pose[0, 3] += .002
    later = RGBDPair(replace(later.fixed, T_base_optical=pose), later.wrist, 0)
    new = scene.update(later, [left], [right], source=scene.source)
    newer, = new.nodes
    assert select_geometry([session])[1]["latest_rejection"] == "instance_revision_pending"
    assert not len(session.points)
    assert session.ingest_scene_view(graph, node, first.fixed, left, "old", stationary=True).reason == "stale_scene_node"
    assert session.ingest_scene_view(new, newer, later.fixed, left, "b", stationary=True).reason is None
    assert session.records[-1]["scene_view"]["instance_revision"] == 1
    assert session.records[-1]["scene_view"]["camera_id"] == "fixed"
    unseen, _ = bridge_fixture(30)
    scene.update(unseen, [], [], source=scene.source)
    selection, status = select_geometry([session])
    assert selection is None and status["latest_rejection"] == "instance_version_changed"
    assert len(session.historical_points) and not len(session.points)
    with pytest.raises(ValueError, match="invalid"):
        session.checkpoint()


def test_selection_remembers_transient_rejection_and_always_revokes_changed_scene():
    from dexdemo.perception.reconstruction import ReconstructionConfig, ReconstructionSession, select_geometry

    a, b = rgbd(), rgbd("wrist", 1, shift=.035)
    session = ReconstructionSession(TASK, "object:1", "v1", ReconstructionConfig(voxel_m=.003))
    for key, frame in (("a", a), ("b", b)):
        assert session.ingest(frame, frame.valid, key, stationary=True).reason is None
    assert select_geometry([session], min_view_consistency=0)[1]["action"] == "retain"
    c = rgbd("wrist", 2, shift=.04)
    assert session.ingest(c, ~c.valid, "empty", stationary=True).reason == "no_valid_depth"
    assert select_geometry([session], min_view_consistency=0)[1]["action"] == "request_observation"
    assert session.ingest(c, c.valid, "c", stationary=True).reason is None
    outside = replace(c, scene_version="changed")
    assert session.ingest(outside, c.valid, "new", stationary=True).reason == "scene_changed"
    assert select_geometry([session], min_view_consistency=0)[0] is None
    assert not len(session.points) and len(session.historical_points)


def test_graph_checkpoint_preserves_evidence_and_verifier_is_strict():
    from dexdemo.perception.reconstruction import ReconstructionConfig, ReconstructionSession
    from dexdemo.perception.scene_geometry import SceneGeometry

    scene = SceneGeometry(task=TASK, kinds={"object": "rigid"})
    pair, (left, right) = bridge_fixture()
    graph = scene.update(pair, [left], [right], source=scene.source)
    node, = graph.nodes
    session = ReconstructionSession(TASK, "object:1", "v1", ReconstructionConfig())
    assert session.ingest_scene_view(graph, node, pair.fixed, left, "a", stationary=True).reason is None
    checkpoint = session.checkpoint()
    assert checkpoint["environment"]["packages"]["numpy"] == np.__version__
    with pytest.raises(ValueError, match="requires graph-bound"):
        ReconstructionSession.restore(checkpoint, lambda _: (pair.fixed, left.mask))
    restore = lambda _: (graph, node, pair.fixed, left)
    assert ReconstructionSession.restore(checkpoint, restore).evidence_version() == checkpoint["version"]
    checkpoint["records"][0]["visible_geometry"] = "changed"
    with pytest.raises(ValueError, match="observation mismatch.*visible_geometry.*recorded=.*current="):
        ReconstructionSession.restore(checkpoint, restore)
