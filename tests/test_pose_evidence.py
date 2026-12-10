from dataclasses import replace
import json

import pytest

from dexdemo.perception.occupancy import OccupancyConfig, OccupancyMap, ScanView
from test_active_evidence import semantic_setup


def inputs():
    _, graph, session, provider, region, frames, _ = semantic_setup()
    atlas = OccupancyMap(OccupancyConfig(resolution_m=.03))
    snapshot = atlas.update(tuple(ScanView(f) for f in frames),
                            calibration=session.calibration, scene_graph=graph)
    return graph, session, atlas, snapshot.version, region, provider


def test_local_evidence_is_reverified_and_preserves_unknown_object_pose():
    from dexdemo.perception.pose_evidence import estimate_region
    graph, session, atlas, version, region, provider = inputs()
    evidence = estimate_region(graph, session, atlas, version, region, "plane", now_ns=100)
    record = evidence.consume(graph, session, atlas, region, now_ns=100)
    assert record["result"]["status"] == "partial"
    assert record["instance"] == session.instance and record["sigma_m"] > .002
    assert len(record["observations"]) == 2 and graph.nodes[0].state.pose is None
    altered = replace(evidence, payload=evidence.payload.replace('"partial"', '"full"'))
    with pytest.raises(ValueError, match="digest"):
        altered.consume(graph, session, atlas, region, now_ns=100)
    with pytest.raises(ValueError):
        evidence.consume(graph, session, atlas, region, now_ns=10**12)
    provider.calibrations.clear()
    with pytest.raises(ValueError, match="calibration"):
        evidence.consume(graph, session, atlas, region, now_ns=100)


def test_unobservable_task_adds_reobservation_reason():
    from dexdemo.perception.pose_evidence import estimate_region, assess_pose
    graph, session, atlas, version, region, _ = inputs()
    evidence = estimate_region(graph, session, atlas, version, region, "cylinder", now_ns=100)
    record = json.loads(evidence.payload)
    assert record["result"]["status"] == "unknown"
    assessment = assess_pose(evidence, graph, session, atlas, region, [], now_ns=100)
    assert assessment.action == "insufficient_evidence"
    assert "pose_unobservable" in assessment.reasons


def test_partial_patch_cannot_satisfy_full_object_center_requirement():
    from dexdemo.perception.pose_evidence import estimate_region, assess_pose
    graph, session, atlas, version, region, _ = inputs()
    evidence = estimate_region(graph, session, atlas, version, region, "plane", now_ns=100)
    decision = assess_pose(evidence, graph, session, atlas, region, [], now_ns=100,
                           required_observables=("object_center",))
    assert "pose_unobservable" in decision.reasons
    icp = json.loads(evidence.payload)["local_registration"]
    assert "reason" in icp and icp["used_to_transform_points"] is False


def test_consumer_requires_session_publication_even_for_internally_consistent_digest():
    from dexdemo.perception.pose_evidence import estimate_region
    from dexdemo.perception.reconstruction import digest
    graph, session, atlas, version, region, _ = inputs()
    evidence = estimate_region(graph, session, atlas, version, region, "plane", now_ns=100)
    altered = json.loads(evidence.payload)
    altered["result"].update(status="full", origin_m=[0., 0., 0.])
    payload = json.dumps(altered)
    with pytest.raises(ValueError, match="pose_evidence_unpublished"):
        replace(evidence, payload=payload, version=digest(payload)).consume(
            graph, session, atlas, region, now_ns=100)


def test_single_face_corner_without_full_mask_boundary_remains_unknown():
    from dexdemo.perception.pose_evidence import estimate_region
    graph, session, atlas, version, region, _ = inputs()
    evidence = estimate_region(graph, session, atlas, version, region, "corner", now_ns=100)
    fit = evidence.consume(graph, session, atlas, region, now_ns=100)["result"]
    assert fit["status"] == "unknown" and fit["origin_m"] is None


def test_registered_single_face_boundary_can_publish_a_local_vertex():
    from dexdemo.core.task_spec import AffordanceRegion, Predicate, TaskSpec
    from dexdemo.perception.active_perception import TaskRegion
    from dexdemo.perception.pose_evidence import estimate_region
    from dexdemo.perception.reconstruction import ReconstructionConfig, ReconstructionSession
    from dexdemo.perception.rgbd import RGBDPair
    from dexdemo.perception.scene_geometry import InstanceMask, SceneGeometry
    from test_active_evidence import EvidenceFixture, register_evidence
    from test_pose_corner_boundary import observations, ORIGIN

    views, _ = observations()
    task = TaskSpec(id="local-corner", action="grasp", timeout_s=1.,
                    goals=[Predicate(kind="held", subject="box:1", unit="bool")])
    provider = EvidenceFixture()
    owner = SceneGeometry(task=task, kinds={"box": "rigid"}, stationary_scene=True,
                          active_evidence=provider)
    frames = [v.frame for v in views]
    masks = [InstanceMask("box", v.frame.camera, v.instance_mask) for v in views]
    graph = owner.update(RGBDPair(*frames, 0), [masks[0]], [masks[1]], source="semantic_prediction")
    node, = graph.nodes
    session = ReconstructionSession(task, node.state.instance, "test-cal", ReconstructionConfig())
    affordance = AffordanceRegion(frame="base", region="visible-vertex", action="grasp",
                                  contact_policy="allowed", points_m=[ORIGIN.tolist()],
                                  normals=[[0., 0., -1.]], evidence="synthetic-silhouette-fixture")
    for frame, mask in zip(frames, masks):
        register_evidence(provider, graph, node, frame, frame.camera, affordance,
                          noise=.0005, margin_m=.025)
        assert session.ingest_scene_view(graph, node, frame, mask, frame.camera, stationary=True).reason is None
    atlas = OccupancyMap(OccupancyConfig(resolution_m=.01))
    snap = atlas.update(tuple(ScanView(f) for f in frames), calibration=session.calibration, scene_graph=graph)
    region = TaskRegion.from_affordance(affordance, base="base", margin_m=.025)
    evidence = estimate_region(graph, session, atlas, snap.version, region, "corner", now_ns=1)
    fit = evidence.consume(graph, session, atlas, region, now_ns=1)["result"]
    assert fit["status"] == "partial"
    assert fit["origin_m"] == pytest.approx(ORIGIN)
    assert node.state.pose is None


def test_three_measured_faces_do_not_authorize_vertex_outside_the_selected_region():
    import numpy as np
    from dexdemo.perception.pose_evidence import _fit_region
    from dexdemo.perception.pose_geometry import estimate
    from test_pose_corner_remediation import face

    rotation = np.array([[1., 1., 1.], [1., -1., 0.], [1., 1., -2.]])
    rotation /= np.linalg.norm(rotation, axis=1, keepdims=True)
    points = np.vstack([face(i) for i in range(3)]) @ rotation.T
    lower = np.array([.003, -.1, -.1])
    upper = np.array([.1, .1, .1])
    patch = points[(points[:, 0] >= lower[0])]
    raw = estimate(patch, "corner", "B4", .001)
    assert raw["status"] == "partial" and raw["origin_m"][0] < lower[0]
    fit = _fit_region(points, "corner", lower, upper, .001)
    assert (fit["status"], fit["origin_m"], fit["observable"]) == ("unknown", None, [])
    assert fit["reason"] == "corner_outside_task_region"
