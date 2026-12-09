from dataclasses import replace
from hashlib import sha256

import numpy as np
import pytest

from dexdemo.core.task_spec import AffordanceRegion, Predicate, TaskSpec
from dexdemo.perception.active_perception import TaskRegion
from dexdemo.perception.reconstruction import ReconstructionConfig, ReconstructionSession, digest
from dexdemo.perception.rgbd import RGBDFrame, RGBDPair, observation_digest
from dexdemo.perception.scene_geometry import InstanceMask, SceneGeometry
from dexdemo.perception.uncertainty import NoiseModel


class EvidenceFixture:
    """Registered AFF and calibration fixture records for exact observations."""

    def __init__(self):
        self.affordances = {}
        self.calibrations = {}

    def affordance(self, binding):
        return self.affordances.get(binding)

    def calibration(self, binding):
        return self.calibrations.get(binding)


def semantic_frame(stamp, camera, offset):
    mask = np.ones((16, 16), bool)
    intrinsics = np.array([[120., 0., 7.5], [0., 120., 7.5], [0., 0., 1.]])
    pose = np.eye(4)
    pose[0, 3] = offset
    return RGBDFrame(np.zeros((*mask.shape, 3), np.uint8), np.full(mask.shape, .6), mask,
                     intrinsics, pose, camera, "world", "test-clock", stamp, stamp, stamp, "s40")


def register_evidence(provider, graph, node, frame, observation_id, affordance, *,
                      margin_m=.04, noise=.002, register_affordance=True, calibration="test-cal"):
    from dexdemo.perception.active_evidence import (
        AffordanceBinding, AffordancePublication, CalibratedObservation, ObservationBinding,
    )

    view = next(view for view in node.view_evidence if view.camera_id == frame.camera)
    binding = ObservationBinding(
        calibration=calibration, camera=frame.camera, base=frame.base, clock=frame.clock,
        scene_version=frame.scene_version, times_ns=frame.times_ns, observation_id=observation_id,
        observation_digest=observation_digest(frame), mask_digest=view.mask_digest,
        intrinsics=digest(frame.K, frame.valid.shape), pose=digest(frame.T_base_optical),
        image_size=frame.valid.shape[::-1],
    )
    model = NoiseModel(np.zeros((2, 2)), noise**2, np.zeros((3, 3)), np.zeros((3, 3)),
                       np.zeros((3, 3)), np.zeros((3, 3)))
    artifact = f"calibration-fixture/{frame.camera}"
    provider.calibrations[binding] = CalibratedObservation(
        binding, artifact, sha256(f"{artifact}:{noise}".encode()).hexdigest(), model)
    if register_affordance:
        claim = AffordanceBinding(
            task_digest=digest(graph._owner.task.model_dump(mode="json")),
            scene_stamp_ns=graph.stamp_ns, instance=node.state.instance, revision=node.state.revision,
            geometry_version=node.state.geometry_version, region_id=affordance.region,
            observation=binding,
        )
        provider.affordances[claim] = AffordancePublication(claim, affordance, margin_m)


def semantic_setup(*, attach_provider=True, admit_bound=True, noise=.002):
    task = TaskSpec(id="semantic-task", action="grasp", timeout_s=1.,
                    goals=[Predicate(kind="held", subject="cup:1", unit="bool")])
    provider = EvidenceFixture()
    owner = SceneGeometry(task=task, kinds={"cup": "rigid"}, stationary_scene=True,
                          active_evidence=provider if attach_provider else None)
    fixed, wrist = semantic_frame(100, "fixed", 0.), semantic_frame(100, "wrist", .04)
    masks = (InstanceMask("cup", "fcup", fixed.valid), InstanceMask("cup", "wcup", wrist.valid))
    graph = owner.update(RGBDPair(fixed, wrist, 0), [masks[0]], [masks[1]], source="semantic_prediction")
    node, = graph.nodes
    session = ReconstructionSession(task, node.state.instance, "test-cal", ReconstructionConfig())
    affordance = AffordanceRegion(
        frame="world", region="rim", action="grasp", contact_policy="allowed",
        points_m=[[.02, 0., .6]], normals=[[0., 0., -1.]], evidence="published-rim")
    for frame, mask in zip((fixed, wrist), masks):
        observation_id = frame.camera + "-100"
        register_evidence(provider, graph, node, frame, observation_id, affordance, noise=noise)
        result = (session.ingest_scene_view(graph, node, frame, mask, observation_id, stationary=True)
                  if admit_bound else session.ingest(frame, mask.mask, observation_id, stationary=True))
        assert result.reason is None
    region = TaskRegion.from_affordance(affordance, base="world", margin_m=.04)
    return owner, graph, session, provider, region, (fixed, wrist), masks


def test_verified_evidence_recomputes_uncertainty_from_admitted_rgbd():
    from dexdemo.perception.active_evidence import verify_semantic_evidence

    _, graph, session, _, region, _, _ = semantic_setup()
    verified = verify_semantic_evidence(graph, session, region)
    assert verified.affordance.region == "rim"
    assert .002 < verified.sigma_m < .00202
    assert len(verified.version) == 64
    assert verified.version == verify_semantic_evidence(graph, session, region).version


@pytest.mark.parametrize("change", [
    {"source": "test_roi"}, {"evidence": "unpublished"}, {"action": "rigid"}, {"base": "other"},
    {"lower_m": (-.021, -.04, .56)},
])
def test_caller_region_must_exactly_match_published_affordance(change):
    from dexdemo.perception.active_evidence import verify_semantic_evidence

    _, graph, session, _, region, _, _ = semantic_setup()
    with pytest.raises(ValueError, match="task_region_provenance_unavailable"):
        verify_semantic_evidence(graph, session, replace(region, **change))


def test_semantic_geometry_without_graph_admission_is_rejected():
    from dexdemo.perception.active_evidence import verify_semantic_evidence

    _, graph, session, _, region, _, _ = semantic_setup(admit_bound=False)
    with pytest.raises(ValueError, match="scene_evidence_required"):
        verify_semantic_evidence(graph, session, region)


def test_current_scene_revision_requires_current_affordance_publication():
    from dexdemo.perception.active_evidence import verify_semantic_evidence

    owner, graph, session, provider, region, frames, masks = semantic_setup()
    later = tuple(replace(frame, rgb_time_ns=200, depth_time_ns=200, pose_time_ns=200,
                          depth_m=frame.depth_m + .001) for frame in frames)
    current = owner.update(RGBDPair(*later, 0), [masks[0]], [masks[1]], source="semantic_prediction")
    with pytest.raises(ValueError, match="scene_frame_stale"):
        verify_semantic_evidence(graph, session, region)
    node, = current.nodes
    prior = next(iter(provider.affordances.values()))
    register_evidence(provider, current, node, later[0], "fixed-200", prior.affordance,
                      register_affordance=False)
    assert session.ingest_scene_view(current, node, later[0], masks[0], "fixed-200", stationary=True).reason is None
    with pytest.raises(ValueError, match="task_region_provenance_unavailable"):
        verify_semantic_evidence(current, session, region)
    register_evidence(provider, current, node, later[0], "fixed-200", prior.affordance)
    assert verify_semantic_evidence(current, session, region).sigma_m > 0
    historical = next(binding for binding in provider.calibrations if binding.observation_id == "fixed-100")
    provider.calibrations.pop(historical)
    with pytest.raises(ValueError, match="calibration_evidence_unavailable"):
        verify_semantic_evidence(current, session, region)


def test_replacing_an_admitted_record_cannot_borrow_other_frame_evidence():
    from dexdemo.perception.active_evidence import verify_semantic_evidence

    _, graph, session, _, region, _, _ = semantic_setup()
    session.records[0] = {**session.records[0], "observation": "wrist-100"}
    with pytest.raises(ValueError, match="scene_observation_mismatch"):
        verify_semantic_evidence(graph, session, region)


@pytest.mark.parametrize(("attach_provider", "noise", "reason"), [
    (False, .002, "semantic_evidence_provider_unavailable"),
    (True, 0., "calibration_uncertainty_invalid"),
])
def test_unsupported_or_zero_calibration_fails_closed(attach_provider, noise, reason):
    from dexdemo.perception.active_evidence import verify_semantic_evidence

    _, graph, session, _, region, _, _ = semantic_setup(attach_provider=attach_provider, noise=noise)
    with pytest.raises(ValueError, match=reason):
        verify_semantic_evidence(graph, session, region)


def test_calibration_publication_for_different_pose_is_rejected():
    from dexdemo.perception.active_evidence import verify_semantic_evidence

    _, graph, session, provider, region, _, _ = semantic_setup()
    binding, publication = next(iter(provider.calibrations.items()))
    provider.calibrations[binding] = replace(publication, binding=replace(binding, pose="other"))
    with pytest.raises(ValueError, match="calibration_evidence_unavailable"):
        verify_semantic_evidence(graph, session, region)


def test_changing_session_calibration_cannot_rebind_admitted_observations():
    from dexdemo.perception.active_evidence import verify_semantic_evidence

    _, graph, session, provider, region, frames, _ = semantic_setup()
    affordance = next(iter(provider.affordances.values())).affordance
    node, = graph.nodes
    for frame in frames:
        register_evidence(provider, graph, node, frame, frame.camera + "-100", affordance,
                          calibration="replacement")
    session.calibration = "replacement"
    with pytest.raises(ValueError, match="scene_observation_mismatch"):
        verify_semantic_evidence(graph, session, region)


def test_same_task_id_with_different_content_is_rejected():
    from dexdemo.perception.active_evidence import verify_semantic_evidence

    _, graph, session, _, region, _, _ = semantic_setup()
    session.task = session.task.model_copy(update={"timeout_s": 5.})
    with pytest.raises(ValueError, match="task_content_changed"):
        verify_semantic_evidence(graph, session, region)


def test_assess_uses_registered_uncertainty_and_can_accept_supported_semantic_evidence():
    from dexdemo.perception.active_perception import ActiveConfig, assess
    from dexdemo.perception.occupancy import OccupancyConfig, OccupancyMap, ScanView

    _, graph, session, provider, region, frames, _ = semantic_setup()
    atlas = OccupancyMap(OccupancyConfig(resolution_m=.03))
    snapshot = atlas.update(tuple(ScanView(frame) for frame in frames),
                            calibration=session.calibration, scene_graph=graph)
    config = ActiveConfig(min_roi_coverage=.15)
    result = assess(session, atlas, snapshot.version, region, [], now_ns=100,
                    graph=graph, sigma_m=0., uncertainty_source="calibrated", config=config)
    assert result.action == "ready_for_planning"
    assert .002 < result.metrics["sigma_m"] < .00202
    assert result.metrics["functional_surface_sufficient"] and result.metrics["clearance_sufficient"]

    provider.calibrations.clear()
    result = assess(session, atlas, snapshot.version, region, [], now_ns=100,
                    graph=graph, sigma_m=0., uncertainty_source="calibrated", config=config)
    assert (result.action, result.reasons) == ("invalidated", ("calibration_evidence_unavailable",))


def test_observation_request_rejects_replaced_calibration_publication():
    from dexdemo.perception.active_perception import ActiveConfig, ViewCandidate, assess
    from dexdemo.perception.occupancy import OccupancyConfig, OccupancyMap, ScanView

    _, graph, session, provider, region, frames, _ = semantic_setup()
    atlas = OccupancyMap(OccupancyConfig(resolution_m=.03))
    snapshot = atlas.update(tuple(ScanView(frame) for frame in frames),
                            calibration=session.calibration, scene_graph=graph)
    pose = frames[0].T_base_optical.copy()
    pose[0, 3] = -.05
    candidate = ViewCandidate("next", pose, frames[0].K, 16, 16, 0., "reachable",
                              1000, graph.scene_version, session.calibration, "worker_a_verified")
    result = assess(session, atlas, snapshot.version, region, [candidate], now_ns=100, graph=graph,
                    config=ActiveConfig(min_views=3, min_roi_coverage=.15), strategy="generic")
    assert result.action == "request_observation"
    result.request.verify(atlas, session, now_ns=100)

    binding, publication = next(iter(provider.calibrations.items()))
    provider.calibrations[binding] = replace(publication, artifact_sha256=sha256(b"replacement").hexdigest())
    with pytest.raises(ValueError, match="observation_request_binding_changed"):
        result.request.verify(atlas, session, now_ns=100)
