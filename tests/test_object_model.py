from dataclasses import replace

import numpy as np
import pytest
from pydantic import ValidationError

from dexdemo.core.task_spec import ObjectState, Predicate, TaskSpec
from dexdemo.perception.scene_geometry import InstanceMask, SceneGeometry
from dexdemo.perception.reconstruction import ReconstructionConfig, ReconstructionSession
from dexdemo.perception.rgbd import RGBDPair
from test_active_evidence import EvidenceFixture, register_evidence, semantic_frame


def acquire(*, foreground=True, declared=False):
    task = TaskSpec(id="inspect", action="grasp", timeout_s=1.,
                    goals=[Predicate(kind="held", subject="lid:1", unit="bool")])
    provider = EvidenceFixture()
    owner = SceneGeometry(task=task, kinds={"lid": "rigid"} if declared else {},
                          stationary_scene=True, active_evidence=provider)
    masks, frames = [], []
    for i, camera in enumerate(("left", "right")):
        frame = semantic_frame(100, camera, .01 * i)
        mask = np.zeros(frame.valid.shape, bool)
        mask[3:13, 4-2*i:14-2*i] = True
        masks.append(InstanceMask("lid", camera + "-lid", mask))
        frames.append(replace(frame, depth_m=np.where(mask, .6, .8 if foreground else .6)))
    graph = owner.update(RGBDPair(*frames, 0), [masks[0]], [masks[1]], source="semantic_prediction")
    node, = graph.nodes
    session = ReconstructionSession(task, node.state.instance, "test-cal", ReconstructionConfig())
    from dexdemo.perception.semantic_observation import (
        FrameBinding, ModelProvenance, SemanticDetection, SemanticObservation, SemanticQuery,
    )
    semantics = {}
    for frame, mask in zip(frames, masks):
        child = mask.mask.copy()
        child[8:, :] = False
        semantics[frame.camera] = SemanticObservation(
            FrameBinding.from_frame(frame, session.calibration),
            ModelProvenance("unit-test", "ab"*20, "cc"*32, {}),
            (SemanticQuery("object", "lid", "lid"), SemanticQuery("part", "face", "face", "lid")),
            (SemanticDetection(mask.local_id, 0, mask.mask, (0, 0, 16, 16), .9),
             SemanticDetection("face", 1, child, (0, 0, 16, 16), .8)))
        register_evidence(provider, graph, node, frame, frame.camera, None, register_affordance=False)
        assert session.ingest_scene_view(graph, node, frame, mask, frame.camera, stationary=True).reason is None
    provider.semantic_observation = lambda binding: semantics.get(binding.camera)
    return graph, session, provider


def test_unknown_motion_retains_geometry_and_rejects_legacy_wire():
    from dexdemo.core.task_spec import UnknownMotionState, read_observed_state
    graph, _, _ = acquire()
    state = graph.nodes[0].state
    assert isinstance(state, UnknownMotionState) and state.kind == "unknown"
    assert len(graph.nodes[0].observed.xyz_m) and state.pose is None
    wire = state.model_dump(mode="json")
    assert read_observed_state(wire) == state
    with pytest.raises(ValidationError):
        ObjectState.model_validate(wire)
    for change in ({"kind": "elastic"}, {"schema_version": "future"}, {"mass_kg": 2.}):
        with pytest.raises(ValueError):
            read_observed_state(wire | change)
    with pytest.raises(ValueError, match="unknown_motion_kind"):
        state.as_planning_state()
    known = ObjectState(instance="known", revision=1, kind="prismatic", source="unknown")
    assert read_observed_state(known.model_dump(mode="json")) == known


def test_surface_publication_consumed_without_aff_or_pose_and_binds_calibration():
    from dexdemo.perception.object_model import publish_object_model
    graph, session, provider = acquire()
    evidence = publish_object_model(graph, session, now_ns=100)
    row = evidence.consume(graph, session, now_ns=100, required_observables=("visible_surface",), diagnostic=True)
    with pytest.raises(ValueError, match="unqualified_object_surface"):
        evidence.consume(graph, session, now_ns=100, required_observables=("visible_surface",))
    assert row["motion"] == {"kind": "unknown", "source": "unknown"}
    assert len(row["surfaces"]) == 2 and all(s["supported_pixels"] > 0 for s in row["surfaces"])
    assert row["sigma_m"] > 0
    assert all(p["relation"] == "contained_visible_pixels" for p in row["parts"])
    assert len(row["parts"]) == 2
    assert all(p["parent_instance"] == "lid:1" for p in row["parts"])
    with pytest.raises(ValueError, match="joint_axis"):
        evidence.consume(graph, session, now_ns=100, required_observables=("joint_axis",))
    with pytest.raises(ValueError):
        evidence.consume(graph, session, now_ns=10**12)
    provider.calibrations.clear()
    with pytest.raises(ValueError, match="calibration"):
        evidence.consume(graph, session, now_ns=100)


def test_depth_matching_background_preserves_candidate_without_surface_claim():
    from dexdemo.perception.object_model import publish_object_model
    graph, session, _ = acquire(foreground=False)
    evidence = publish_object_model(graph, session, now_ns=100)
    record = evidence.consume(graph, session, now_ns=100)
    assert all(s["valid_depth_pixels"] > 0 and not s["supported_pixels"] for s in record["surfaces"])
    with pytest.raises(ValueError, match="visible_surface"):
        evidence.consume(graph, session, now_ns=100, required_observables=("visible_surface",))


def test_joint_reference_and_observed_motion_remain_separate():
    from hashlib import sha256
    import json
    from scipy.spatial.transform import Rotation
    from dexdemo.perception.joint_model import joint_parameters

    graph, session, provider = acquire()
    from dexdemo.perception.object_model import publish_object_model
    evidence = publish_object_model(graph, session, now_ns=100)
    part = ("left", "face")
    ref = dict(schema_version="joint-reference-1", parent="lid:1", part="face",
               frame="lid:1", kind="revolute", axis=[0., 0., 1.], origin_m=[.1, 0., 0.],
               limits=[0., 1.5], unit="rad")
    states = []
    for i, angle in enumerate((0., .4, .9)):
        rot = Rotation.from_euler("z", angle)
        origin = np.array([.1, 0., 0.])
        states.append(dict(stamp_ns=90+i, observation_digest=str(i)*64,
                           transform=dict(parent="lid:1", child="face",
                                          xyz_m=(origin-rot.apply(origin)).tolist(), xyzw=rot.as_quat().tolist())))
    motions = dict(schema_version="joint-states-1", parent="lid:1", part="face", frame="lid:1",
                   clock=graph.clock, calibration=session.calibration, sigma_m=.001, sigma_rad=.005,
                   states=states)
    artifacts = {"reference": ref, "multi_state": motions}

    def resolve(binding, source):
        assert binding.instance == "lid:1" and binding.revision == 0 and binding.local_part == "face"
        raw = json.dumps(artifacts[source]).encode()
        return raw, sha256(raw).hexdigest()

    provider.joint_artifact = resolve
    reference = joint_parameters(evidence, graph, session, part, source="reference", now_ns=100, diagnostic=True)
    observed = joint_parameters(evidence, graph, session, part, source="multi_state", now_ns=100, diagnostic=True)
    assert reference["limits"] == [0., 1.5] and observed["limits"] is None
    assert observed["kind"] == "revolute" and abs(observed["axis"][2]) == pytest.approx(1.)
    np.testing.assert_allclose(observed["origin_m"], [.1, 0., 0.], atol=1e-12)
    states[2]["transform"]["xyz_m"][2] += .04
    with pytest.raises(ValueError, match="inconsistent"):
        joint_parameters(evidence, graph, session, part, source="multi_state", now_ns=100, diagnostic=True)
    states.pop()
    with pytest.raises(ValueError):
        joint_parameters(evidence, graph, session, part, source="multi_state", now_ns=100, diagnostic=True)
    provider.joint_artifact = lambda binding, source: (b"changed", "0"*64)
    with pytest.raises(ValueError, match="digest"):
        joint_parameters(evidence, graph, session, part, source="reference", now_ns=100, diagnostic=True)


def test_revising_hypothesis_invalidates_old_model_and_never_promotes_to_physical_kind():
    from dexdemo.perception.object_model import publish_object_model
    from dexdemo.core.task_spec import UnknownMotionState

    graph, session, _ = acquire(declared=True)
    evidence = publish_object_model(graph, session, now_ns=100)
    node = graph.nodes[0]
    assert node.state.kind == "rigid"
    new = graph._owner.revise_motion_hypothesis("lid:1", revision=0, kind="revolute", evidence="a"*64)
    assert not graph.is_current and new.is_current
    assert isinstance(new.nodes[0].state, UnknownMotionState)
    assert new.nodes[0].motion_hypothesis.kind == "revolute"
    assert new.nodes[0].state.revision == 1
    with pytest.raises(ValueError):
        evidence.consume(graph, session, now_ns=100)
    with pytest.raises(ValueError):
        evidence.consume(new, session, now_ns=100)
    with pytest.raises(ValueError):
        graph._owner.revise_motion_hypothesis("lid:1", revision=0, kind="unknown", evidence="b"*64)
    revised = graph._owner.revise_motion_hypothesis("lid:1", revision=1, kind="unknown", evidence="b"*64)
    assert revised.nodes[0].motion_hypothesis.kind == "unknown"


def test_semantic_provider_and_consumed_fit_digest_are_revalidated():
    from dexdemo.perception.object_model import publish_object_model
    graph, session, provider = acquire()
    evidence = publish_object_model(graph, session, now_ns=100, primitive="plane")
    row = evidence.consume(graph, session, now_ns=100, required_observables=("unoriented_normal",), diagnostic=True)
    assert row["fit"]["status"] == "partial" and "object_center" not in row["observable"]
    with pytest.raises(ValueError):
        replace(evidence, payload="{}").consume(graph, session, now_ns=100)
    provider.semantic_observation = lambda binding: None
    with pytest.raises(ValueError, match="verified_semantic"):
        evidence.consume(graph, session, now_ns=100)


def test_unknown_instance_cannot_bypass_ownership_in_task_pose_or_legacy_planner():
    from dexdemo.perception.occupancy import OccupancyConfig, OccupancyMap, ScanView
    from dexdemo.perception.pose_evidence import estimate_region
    from dexdemo.perception.scene_geometry import observed_states, planning_states
    graph, session, _ = acquire()
    atlas = OccupancyMap(OccupancyConfig(resolution_m=.03))
    snapshot = atlas.update(tuple(ScanView(a.frame) for a in session._admitted_views),
                            calibration=session.calibration, scene_graph=graph)
    args = dict(occupancy=atlas, occupancy_version=snapshot.version, now_ns=100)
    assert [s.kind for s in observed_states(graph, **args)] == ["unknown"]
    assert planning_states(graph, **args) == ()
    from dexdemo.perception.active_perception import TaskRegion
    region = TaskRegion("plane", (-1., -1., .5), (1., 1., .7), "affordance", graph.base, "fixture", "grasp")
    with pytest.raises(ValueError, match="unknown_motion_surface_unqualified"):
        estimate_region(graph, session, atlas, snapshot.version, region, "plane", now_ns=100)


def test_historical_spec35_replay_accepts_both_recorded_unknown_dispositions():
    from scripts.perception.spec35_geometry import novel_disposition
    old = dict(nodes=[], rejections=[dict(camera="left", local_id="d0", reason="undeclared_kind")])
    fresh = dict(nodes=[dict(label="novel", views=["left"], view_ids=["d0"],
                             state={"kind": "unknown"})], rejections=[])
    assert novel_disposition(old, "left", "d0") == "undeclared_kind"
    assert novel_disposition(fresh, "left", "d0") == "observed_unknown_kind"
    fresh["nodes"][0]["state"]["kind"] = "rigid"
    with pytest.raises(ValueError):
        novel_disposition(fresh, "left", "d0")


def test_multi_state_translation_reports_excursion_and_rejects_ambiguous_rotation_arc():
    from scipy.spatial.transform import Rotation
    from dexdemo.perception.joint_model import JointStates, _fit

    sample = dict(schema_version="joint-states-1", parent="body", part="slider", frame="body",
                  clock="simulation", calibration="cal-v1", sigma_m=.001, sigma_rad=.002, states=[])
    for i, offset in enumerate((0., .02, .04)):
        sample["states"].append(dict(stamp_ns=10+i, observation_digest=str(i)*64,
            transform=dict(parent="body", child="slider", xyz_m=[offset, 0., 0.], xyzw=[0., 0., 0., 1.])))
    result = _fit(JointStates.model_validate(sample))
    assert result["kind"] == "prismatic" and result["limits"] is None
    assert result["observed_excursion"] == pytest.approx(.04)
    for state, angle in zip(sample["states"], [0., 2., -2.]):
        state["transform"].update(xyz_m=[0., 0., 0.], xyzw=Rotation.from_euler("z", angle).as_quat().tolist())
    with pytest.raises(ValueError, match="wrap_ambiguous"):
        _fit(JointStates.model_validate(sample))
