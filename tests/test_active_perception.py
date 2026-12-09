from dataclasses import replace

import numpy as np
import pytest

from dexdemo.core.task_spec import Predicate, TaskSpec
from dexdemo.perception.active_perception import ActiveConfig, TaskRegion, ViewCandidate, assess, score_views
from dexdemo.perception.occupancy import Cell, OccupancyConfig, OccupancyMap, ScanView
from dexdemo.perception.reconstruction import ReconstructionConfig, ReconstructionSession
from dexdemo.perception.rgbd import RGBDFrame


REGION = TaskRegion("grasp-patch", (-.01, -.01, .4), (.09, .09, .5))
TASK = TaskSpec(id="task40", action="grasp", timeout_s=1.,
                goals=[Predicate(kind="held", subject="cup:1", unit="bool")])


def frame(stamp=1, valid=True):
    return RGBDFrame(np.zeros((12, 12, 3), np.uint8), np.full((12, 12), .6),
                     np.full((12, 12), valid, bool), np.array([[100., 0., 5.5], [0., 100., 5.5], [0., 0., 1.]]),
                     np.eye(4), "fixed", "world", "simulation", stamp, stamp, stamp, "scene")


def candidate(name="candidate"):
    return ViewCandidate(name, np.eye(4), np.array([[15., 0., 12.], [0., 15., 12.], [0., 0., 1.]]),
                         24, 24, .1, "reachable", 100, "scene", "cal")


def setup():
    session = ReconstructionSession(TASK, "cup:1", "cal", ReconstructionConfig(), source="oracle_fixture")
    atlas = OccupancyMap(OccupancyConfig(resolution_m=.1))
    initial = frame()
    session.ingest(initial, initial.valid, "allowed", stationary=True)
    snapshot = atlas.update((ScanView(initial),), calibration="cal", source="oracle_fixture")
    return session, atlas, snapshot


def test_known_blocker_yields_no_gain_even_under_generic_strategy():
    _, _, snapshot = setup()
    snapshot = replace(snapshot, entries=(Cell((0, 0, 2), "occupied", 1),))
    for strategy in ("generic", "uncertainty"):
        score, = score_views(snapshot, REGION, [candidate()], now_ns=1, strategy=strategy)
        assert score.critical_gain == 0
        if strategy == "uncertainty":
            assert score.reason == "zero_gain"


def test_unknown_path_is_neither_a_hard_block_nor_certain_transparency():
    _, _, snapshot = setup()
    snapshot = replace(snapshot, entries=())
    generic, = score_views(snapshot, REGION, [candidate()], now_ns=1, strategy="generic")
    viewed, = score_views(snapshot, REGION, [candidate()], now_ns=1, strategy="occlusion")
    assert 0 < viewed.gain < generic.gain


@pytest.mark.parametrize(("change", "expected"), [
    ({"feasibility": "unreachable"}, "unreachable"), ({"feasibility": "collision"}, "collision"),
    ({"valid_until_ns": 0}, "candidate_expired"), ({"scene_version": "other"}, "candidate_binding_mismatch"),
])
def test_invalid_candidate_cannot_produce_a_request(change, expected):
    session, atlas, snap = setup()
    result = assess(session, atlas, snap.version, REGION, [replace(candidate(), **change)], now_ns=1, sigma_m=.001)
    assert result.action == "insufficient_evidence"
    assert result.request is None and result.scores[0].reason == expected


def test_repeat_and_budget_never_imply_sufficiency():
    session, atlas, snap = setup()
    result = assess(session, atlas, snap.version, REGION, [candidate()], now_ns=1, observed_ids=("candidate",),
                    sigma_m=.001)
    assert result.action == "insufficient_evidence"
    assert result.scores[0].reason == "repeat_view"
    capped = assess(session, atlas, snap.version, REGION, [], now_ns=1, observed_ids=("first",),
                    config=ActiveConfig(max_views=1), sigma_m=.001)
    assert capped.action == "insufficient_evidence" and "view_budget_exhausted" in capped.reasons


def test_coverage_above_threshold_stops_without_scoring_another_view():
    session, atlas, _ = setup()
    pose = np.eye(4)
    pose[0, 3] = .05
    later = replace(frame(2), camera="wrist", T_base_optical=pose)
    session.ingest(later, later.valid, "second", stationary=True)
    snap = atlas.update((ScanView(later),), calibration="cal", source="oracle_fixture")
    region = TaskRegion("plane", (-.09, -.09, .54), (.09, .09, .66))
    atlas._snapshot = replace(snap, entries=tuple(Cell((x, y, z), "occupied" if z == 5 else "free", 2)
                                                 for x in (-1, 0) for y in (-1, 0) for z in (2, 3, 4, 5)))

    def no_look():
        raise AssertionError("ready must not enumerate candidates")
        yield

    config = ActiveConfig(min_measured_coverage=.35, min_surface_views=2, max_surface_novelty=.7,
                          min_surface_parallax_deg=3., min_surface_corroboration=.2)
    decision = assess(session, atlas, snap.version, region, no_look(), now_ns=2, sigma_m=.001,
                      config=config, observed_ids=("one", "two"))
    assert decision.action == "ready_for_planning"
    assert not decision.scores and decision.request is None
    assert decision.metrics["measurement_sufficient"]
    assert decision.metrics["functional_surface_sufficient"]
    assert decision.metrics["clearance_sufficient"]
    blocked = replace(atlas._snapshot, entries=tuple(
        cell for cell in atlas._snapshot.entries if cell.state == "occupied"))
    atlas._snapshot = blocked
    decision = assess(session, atlas, snap.version, region, [], now_ns=2, sigma_m=.001, config=config)
    assert decision.metrics["functional_surface_sufficient"]
    assert not decision.metrics["clearance_sufficient"]
    assert "approach_clearance_unverified" in decision.reasons
    uncertainty = assess(session, atlas, snap.version, region, [], now_ns=2, sigma_m=None, config=config)
    assert uncertainty.action == "insufficient_evidence"
    assert "uncertainty_unknown" in uncertainty.reasons


def test_stale_map_identity_conflict_and_no_valid_depth_are_explicit():
    from dexdemo.perception.scene_geometry import SpatialNodeEvidence

    session, atlas, snap = setup()
    state = SpatialNodeEvidence("cup:1", 0, "g", "conflict", True, 1, ())
    atlas._snapshot = replace(snap, objects=(state,))
    assert assess(session, atlas, snap.version, REGION, [], now_ns=1).action == "invalidated"
    assert assess(session, atlas, "superseded", REGION, [], now_ns=1).action == "invalidated"
    atlas._snapshot = snap
    empty = frame(2, valid=False)
    session.ingest(empty, empty.valid, "missing", stationary=True)
    result = assess(session, atlas, snap.version, REGION, [], now_ns=2, sigma_m=.001)
    assert result.action == "insufficient_evidence" and "measurement_unavailable" in result.reasons


def test_versioned_request_binding_and_expiry():
    session, atlas, snap = setup()
    pose = np.eye(4)
    pose[0, 3] = .05
    candidate_view = replace(candidate(), T_base_optical=pose)
    result = assess(session, atlas, snap.version, REGION, [candidate_view], now_ns=1, sigma_m=.001)
    assert result.action == "request_observation" and result.request.expected_gain > 0
    result.request.verify(atlas, session, now_ns=1)
    with pytest.raises(ValueError, match="expired"):
        result.request.verify(atlas, session, now_ns=101)
    changed = replace(result.request, expected_gain=result.request.expected_gain + 1.)
    with pytest.raises(ValueError, match="binding_changed"):
        changed.verify(atlas, session, now_ns=1)


def test_existing_affordance_can_bind_a_base_frame_roi():
    from dexdemo.core.task_spec import AffordanceRegion

    region = AffordanceRegion(frame="world", region="handle", action="grasp", contact_policy="allowed",
                              points_m=[[0., 0., .5]], normals=[[0., 0., 1.]], evidence="observation-version")
    bound = TaskRegion.from_affordance(region, base="world", margin_m=.02)
    assert bound.upper_m == (.02, .02, .52)
    assert bound.source == "affordance" and bound.evidence == "observation-version"
    with pytest.raises(ValueError, match="base-frame"):
        TaskRegion.from_affordance(region, base="other", margin_m=.02)


def test_live_scene_does_not_authorize_unbound_reconstruction_or_caller_calibration():
    from dexdemo.perception.rgbd import RGBDPair
    from dexdemo.perception.scene_geometry import InstanceMask, SceneGeometry

    rgb = np.zeros((40, 40, 3), np.uint8)
    depth = np.full((40, 40), .60)
    valid = np.ones((40, 40), bool)
    K = np.array([[90., 0., 19.5], [0., 90., 19.5], [0., 0., 1.]])
    pose = np.eye(4)
    pose[0, 3] = .055
    fixed = replace(frame(), rgb=rgb, depth_m=depth, valid=valid, K=K)
    wrist = replace(fixed, camera="wrist", T_base_optical=pose)
    mask = InstanceMask("cup", "instance", valid)
    scene = SceneGeometry(task=TASK, kinds={"cup": "rigid"})
    graph = scene.update(RGBDPair(fixed, wrist, 0), [mask], [mask], source=scene.source)
    atlas = OccupancyMap(OccupancyConfig(resolution_m=.025))
    snap = atlas.update((ScanView(fixed), ScanView(wrist)), calibration="cal", scene_graph=graph)
    session = ReconstructionSession(TASK, "cup:1", "cal", ReconstructionConfig())
    assert session.ingest(fixed, valid, "fixed", stationary=True).reason is None
    assert session.ingest(wrist, valid, "wrist", stationary=True).reason is None
    region = TaskRegion("forged", (-.05, -.04, .48), (.08, .04, .61),
                        "affordance", "world", "nonexistent", "grasp")
    decision = assess(session, atlas, snap.version, region, [], now_ns=1,
                      graph=graph, sigma_m=0., uncertainty_source="calibrated")
    assert decision.action == "invalidated", decision
    assert decision.reasons == ("scene_evidence_required",)


def test_free_rays_and_dense_current_surface_do_not_establish_functional_completion():
    session, atlas, _ = setup()
    pose = np.eye(4)
    pose[0, 3] = .05
    later = replace(frame(2), camera="wrist", T_base_optical=pose)
    session.ingest(later, later.valid, "second", stationary=True)
    snap = atlas.update((ScanView(later),), calibration="cal", source="oracle_fixture")
    region = TaskRegion("plane", (-.09, -.09, .54), (.09, .09, .66))
    atlas._snapshot = replace(snap, entries=tuple(Cell((x, y, 5), "free", 2)
                                                 for x in (-1, 0) for y in (-1, 0)))
    decision = assess(session, atlas, snap.version, region, [], now_ns=2, sigma_m=.001,
                      config=ActiveConfig(min_measured_coverage=.35))
    assert decision.action == "insufficient_evidence"
    assert "functional_surface_unconfirmed" in decision.reasons
