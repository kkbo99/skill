from dataclasses import replace

import numpy as np
import pytest

from dexdemo.perception.occupancy import EventHint, OccupancyConfig, OccupancyMap, ScanView
from dexdemo.perception.rgbd import RGBDFrame


def frame(depth=.42, stamp=1, camera="fixed", scene="table", rgb=0):
    depth = np.full((1, 1), depth, dtype=float)
    return RGBDFrame(np.full((1, 1, 3), rgb, np.uint8), depth, np.isfinite(depth),
                     np.eye(3), np.eye(4), camera, "world", "sim", stamp, stamp, stamp, scene)


def map_for_test(**options):
    return OccupancyMap(replace(OccupancyConfig(), resolution_m=.05, **options))


def add(atlas, *frames, **options):
    return atlas.update(tuple(ScanView(f) for f in frames), calibration="v1", **options)


def test_nearer_surface_clears_only_pre_surface_and_preserves_hidden_history():
    atlas = map_for_test()
    add(atlas, frame(.62), frame(.22, camera="wrist"))
    updated = add(atlas, frame(.42, 2))
    assert updated.query((0, 0, 4)) == "free"
    assert updated.query((0, 0, 8)) == "occupied"
    assert updated.query((0, 0, 12)) == "occupied"
    assert updated.query((0, 0, 13)) == "unknown"


def test_invalid_depth_and_self_mask_cannot_clear_existing_surface():
    atlas = map_for_test(max_range_m=.9)
    add(atlas, frame(.42))
    for i, bad in enumerate((np.nan, .0006, 1.5), 2):
        assert add(atlas, frame(bad, i)).query((0, 0, 8)) == "occupied"
    masked = atlas.update((ScanView(frame(.82, 5), np.ones((1, 1), bool)),), calibration="v1")
    assert masked.query((0, 0, 8)) == "occupied"
    assert masked.query((0, 0, 11)) == "unknown"


def test_cross_camera_conflict_repeated_and_version_rollback():
    atlas = map_for_test()
    data = (frame(.22), frame(.62, camera="wrist"))
    state = add(atlas, *data)
    assert state.query((0, 0, 4)) == "conflict"
    assert state.query((0, 0, 12)) == "occupied"
    with pytest.raises(ValueError, match="duplicate|stale"):
        add(atlas, *data)
    assert atlas.current is state
    second = add(atlas, frame(.42, 2), expected_version=state.version)
    with pytest.raises(ValueError, match="version"):
        atlas.verify(state.version)
    assert atlas.verify(second.version) is second
    with pytest.raises(ValueError, match="scene_changed"):
        add(atlas, frame(.42, 3, scene="different"), expected_version=second.version)
    assert atlas.current is None and atlas.historical is second


def test_failed_events_mark_pending_without_inventing_free_and_late_event_is_rejected():
    atlas = map_for_test()
    state = add(atlas, frame(.42))
    hint = EventHint("failed-1", 1, 2, "table", "cup:1", (-.01, -.01, .39), (.05, .05, .46),
                     "after_attempt", "failed")
    now = atlas.update((), calibration="v1", expected_version=state.version, events=(hint,))
    assert now.query((0, 0, 8)) == "pending"
    assert state.query((0, 0, 8)) == "occupied"
    assert add(atlas, frame(np.nan, 3), events=(hint,)).query((0, 0, 8)) == "pending"
    verified = add(atlas, frame(.42, 4))
    assert verified.query((0, 0, 8)) == "occupied"


def test_capacity_failure_is_atomic_and_clock_age_is_explicit():
    atlas = map_for_test(max_cells=10, max_age_ns=2)
    one = add(atlas, frame(.22))
    with pytest.raises(ValueError, match="capacity"):
        add(atlas, frame(.62, 2))
    assert atlas.current is one
    assert add(atlas, frame(np.nan, 5)).query((0, 0, 4)) == "expired"


def test_event_at_camera_time_cannot_revalidate_old_region():
    atlas = map_for_test()
    initial = add(atlas, frame(.42))
    hint = EventHint("result", 1, 2, "table", "cup:1", (-.01, -.01, .38), (.05, .05, .46),
                     "after_attempt", "reported_success")
    pending = add(atlas, frame(.62, 2), events=(hint,), expected_version=initial.version)
    assert pending.query((0, 0, 8)) == "pending"
    assert add(atlas, frame(.62, 3)).query((0, 0, 8)) == "free"


def test_snapshot_digest_covers_claims_without_mutating_original():
    atlas = map_for_test()
    snapshot = add(atlas, frame())
    assert snapshot.evidence_version() == snapshot.version
    edited = replace(snapshot, entries=(replace(snapshot.entries[0], state="conflict"), *snapshot.entries[1:]))
    assert edited.evidence_version() != snapshot.version
    assert atlas.verify(snapshot.version) is snapshot


def make_scene_pair(stamp, detections=True):
    from dexdemo.perception.rgbd import RGBDPair
    from dexdemo.perception.scene_geometry import InstanceMask

    def view(camera):
        return RGBDFrame(np.zeros((12, 16, 3), np.uint8), np.full((12, 16), .42), np.ones((12, 16), bool),
                         np.array([[100., 0., 7.5], [0., 100., 5.5], [0., 0., 1.]]),
                         np.eye(4), camera, "world", "sim", stamp, stamp, stamp, "table")
    pair = RGBDPair(view("fixed"), view("wrist"), 0)
    masks = [InstanceMask("cup", "x", pair.fixed.valid)] if detections else []
    return pair, masks


def test_graph_join_requires_exact_scan_and_native_publish_is_atomic():
    from dexdemo.core.task_spec import Predicate, TaskSpec
    from dexdemo.perception.scene_geometry import SceneGeometry

    task = TaskSpec(id="inspect", action="grasp", timeout_s=1.,
                    goals=[Predicate(kind="held", subject="cup:1", unit="bool")])
    geometry = SceneGeometry(task=task, kinds={"cup": "rigid"})
    pair, masks = make_scene_pair(1)
    graph = geometry.update(pair, masks, masks, source=geometry.source)
    atlas = map_for_test()
    substituted = replace(pair.fixed, rgb=np.ones_like(pair.fixed.rgb))
    with pytest.raises(ValueError, match="scene_observation_mismatch"):
        add(atlas, substituted, pair.wrist, scene_graph=graph)
    assert atlas.current is None and atlas.backend.stats()["entries"] == 0
    first = add(atlas, pair.fixed, pair.wrist, scene_graph=graph)
    assert len(first.objects) == 1 and first.objects[0].status == "visible"
    assert first.objects[0].geometry_version == graph.nodes[0].state.geometry_version
    assert first.evidence_version() == first.version


def test_event_invalidates_existing_reconstruction_but_not_motion_authority():
    from dexdemo.core.task_spec import Predicate, TaskSpec
    from dexdemo.perception.reconstruction import ReconstructionConfig, ReconstructionSession
    from dexdemo.perception.scene_geometry import SceneGeometry

    task = TaskSpec(id="inspect", action="grasp", timeout_s=1.,
                    goals=[Predicate(kind="held", subject="cup:1", unit="bool")])
    pair, masks = make_scene_pair(1)
    geometry = SceneGeometry(task=task, kinds={"cup": "rigid"})
    graph = geometry.update(pair, masks, masks, source=geometry.source)
    session = ReconstructionSession(task, "cup:1", "v1", ReconstructionConfig())
    assert session.ingest_scene_view(graph, graph.nodes[0], pair.fixed, masks[0], "f", stationary=True).reason is None
    atlas = map_for_test()
    first = add(atlas, pair.fixed, pair.wrist, scene_graph=graph)
    hint = EventHint("failed-1", 1, 2, "table", "cup:1", (-.2, -.2, .36), (.2, .2, .55),
                     "after_attempt", "failed")
    updated = atlas.update((), calibration="v1", events=(hint,), expected_version=first.version)
    with pytest.raises(ValueError, match="version"):
        session.apply_spatial_evidence(atlas, first.version)
    assert session.apply_spatial_evidence(atlas, updated.version).reason == "spatial_instance_changed"
    assert len(session.historical_points) and not len(session.points)


def test_bounded_events_and_age_fail_closed():
    atlas = map_for_test(max_events=2, max_age_ns=10)
    baseline = add(atlas, frame())
    first = EventHint("one", 1, 2, "table", "cup:1", (-.1, -.1, .38), (.1, .1, .5), "phase", "failed")
    later = replace(first, id="three", sequence=3, stamp_ns=3)
    stale = replace(first, id="two", sequence=2, stamp_ns=2)
    updated = add(atlas, frame(stamp=3), events=(first, later, stale, first), expected_version=baseline.version)
    assert updated.outcomes == ("event_sequence_gap", "event_out_of_order", "duplicate_event")
    with pytest.raises(ValueError, match="expired"):
        atlas.verify(updated.version, now_ns=14)
    with pytest.raises(ValueError, match="event_capacity"):
        add(atlas, frame(stamp=4), events=(replace(first, id="four", sequence=4, stamp_ns=4),))
    assert atlas.verify(updated.version) is updated


def test_ray_grazing_voxel_without_visible_center_cannot_prove_free():
    atlas = map_for_test()
    observed = add(atlas, frame(.42))
    assert observed.query((0, 0, 0)) == "unknown"
    assert observed.query((0, 0, 4)) == "free"


def test_same_class_temporal_guesses_do_not_publish_as_current_identity():
    from dexdemo.core.task_spec import Predicate, TaskSpec
    from dexdemo.perception.scene_geometry import InstanceMask, SceneGeometry

    task = TaskSpec(id="inspect", action="grasp", timeout_s=1.,
                    goals=[Predicate(kind="held", subject="cup:1", unit="bool")])
    geometry = SceneGeometry(task=task, kinds={"cup": "rigid"})
    atlas = map_for_test()
    for stamp in (1, 2):
        pair, _ = make_scene_pair(stamp)
        left = np.zeros_like(pair.fixed.valid)
        left[:, :6] = True
        right = np.zeros_like(left)
        right[:, -6:] = True
        masks = [InstanceMask("cup", "left", left), InstanceMask("cup", "right", right)]
        graph = geometry.update(pair, masks, masks, source=geometry.source)
        updated = add(atlas, pair.fixed, pair.wrist, scene_graph=graph)
        assert len(updated.objects) == 2
    assert all(obj.status == "conflict" and obj.invalidates_reconstruction for obj in updated.objects)


def test_new_occluder_retires_prior_free_without_editing_hidden_occupied():
    atlas = map_for_test()
    history = add(atlas, frame(.62))
    assert history.query((0, 0, 8)) == "free"
    assert history.query((0, 0, 12)) == "occupied"
    now = add(atlas, frame(.22, 2))
    assert now.query((0, 0, 8)) == "expired"
    assert now.query((0, 0, 12)) == "occupied"


def test_multiple_events_for_same_instance_preserve_both_regions():
    atlas = map_for_test()
    add(atlas, frame(.42))
    first = EventHint("A", 1, 2, "table", "cup:1", (-.1, -.1, .38), (.1, .1, .46), "after", "failed")
    second = replace(first, id="B", sequence=2, lower_m=(-.1, -.1, .48), upper_m=(.1, .1, .56))
    result = add(atlas, frame(.62, 2), events=(first, second))
    assert result.query((0, 0, 8)) == "pending"
    assert add(atlas, frame(.62, 3)).query((0, 0, 8)) == "free"


def planning_scene(stamp=1):
    from dexdemo.core.task_spec import Predicate, TaskSpec
    from dexdemo.perception.scene_geometry import SceneGeometry

    geometry = SceneGeometry(task=TaskSpec(id="inspect", action="grasp", timeout_s=1.,
                             goals=[Predicate(kind="held", subject="cup:1", unit="bool")]),
                             kinds={"cup": "rigid"})
    pair, masks = make_scene_pair(stamp)
    graph = geometry.update(pair, masks, masks, source=geometry.source)
    atlas = map_for_test()
    snapshot = add(atlas, pair.fixed, pair.wrist, scene_graph=graph)
    return geometry, graph, atlas, snapshot


def test_stale_graph_cannot_export_objects():
    from dexdemo.perception.scene_geometry import planning_states

    geometry, graph, atlas, snapshot = planning_scene()
    next_pair, masks = make_scene_pair(2)
    geometry.update(next_pair, masks, masks, source=geometry.source)
    assert not graph.is_current
    with pytest.raises(ValueError, match="scene_frame_stale"):
        planning_states(graph)


def test_pending_map_object_cannot_export():
    from dexdemo.perception.scene_geometry import planning_states

    _, graph, atlas, snapshot = planning_scene()
    hint = EventHint("failed", 1, 2, "table", "cup:1", (-.2, -.2, .36), (.2, .2, .55), "after", "failed")
    changed = atlas.update((), calibration="v1", events=(hint,), expected_version=snapshot.version)
    assert graph.is_current and changed.objects[0].status == "pending"
    assert not planning_states(graph, occupancy=atlas, occupancy_version=changed.version, now_ns=2)


def test_planning_export_requires_current_map_graph_epoch_and_age():
    from dexdemo.perception.scene_geometry import planning_states

    _, graph, atlas, snapshot = planning_scene()
    with pytest.raises(ValueError, match="current_occupancy"):
        planning_states(graph)
    states = planning_states(graph, occupancy=atlas, occupancy_version=snapshot.version, now_ns=1)
    assert [state.instance for state in states] == ["cup:1"]
    assert states[0].pose is None
    _, another, _, _ = planning_scene()
    with pytest.raises(ValueError, match="occupancy_scene_mismatch"):
        planning_states(another, occupancy=atlas, occupancy_version=snapshot.version, now_ns=1)
    with pytest.raises(ValueError, match="scene_observation_expired"):
        planning_states(graph, occupancy=atlas, occupancy_version=snapshot.version, now_ns=300_000_002)
    with pytest.raises(ValueError, match="map_observation_expired"):
        planning_states(graph, occupancy=atlas, occupancy_version=snapshot.version, now_ns=500_000_002)
    with pytest.raises(ValueError, match="calibration_changed"):
        atlas.update((), calibration="v2", expected_version=snapshot.version)
    with pytest.raises(ValueError, match="map_version"):
        planning_states(graph, occupancy=atlas, occupancy_version=snapshot.version, now_ns=2)


@pytest.mark.parametrize("changes", [
    {"revision": 3}, {"geometry_version": "different"}, {"observed_ns": 0},
    {"status": "occluded"}, {"status": "expired"}, {"status": "conflict"},
    {"invalidates_reconstruction": True},
])
def test_planning_export_filters_invalid_instance_dispositions(changes):
    from dexdemo.perception.scene_geometry import planning_states

    _, graph, atlas, snapshot = planning_scene()
    edited = replace(snapshot, objects=(replace(snapshot.objects[0], **changes),))
    atlas._snapshot = replace(edited, version=edited.evidence_version())
    assert not planning_states(graph, occupancy=atlas, occupancy_version=atlas.current.version, now_ns=1)


def test_pending_regions_preserve_unseen_cells_with_asynchronous_cameras():
    atlas = map_for_test(max_skew_ns=3)
    add(atlas, frame(.62, 0))
    add(atlas, frame(.42))
    first = EventHint("A", 1, 2, "table", "cup:1", (-.1, -.1, .38), (.1, .1, .46), "after", "failed")
    second = replace(first, id="B", sequence=2, stamp_ns=3, lower_m=(-.1, -.1, .4), upper_m=(.1, .1, .56))
    # The fixed camera is newer than A but predates B. Its free ray cannot
    # discharge the overlapping cell, and the later wrist frame has no depth.
    result = add(atlas, frame(.62, 3), frame(np.nan, 4, camera="wrist"), events=(first, second))
    assert result.query((0, 0, 8)) == "pending"
    assert {region.hint.id for region in result.pending_regions} == {"A", "B"}
    assert all((0, 0, 8) in region.unresolved for region in result.pending_regions)
    # Later free evidence covers A and the common cell. The front surface
    # occludes the remaining part of B, which must stay independently pending.
    partial = add(atlas, frame(.52, 5), events=(second, replace(first, id="old")))
    assert partial.outcomes[:2] == ("duplicate_event", "event_out_of_order")
    assert partial.query((0, 0, 8)) == "free"
    assert {region.hint.id for region in partial.pending_regions} == {"B"}
    assert partial.query((0, 0, 10)) == "occupied"
    assert partial.query((0, 0, 9)) == "pending"
    done = add(atlas, frame(.70, 6))
    assert done.query((0, 0, 9)) == "free"
    assert not done.pending_regions


def test_planning_ignores_offline_replay_without_dynamic_occupancy(tmp_path):
    from scripts.perception.scene_replay import write_snapshot

    geometry, graph, _, _ = planning_scene()
    snapshot = write_snapshot(tmp_path, graph, geometry.task, 0, "numpy")
    assert snapshot["arch01"]["candidate_objects"] == []
    assert snapshot["arch01"]["readiness"] == "occupancy_evidence_required"


def test_planning_export_expires_oldest_bound_camera_view():
    from dexdemo.perception.rgbd import RGBDPair
    from dexdemo.perception.scene_geometry import SceneGeometry, planning_states

    prototype, _, _, _ = planning_scene()
    geometry = SceneGeometry(task=prototype.task, kinds=prototype.kinds)
    early, masks = make_scene_pair(1)
    late, _ = make_scene_pair(20_000_001)
    pair = RGBDPair(early.fixed, late.wrist, 20_000_000)
    graph = geometry.update(pair, masks, masks, source=geometry.source)
    atlas = map_for_test()
    snapshot = add(atlas, pair.fixed, pair.wrist, scene_graph=graph)
    assert planning_states(graph, occupancy=atlas, occupancy_version=snapshot.version, now_ns=20_000_001)
    assert not planning_states(graph, occupancy=atlas, occupancy_version=snapshot.version, now_ns=250_000_002)
