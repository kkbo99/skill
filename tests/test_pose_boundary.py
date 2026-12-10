from dataclasses import replace

import numpy as np
import pytest

from dexdemo.perception.geometry import reconstruct
from dexdemo.perception.rgbd import RGBDFrame
from test_pose_evidence import inputs


def frame_fixture(background):
    mask = np.zeros((25, 33), bool)
    mask[5:20, 6:27] = True
    depth = np.where(mask, .6, background)
    frame = RGBDFrame(np.zeros((*mask.shape, 3), np.uint8), depth, np.isfinite(depth),
                      np.array([[300., 0., 16.], [0., 300., 12.], [0., 0., 1.]]),
                      np.eye(4), "fixed", "base", "sim", 0, 0, 0, "fixture")
    return frame, mask


@pytest.mark.parametrize("background,relation", [(.65, "farther"), (.55, "nearer"), (.6, "continuous"),
                                                 (np.nan, "unmeasured")])
def test_contour_evidence_distinguishes_occluder_and_missing_depth(background, relation):
    from dexdemo.perception.pose_boundary import summarize_boundary
    frame, mask = frame_fixture(background)
    surface = reconstruct(frame, mask)
    evidence = summarize_boundary(frame, mask, surface, [-1., -1., 0.], [1., 1., 1.], .003)
    assert evidence["contour_pixels"] > 0
    assert evidence[relation] == evidence["contour_pixels"]
    assert evidence["tangent_pixels"] > 0


def test_interior_task_crop_creates_no_new_observed_contour():
    from dexdemo.perception.pose_boundary import summarize_boundary
    frame, mask = frame_fixture(.65)
    summary = summarize_boundary(frame, mask, reconstruct(frame, mask),
                                 [-.006, -.006, .59], [.006, .006, .61], .003)
    assert summary["contour_pixels"] == 0


def test_planning_edge_requires_object_boundary_publication(monkeypatch):
    from dexdemo.perception.pose_evidence import estimate_region, assess_pose
    from dexdemo.perception import pose_geometry
    graph, session, atlas, version, region, _ = inputs()
    def candidate(*args):
        return dict(status="partial", observable=["edge_origin"], origin_m=[.02,0.,.6],
                    direction=[1.,0.,0.], radius_m=None, normal=[0.,0.,1.],
                    method="edge_fixture", inliers=40, stability={}, residual_m=0., reason=None)
    monkeypatch.setattr(pose_geometry, "estimate", candidate)
    evidence = estimate_region(graph, session, atlas, version, region, "edge", now_ns=100)
    record = evidence.consume(graph, session, atlas, region, now_ns=100)
    assert record["result"]["status"] == "unknown"
    assert record["result"]["origin_m"] is None
    assert record["result"]["observable"] == []
    assert len(record["boundary_observations"]) == 2
    assert "pose_unobservable" in assess_pose(evidence, graph, session, atlas, region, [], now_ns=100).reasons
    admission = session._admitted_views[0]
    session._admitted_views[0] = replace(admission, instance_mask=~admission.instance_mask)
    with pytest.raises(ValueError, match="scene_observation_mismatch"):
        evidence.consume(graph, session, atlas, region, now_ns=100)


def test_missing_exterior_neighbor_is_visible_even_with_a_measured_depth_step():
    from dexdemo.perception.pose_boundary import summarize_boundary
    frame, mask = frame_fixture(.65)
    depth = frame.depth_m.copy()
    depth[4, 6] = np.nan
    frame = replace(frame, depth_m=depth, valid=np.isfinite(depth))
    summary = summarize_boundary(frame, mask, reconstruct(frame, mask),
                                 [-1., -1., 0.], [1., 1., 1.], .003)
    corner = next(row for row in summary["samples"] if row["uv"] == [6, 5])
    assert corner["exterior_depth"] == "mixed"
    assert corner["unmeasured_exterior_neighbors"] == 1
