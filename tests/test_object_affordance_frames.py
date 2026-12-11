"""ARCH-01 frame binding and real B-side task-pose consumption on measured-plane fixtures."""
from dataclasses import replace
from math import sqrt

import numpy as np
import pytest

from dexdemo.core.task_spec import AffordanceRegion, FramePose, ObjectState, PlanRequest
from dexdemo.perception.active_evidence import AffordancePublication
from dexdemo.perception.pose_evidence import assess_pose, estimate_region
from test_pose_evidence import inputs


def request_for(binding, task, *, part=None, source="observed"):
    frame = part or binding.instance
    # +90 degrees about Z and translation [0.02, -0.01, 0.6].
    pose = FramePose(parent="world", child=frame, xyz_m=[.02, -.01, .6],
                     xyzw=[0., 0., sqrt(.5), sqrt(.5)])
    target = ObjectState(instance=binding.instance, part=part, kind="rigid", source=source,
                         geometry_version=binding.geometry_version, revision=binding.revision,
                         pose=None if source == "unknown" else pose, observed_at_s=1e-7)
    affordance = AffordanceRegion(frame=frame, region="rim", action="grasp", contact_policy="allowed",
                                  points_m=[[.01, 0., 0.]], normals=[[1., 0., 0.]], evidence="test-aff")
    return PlanRequest(task=task, target=target, affordances=[affordance],
                       scene_version=binding.observation.scene_version, robot_version="fixture",
                       arm_names=["arm"], arm_rad=[0.], hand_names=["hand"], hand_rad=[0.], captured_at_s=1e-7)


def publish(binding, request, **changes):
    options = dict(margin_m=.04, pose_stamp_ns=100, transform_source="fixture-measured-frame/v1",
                   part_revision=2 if request.target.part else None)
    return AffordancePublication.from_plan_request(binding, request, **(options | changes))


@pytest.mark.parametrize("part", [None, "cup:1/lid"])
def test_object_and_part_regions_in_actual_pose_path(part):
    graph, session, atlas, version, _, provider = inputs()
    for binding in provider.affordances:
        pub = publish(binding, request_for(binding, session.task, part=part))
        provider.affordances[binding] = pub
    converted, region, trace = pub.in_base()
    np.testing.assert_allclose(converted.points_m, [[.02, 0., .6]], atol=1e-12)
    np.testing.assert_allclose(converted.normals, [[0., 1., 0.]], atol=1e-12)
    if part:
        # This scene contains only a parent mask. A translated lid ROI cannot certify lid pixels.
        with pytest.raises(ValueError, match="task_region_provenance"):
            estimate_region(graph, session, atlas, version, region, "plane", now_ns=100)
        return
    pose = estimate_region(graph, session, atlas, version, region, "plane", now_ns=100)
    record = pose.consume(graph, session, atlas, region, now_ns=100)
    assert record["result"]["status"] == "partial"
    assert record["affordance_frame"]["pose"] == trace["pose"]
    assert trace["from_frame"] == (part or session.instance)
    assert trace["to_frame"] == graph.base and trace["unit"] == "m"
    decision = assess_pose(pose, graph, session, atlas, region, [], now_ns=100,
                           required_observables=["hinge_axis"])
    assert "pose_unobservable" in decision.reasons
    for binding in provider.affordances:
        provider.affordances[binding] = publish(binding, request_for(binding, session.task, part=part),
                                                transform_source="fixture-measured-frame/v2")
    with pytest.raises(ValueError, match="superseded"):
        pose.consume(graph, session, atlas, region, now_ns=100)


@pytest.mark.parametrize("case", ["inverse", "foreign_camera", "stale", "oracle", "unknown", "reassociated",
                                  "geometry", "time", "wrong_task", "missing_part_revision"])
def test_unbound_frame_refused(case):
    _, session, _, _, _, provider = inputs()
    binding = next(iter(provider.affordances))
    request = request_for(binding, session.task, part="cup:1/lid",
                          source=case if case in {"oracle", "unknown"} else "observed")
    options = {}
    if case in {"inverse", "foreign_camera"}:
        pose = request.target.pose
        new = dict(parent=pose.child, child=pose.parent) if case == "inverse" else dict(parent="wrist")
        request = request.model_copy(update={"target": request.target.model_copy(
            update={"pose": pose.model_copy(update=new)})})
    elif case == "stale":
        options["pose_stamp_ns"] = 99
    elif case == "time":
        request = request.model_copy(update={"target": request.target.model_copy(update={"observed_at_s": 0.})})
    elif case in {"reassociated", "geometry", "wrong_task"}:
        binding = replace(binding, **{"reassociated": dict(revision=999), "geometry": dict(geometry_version="old"),
                                      "wrong_task": dict(task_digest="other")}[case])
    elif case == "missing_part_revision":
        options["part_revision"] = None
    with pytest.raises(ValueError):
        publish(binding, request, **options)


@pytest.mark.parametrize("revoked", ["affordance", "task_pose"])
def test_retraction_while_reading_calibration_is_fail_closed(revoked):
    graph, session, atlas, version, _, provider = inputs()
    for binding in provider.affordances:
        publication = publish(binding, request_for(binding, session.task))
        provider.affordances[binding] = publication
    _, region, _ = publication.in_base()
    pose = estimate_region(graph, session, atlas, version, region, "plane", now_ns=100)
    original = provider.calibration

    def retract(binding):
        if revoked == "task_pose":
            session._pose_publications.clear()
        else:
            provider.affordances.clear()
        return original(binding)

    provider.calibration = retract
    with pytest.raises(ValueError, match="superseded|provenance|unpublished"):
        pose.consume(graph, session, atlas, region, now_ns=100)


def test_affordance_using_different_physical_model_is_rejected():
    graph, session, atlas, version, _, provider = inputs()
    for binding in provider.affordances:
        request = request_for(binding, session.task)
        changed = request.model_copy(update={"target": request.target.model_copy(update={"kind": "compliant"})})
        publication = publish(binding, changed)
        provider.affordances[binding] = publication
    _, region, _ = publication.in_base()
    with pytest.raises(ValueError, match="task_region_provenance"):
        estimate_region(graph, session, atlas, version, region, "plane", now_ns=100)
