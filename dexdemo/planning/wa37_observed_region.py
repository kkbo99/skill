"""Host-side #47 publication consumer for fixed-hand, world-frame palm proposals."""
import numpy as np

from .wa37_geometry import Rejected, quaternion, vector
from .wa37_motion import digest


def region_goal(evidence, graph, session, atlas, region, *, now_ns, instance, region_id,
                scene_version, max_sigma_m, required_observables, hand_shape_ref,
                palm_xyzw, offset_world_m):
    """Use a live local origin. Orientation and translation offset are explicit planner inputs.

    The caller supplies the task tolerances and the expected instance, region and scene
    from its own request. Pass the returned goal directly to plan_motion on either backend.
    """
    from dexdemo.perception.pose_evidence import PoseEvidence

    if type(evidence) is not PoseEvidence:
        raise Rejected("unpublished_pose_evidence")
    record = evidence.consume(graph, session, atlas, region, now_ns=now_ns)
    roi = record["region"]
    frame = record.get("affordance_frame")
    if (record["source"] != "semantic_prediction" or record["instance"] != instance or
            record["scene_version"] != scene_version or record["base"] != "world" or
            (roi["source"], roi["id"], roi["action"]) != ("affordance", region_id, "grasp") or
            not frame or frame["to_frame"] != "world" or frame["unit"] != "m"):
        raise Rejected("task_region_binding_mismatch")
    if not np.isfinite(max_sigma_m) or not 0 < record["sigma_m"] <= max_sigma_m:
        raise Rejected("pose_uncertainty_exceeded")
    result = record["result"]
    observable = set(result["observable"])
    if (result["status"] == "unknown" or set(required_observables) - observable or
            not observable.intersection({"visible_origin", "circle_center", "corner_origin", "edge_origin"})):
        raise Rejected("pose_unobservable")
    origin = vector(result["origin_m"], 3)
    if not np.all((vector(roi["lower_m"], 3) <= origin) & (origin < vector(roi["upper_m"], 3))):
        raise Rejected("origin_outside_task_region")
    binding = dict(version=evidence.version, instance=instance, region_id=region_id,
                   scene_version=scene_version, task=record["task"], status=result["status"],
                   observable=result["observable"], required_observables=sorted(required_observables),
                   sigma_m=record["sigma_m"], max_sigma_m=max_sigma_m)
    # The measured AFF transform locates collision geometry independently of
    # the partial local fit. A measured part transform cannot place its parent.
    if frame["part"] is None and frame["pose"]["child"] == instance:
        binding["object_pose"] = dict(frame=frame["to_frame"], position=frame["pose"]["xyz_m"],
                                      xyzw=frame["pose"]["xyzw"])
    goal = dict(palm_pose_ref=dict(frame="world", position=(origin + vector(offset_world_m, 3)).tolist(),
                                   xyzw=quaternion(palm_xyzw).tolist()),
                hand_shape_ref=hand_shape_ref, task_pose_ref=binding)
    return dict(candidate_id=digest(goal), **goal)
