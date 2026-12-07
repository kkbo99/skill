"""Read-only ROS 2 diagnostics. Lists and subscribes; never publishes a command, calls an action or
changes a parameter. The only service used is controller_manager's list_* (read-only)."""
from __future__ import annotations

import json
import os
import time

from dexdemo.config import Config


def collect(config: Config, seconds: float = 3.0) -> dict:
    import rclpy
    from rclpy.action import get_action_names_and_types
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import CameraInfo, Image, JointState
    from tf2_msgs.msg import TFMessage
    if not rclpy.ok():
        rclpy.init()
    node = rclpy.create_node("dexdemo_readonly_check")
    end = time.time() + seconds
    while time.time() < end:
        rclpy.spin_once(node, timeout_sec=0.1)
    topics = dict(node.get_topic_names_and_types())
    services = dict(node.get_service_names_and_types())
    joints, frames, images, infos = {}, set(), {}, {}

    def on_joints(topic, m):
        joints[topic] = {n: {"position": m.position[i] if i < len(m.position) else None,
                             "effort": m.effort[i] if i < len(m.effort) else None} for i, n in enumerate(m.name)}
    keep = []
    for name, types in topics.items():
        if "sensor_msgs/msg/JointState" in types:
            keep.append(node.create_subscription(JointState, name, lambda m, t=name: on_joints(t, m), qos_profile_sensor_data))
        elif "sensor_msgs/msg/Image" in types:
            keep.append(node.create_subscription(Image, name, lambda m, t=name: images.setdefault(t, []).append((m.width, m.height, m.encoding, m.header.frame_id)), qos_profile_sensor_data))
        elif "sensor_msgs/msg/CameraInfo" in types:
            keep.append(node.create_subscription(CameraInfo, name, lambda m, t=name: infos.update({t: {"frame": m.header.frame_id, "calibrated": m.k[0] > 0}}), qos_profile_sensor_data))
        elif name in ("/tf", "/tf_static"):
            from rclpy.qos import DurabilityPolicy, QoSProfile
            qos = QoSProfile(depth=100, durability=DurabilityPolicy.TRANSIENT_LOCAL if name == "/tf_static" else DurabilityPolicy.VOLATILE)
            keep.append(node.create_subscription(TFMessage, name, lambda m: frames.update(f"{t.header.frame_id} -> {t.child_frame_id}" for t in m.transforms), qos))
    end = time.time() + seconds
    while time.time() < end:
        rclpy.spin_once(node, timeout_sec=0.05)
    controllers = {}
    for name, types in services.items():
        kind = {"controller_manager_msgs/srv/ListControllers": ("ListControllers", "controller"),
                "controller_manager_msgs/srv/ListHardwareInterfaces": ("ListHardwareInterfaces", None)}.get(types[0])
        if not kind:
            continue
        try:
            import controller_manager_msgs.srv as srv
            cls = getattr(srv, kind[0])
            client = node.create_client(cls, name)
            future = client.call_async(cls.Request())
            rclpy.spin_until_future_complete(node, future, timeout_sec=2.0)
            r = future.result()
            controllers[name] = None if r is None else (
                [f"{c.name} [{c.type}] {c.state}" for c in r.controller] if kind[1] else
                {"command": [i.name for i in r.command_interfaces], "state": [i.name for i in r.state_interfaces]})
        except Exception as exc:
            controllers[name] = f"unavailable: {exc}"
    expected = {k: v for k, v in (config.get("controllers.controllers") or {}).items() if v and ("topic" in k or "action" in k or "service" in k)}
    actions = dict(get_action_names_and_types(node))
    present = {*topics, *services, *actions}
    report = {
        "ros_distro": os.environ.get("ROS_DISTRO"), "ros_domain_id": os.environ.get("ROS_DOMAIN_ID", "0 (default)"),
        "rmw": rclpy.get_rmw_implementation_identifier(),
        "dds": {k: os.environ.get(k) for k in ("ROS_LOCALHOST_ONLY", "ROS_AUTOMATIC_DISCOVERY_RANGE", "FASTRTPS_DEFAULT_PROFILES_FILE", "CYCLONEDDS_URI")},
        "nodes": sorted(f"{ns.rstrip('/')}/{n}" for n, ns in node.get_node_names_and_namespaces() if n != node.get_name()),
        "planning_interfaces": {name: types for name, types in {**services, **actions}.items()
                                if any(t.startswith("moveit_msgs/") or t.endswith("/FollowJointTrajectory")
                                       for t in types)},
        "topics": topics, "services": services, "actions": actions, "joint_states": joints,
        "controllers_and_interfaces": controllers, "tf_edges": sorted(frames),
        "cameras": {t: {"size": v[0][:2], "encoding": v[0][2], "frame": v[0][3], "hz": round(len(v) / seconds, 1)} for t, v in images.items()},
        "camera_info": infos,
        "configured_but_absent": {k: n for k, v in expected.items() for n in (v if isinstance(v, list) else [v]) if n not in present}}
    node.destroy_node()
    rclpy.try_shutdown()
    return report


def main(config: Config, seconds: float) -> None:
    print(json.dumps(collect(config, seconds), indent=1, ensure_ascii=False, default=str))
