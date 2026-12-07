"""ROS2RobotAdapter and ROS2Camera against a FAKE robot node over real DDS. Not a hardware test."""
import array
import shutil
import threading
import time

import numpy as np
import pytest
import yaml

rclpy = pytest.importorskip("rclpy")

from control_msgs.action import FollowJointTrajectory
from geometry_msgs.msg import TransformStamped
from moveit_msgs.srv import GetCartesianPath
from rclpy.action import ActionServer, CancelResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from sensor_msgs.msg import CameraInfo, Image, JointState
from std_msgs.msg import Bool
from tf2_ros import TransformBroadcaster
from trajectory_msgs.msg import JointTrajectoryPoint

from dexdemo.adapters.mock import MockRobotAdapter
from dexdemo.config import Config
from dexdemo.control import Control
from dexdemo.perception.camera import MockCamera
from dexdemo.safety import Authorizer


class FakeRobot:
    """Publishes the mock robot's state and executes trajectories sent to it."""

    def __init__(self, mock_config):
        self.sim = MockRobotAdapter(mock_config)
        self.sim.connect()
        self.camera = MockCamera(self.sim, mock_config)
        self.publishing = self.estop_ok = True
        self.goals = self.cancelled = 0
        n = self.node = rclpy.create_node("fake_robot")
        g = ReentrantCallbackGroup()
        self.js, self.es = n.create_publisher(JointState, "/joint_states", 10), n.create_publisher(Bool, "/estop_ok", 1)
        self.im, self.ci = n.create_publisher(Image, "/cam/image", 1), n.create_publisher(CameraInfo, "/cam/info", 1)
        self.tf = TransformBroadcaster(n)
        self.actions = [ActionServer(n, FollowJointTrajectory, f"/{k}/follow", lambda h, k=k: self.run(h, k), callback_group=g,
                                     cancel_callback=lambda h: CancelResponse.ACCEPT) for k in ("hand", "arm")]
        n.create_service(GetCartesianPath, "/compute_cartesian_path", self.plan, callback_group=g)
        n.create_timer(0.02, self.state, callback_group=g)
        n.create_timer(0.1, self.image, callback_group=ReentrantCallbackGroup())

    def transform(self, child, xyz, q, stamp):
        t = TransformStamped()
        t.header.stamp, t.header.frame_id, t.child_frame_id = stamp, "base_link", child
        t.transform.translation.x, t.transform.translation.y, t.transform.translation.z = map(float, xyz)
        t.transform.rotation.x, t.transform.rotation.y, t.transform.rotation.z, t.transform.rotation.w = q
        return t

    def state(self):
        if not self.publishing:
            return
        s, now = self.sim.get_state(), self.node.get_clock().now().to_msg()
        m = JointState()
        m.header.stamp, m.name = now, list(s.joints)
        m.position, m.effort = [float(j.position) for j in s.joints.values()], [float(j.effort) for j in s.joints.values()]
        self.js.publish(m)
        self.es.publish(Bool(data=self.estop_ok))
        h = 0.5 ** 0.5                   # quaternion of the mock camera's rotation
        self.tf.sendTransform([self.transform("tweezer_tip", s.tcp, (0.0, 0.0, 0.0, 1.0), now),
                               self.transform("cam", self.camera.T[:3, 3], (h, -h, 0.0, 0.0), now)])

    def image(self):
        stamp = self.node.get_clock().now().to_msg()
        f = self.camera.capture()
        m, i = Image(), CameraInfo()
        m.header.stamp, m.header.frame_id, m.encoding = stamp, "cam", "bgr8"
        m.height, m.width, m.step = f.image.shape[0], f.image.shape[1], f.image.shape[1] * 3
        m.data = array.array("B", f.image.tobytes())   # assigning bytes checks every element
        i.header, i.k, i.d = m.header, f.K.flatten().tolist(), [0.0] * 5
        self.ci.publish(i)
        self.im.publish(m)

    def plan(self, request, response):
        goal, start = request.waypoints[0].position, self.sim.kinematic_tip
        response.solution.joint_trajectory.joint_names = list(self.sim.arm)
        for u in np.linspace(0, 1, 20):
            response.solution.joint_trajectory.points.append(JointTrajectoryPoint(
                positions=[float(s + (e - s) * u) for s, e in zip(start, (goal.x, goal.y, goal.z))]))
        response.fraction, response.error_code.val = 1.0, 1
        return response

    def run(self, handle, group):
        self.goals += 1
        from dexdemo.adapters.base import Trajectory
        t = handle.request.trajectory
        times = [p.time_from_start.sec + p.time_from_start.nanosec / 1e9 for p in t.points]

        class Cancelled(Exception):
            pass

        def check():
            if handle.is_cancel_requested:
                raise Cancelled
        self.sim.time_scale = 1.0
        try:
            self.sim.execute(group, Trajectory(tuple(t.joint_names), tuple(times), tuple(tuple(p.positions) for p in t.points)), check)
            handle.succeed()
        except Cancelled:
            self.cancelled += 1
            handle.canceled()
        return FollowJointTrajectory.Result()


@pytest.fixture
def rig(tmp_path, monkeypatch):
    cfg = tmp_path / "cfg"
    shutil.copytree("config/mock", cfg)
    robot, perception = yaml.safe_load((cfg / "robot.yaml").read_text()), yaml.safe_load((cfg / "perception.yaml").read_text())
    robot["mode"] = "real"               # exercises the real code path; the robot behind it is fake
    robot["safety"]["state_max_age_s"] = 0.5
    perception["camera"] = {"type": "ros2", "image_topic": "/cam/image", "info_topic": "/cam/info"}
    (cfg / "robot.yaml").write_text(yaml.safe_dump(robot))
    (cfg / "perception.yaml").write_text(yaml.safe_dump(perception))
    (cfg / "controllers.yaml").write_text(yaml.safe_dump({"controllers": {
        "hand_action": "/hand/follow", "arm_action": "/arm/follow", "joint_state_topics": ["/joint_states"],
        "estop_topic": "/estop_ok", "estop_ok_value": True, "cartesian_path_service": "/compute_cartesian_path",
        "moveit_group": "arm", "tf_max_age_s": 0.5}}))
    monkeypatch.setenv("DEXDEMO_ALLOW_REAL", "1")
    monkeypatch.setenv("DEXDEMO_AUTH_DIR", str(tmp_path / "auth"))
    rclpy.init()
    fake = FakeRobot(Config("config/mock"))
    ex = MultiThreadedExecutor(6)
    ex.add_node(fake.node)
    threading.Thread(target=ex.spin, daemon=True).start()
    config = Config(cfg)
    auth = Authorizer(config)
    for n in range(1, 10):
        auth.accept(n, "pytest", "fake robot")
    control = Control(config)
    control.start()
    end = time.time() + 15
    while time.time() < end and not (control.robot.get_state().connected and control.robot.get_state().tcp and control.robot.get_state().estop_ok):
        time.sleep(0.1)
    yield fake, control, auth
    control.gateway.close()
    ex.shutdown()
    fake.node.destroy_node()
    control.close()


def test_pick_and_place_over_dds(rig):
    fake, c, auth = rig
    with pytest.raises(Exception, match="unauthorized"):
        c.hand.hold_tool()
    assert fake.goals == 0
    auth.authorize(10, "pytest", 600)
    assert c.hand.hold_tool()
    for name, args in (("locate_target", {"label": "red"}), ("prepare_tweezer", {}), ("approach_target", {}), ("fine_align", {}),
                       ("grasp_target", {}), ("lift_target", {}), ("verify_grasp", {}), ("place_target", {"container": "container_right"}),
                       ("verify_placement", {"label": "red", "container": "container_right"})):
        r = c.call(name, args)
        assert r["ok"], r
    assert r["data"]["source"] == "ros2" and abs(fake.sim.objects["red"][1] + 0.15) < 0.03


@pytest.mark.parametrize("fault,reason", [("publishing", "state_stale"), ("estop_ok", "estop_active")])
def test_fault_cancels_the_goal(rig, fault, reason):
    fake, c, auth = rig
    auth.authorize(10, "pytest", 600)
    assert c.hand.hold_tool()
    assert c.call("locate_target", {"label": "red"})["ok"] and c.call("prepare_tweezer")["ok"]
    c.config.data["robot"]["motion"]["travel_speed"] = 0.02   # the goal must still be running when the fault trips
    threading.Timer(0.5, lambda: setattr(fake, fault, False)).start()
    r = c.call("approach_target")
    assert r["status"] == "aborted" and reason in r["reason"], r
    end = time.time() + 5              
    while time.time() < end and not fake.cancelled:
        time.sleep(0.02)
    assert fake.cancelled == 1           # stopped by the cancel request, not by finishing
    tip = fake.sim.kinematic_tip
    time.sleep(0.3)
    assert fake.sim.kinematic_tip == tip


def test_readonly_diagnostics(rig):
    import subprocess
    import sys
    import json
    fake, c, _ = rig
    out = subprocess.run([sys.executable, "-m", "dexdemo", "check-ros2", "--seconds", "3"], capture_output=True, text=True, timeout=60)
    report = json.loads(out.stdout)
    assert "/joint_states" in report["joint_states"] and "/cam/image" in report["cameras"]
    assert "/arm/follow" in report["actions"] and "base_link -> cam" in report["tf_edges"]
    assert fake.goals == 0


def test_level_8_allows_alignment_but_not_grasping(rig):
    fake, c, auth = rig
    auth.authorize(8, "pytest", 600)
    assert c.hand.hold_tool()
    for name, args in (("locate_target", {"label": "red"}), ("prepare_tweezer", {}), ("approach_target", {}), ("fine_align", {})):
        assert c.skills.run(name, args, source="operator")["ok"]
    goals = fake.goals
    assert "needs level 9" in c.skills.run("grasp_target", {}, source="operator")["reason"]
    assert "needs level 10" in c.call("prepare_tweezer")["reason"]
    assert fake.goals == goals


def test_v02_real_boundary_denies_motion_even_with_legacy_grant(rig):
    fake, c, auth = rig
    assert c.call("plan_tool_acquisition")["status"] == "rejected"
    auth.authorize(10, "pytest", 600)
    assert c.call("execute_tool_acquisition")["status"] == "rejected"
    assert c.call("locate_target", {"label":"battery"})["ok"]
    assert c.call("prepare_tweezer")["status"] == "rejected"
    assert fake.goals == 0
