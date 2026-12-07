"""ROS 2 adapter. Every name comes from controllers.yaml / robot.yaml. Never tested on real hardware yet;
tests/ros2 runs it against a fake robot node over real DDS."""
from __future__ import annotations

import math
import threading
import time

import numpy as np

from dexdemo.adapters.base import AdapterError, BaseRobotAdapter, Joint, RobotState, Trajectory
from dexdemo.config import Config
from dexdemo.perception.camera import CameraError, Frame


def to_matrix(t) -> np.ndarray:
    q, p = t.rotation, t.translation
    x, y, z, w = q.x, q.y, q.z, q.w
    m = np.eye(4)
    m[:3, :3] = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                 [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                 [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
    m[:3, 3] = p.x, p.y, p.z
    return m


class ROS2RobotAdapter(BaseRobotAdapter):
    mode = "real"

    def __init__(self, config: Config):
        self.config, self.node = config, None
        self._joints: dict[str, tuple[Joint, float]] = {}
        self._seen: dict[str, tuple] = {}
        self._estop: tuple[bool, float] | None = None
        self._goal = None
        self._halt = threading.Event()

    def connect(self) -> None:
        """Subscribes only. Commands nothing."""
        import rclpy
        import tf2_ros
        from rclpy.action import ActionClient
        from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor
        from rclpy.qos import qos_profile_sensor_data
        from control_msgs.action import FollowJointTrajectory
        from sensor_msgs.msg import JointState
        from std_msgs.msg import Bool
        from std_srvs.srv import Trigger
        c = self.config
        topics = c.require("controllers.controllers.joint_state_topics")
        if not rclpy.ok():
            rclpy.init()
        self.node = rclpy.create_node("dexdemo_control")
        for topic in topics:
            self.node.create_subscription(JointState, topic, lambda m, t=topic: self._on_joints(t, m), qos_profile_sensor_data)
        if c.get("controllers.controllers.estop_topic"):
            self.node.create_subscription(Bool, c.get("controllers.controllers.estop_topic"), self._on_estop, 1)
        self.tf = tf2_ros.Buffer()
        self._listener = tf2_ros.TransformListener(self.tf, self.node)
        self._actions = {g: ActionClient(self.node, FollowJointTrajectory, name) for g in ("hand", "arm")
                         if (name := c.get(f"controllers.controllers.{g}_action"))}
        stop = c.get("controllers.controllers.stop_service")
        self._stop_client = self.node.create_client(Trigger, stop) if stop else None
        self._cartesian = None
        if c.get("controllers.controllers.cartesian_path_service"):
            from moveit_msgs.srv import GetCartesianPath
            self._cartesian = self.node.create_client(GetCartesianPath, c.get("controllers.controllers.cartesian_path_service"))
        # Measured on Jazzy: MultiThreadedExecutor starved these callbacks (0.85 s gaps against 0.025 s).
        # All callbacks are short and nothing waits inside one, so one thread is enough.
        self._executor = SingleThreadedExecutor()
        self._executor.add_node(self.node)

        def spin():
            try:
                self._executor.spin()
            except ExternalShutdownException:
                pass
        self._spinner = threading.Thread(target=spin, daemon=True)
        self._spinner.start()

    def close(self) -> None:
        if self.node:
            import rclpy
            self._executor.shutdown()
            self._spinner.join(2.0)
            self.node.destroy_node()
            self.node = None
            rclpy.try_shutdown()

    # -- feedback ---------------------------------------------------------
    def _on_joints(self, topic, m) -> None:
        stamp = (m.header.stamp.sec, m.header.stamp.nanosec)
        if stamp == self._seen.get(topic) and stamp != (0, 0):
            return                       # a frozen driver repeating old data is not fresh state
        self._seen[topic] = stamp
        now = time.monotonic()
        for i, name in enumerate(m.name):
            if i < len(m.position):
                effort = m.effort[i] if i < len(m.effort) and math.isfinite(m.effort[i]) else None
                self._joints[name] = (Joint(m.position[i], m.velocity[i] if i < len(m.velocity) else 0.0, effort), now)

    def _on_estop(self, m) -> None:
        ok = self.config.get("controllers.controllers.estop_ok_value")
        if ok is not None:
            self._estop = (m.data == ok, time.monotonic())

    def _transform(self, frame: str):
        """base <- frame, or None when missing or older than tf_max_age_s."""
        from rclpy.time import Time
        base = self.config.get("robot.frames.base")
        if not base or not frame:
            return None
        try:
            t = self.tf.lookup_transform(base, frame, Time())
        except Exception:
            return None
        stamp = Time.from_msg(t.header.stamp).nanoseconds
        age = (self.node.get_clock().now().nanoseconds - stamp) / 1e9
        if stamp and age > self.config.get("controllers.controllers.tf_max_age_s", 0.2):
            return None
        return t.transform

    def get_state(self) -> RobotState:
        if not self.node:
            return RobotState(0.0, False, detail="not connected")
        need = [*(self.config.get("robot.hand.joints") or []), *(self.config.get("robot.arm.joints") or [])]
        joints = dict(self._joints)
        missing = [n for n in need if n not in joints]
        if missing or not need:
            return RobotState(0.0, False, {n: j for n, (j, _) in joints.items()}, detail=f"no joint state for {missing or 'any configured joint'}")
        estop = None
        if self._estop and time.monotonic() - self._estop[1] <= 1.0:
            estop = self._estop[0]
        tip = self._transform(self.config.get("robot.frames.tool_tip"))
        tcp = (tip.translation.x, tip.translation.y, tip.translation.z) if tip else None
        return RobotState(min(joints[n][1] for n in need), True, {n: j for n, (j, _) in joints.items()}, tcp, estop)

    # -- motion -----------------------------------------------------------
    @staticmethod
    def _wait(future, timeout: float, tick=None):
        end = time.monotonic() + timeout
        while not future.done():
            if tick:
                tick()
            if time.monotonic() > end:
                raise AdapterError("ROS 2 call timed out")
            time.sleep(0.01)
        return future.result()

    def plan_tcp_move(self, xyz, speed: float) -> Trajectory:
        from geometry_msgs.msg import Pose
        from moveit_msgs.srv import GetCartesianPath
        if self._cartesian is None or not self._cartesian.wait_for_service(2.0):
            raise AdapterError("cartesian path service is not available")
        tip = self._transform(self.config.require("robot.frames.tool_tip"))
        if tip is None:
            raise AdapterError("no fresh tool tip transform")
        r, goal = GetCartesianPath.Request(), Pose()
        r.header.frame_id = self.config.require("robot.frames.base")
        r.start_state.is_diff = True
        r.group_name = self.config.require("controllers.controllers.moveit_group")
        r.link_name = self.config.require("robot.frames.tool_tip")
        goal.position.x, goal.position.y, goal.position.z = map(float, xyz)
        goal.orientation = tip.rotation
        r.waypoints, r.max_step, r.avoid_collisions = [goal], 0.002, True
        r.jump_threshold = 0.0           # the gateway's joint velocity check rejects jumps
        a = self._wait(self._cartesian.call_async(r), 5.0)
        if a.error_code.val != 1 or a.fraction != 1.0:
            raise AdapterError(f"no straight path: code {a.error_code.val}, fraction {a.fraction:.2f}")
        jt = a.solution.joint_trajectory
        points = [tuple(p.positions) for p in jt.points]
        if not points:
            raise AdapterError("empty Cartesian trajectory")
        if len(points) > 1:
            points = points[1:]          # the first point is the current state
        # Retime ourselves: constant tip speed, slowed until every joint respects its velocity limit.
        p = tip.translation
        duration = max(0.2, math.dist((p.x, p.y, p.z), xyz) / speed)
        limits = self.config.get("robot.limits.joints") or {}
        dt, joints = duration / len(points), self.get_state().joints
        previous = tuple(joints[n].position for n in jt.joint_names)
        for q in points:
            for n, a0, b0 in zip(jt.joint_names, previous, q):
                v = (limits.get(n) or {}).get("velocity")
                if v:
                    dt = max(dt, abs(b0 - a0) / (0.8 * v))
            previous = q
        if dt * len(points) > 10 * duration + 5:
            raise AdapterError("path contains a joint jump")
        return Trajectory(tuple(jt.joint_names), tuple(dt * (i + 1) for i in range(len(points))), tuple(points))

    def execute(self, group: str, trajectory: Trajectory, monitor) -> None:
        from builtin_interfaces.msg import Duration
        from control_msgs.action import FollowJointTrajectory
        from trajectory_msgs.msg import JointTrajectoryPoint
        client = self._actions.get(group)
        if client is None or not client.wait_for_server(2.0):
            raise AdapterError(f"{group} trajectory action is not available")
        goal = FollowJointTrajectory.Goal()
        goal.trajectory.joint_names = list(trajectory.joints)
        for t, q in zip(trajectory.times, trajectory.points):
            goal.trajectory.points.append(JointTrajectoryPoint(
                positions=[float(v) for v in q], time_from_start=Duration(sec=int(t), nanosec=int((t % 1) * 1e9))))
        self._halt.clear()
        monitor()
        sending = client.send_goal_async(goal)
        try:
            handle = self._wait(sending, 3.0, monitor)
            if not handle.accepted:
                raise AdapterError("controller refused the trajectory")
            self._goal = handle

            def tick():
                monitor()
                if self._halt.is_set():
                    raise AdapterError("halted")
            # A controller that aborts because fingers stalled on an object is judged by feedback upstream.
            self._wait(handle.get_result_async(), trajectory.times[-1] + 5.0, tick)
            self._settle(trajectory.joints, tick)
        except BaseException:
            # Also covers a goal accepted after we gave up on it.
            sending.add_done_callback(lambda f: f.result().accepted and f.result().cancel_goal_async())
            self.stop()
            raise
        finally:
            self._goal = None

    def _settle(self, names, tick, timeout: float = 1.5) -> None:
        """Wait until feedback newer than the result stops changing: samples in flight are still old,
        and the mechanism needs a moment. Callers then judge the reached position themselves."""
        read = lambda s: [*(s.joints[n].position for n in names), *(s.tcp or ())]
        begin, last = time.monotonic(), None
        while time.monotonic() - begin < timeout:
            time.sleep(0.1)
            tick()
            s = self.get_state()
            if not s.connected or s.stamp < begin:
                continue
            now = read(s)
            if last and len(last) == len(now) and max(abs(a - b) for a, b in zip(last, now)) < 2e-4:
                return
            last = now

    def stop(self) -> None:
        self._halt.set()
        goal = self._goal
        if goal is not None:
            goal.cancel_goal_async()
        if self.node and self._stop_client is not None and self._stop_client.service_is_ready():
            from std_srvs.srv import Trigger
            self._stop_client.call_async(Trigger.Request())


class ROS2Camera:
    """Shares the adapter's node. Decodes without cv_bridge to stay independent of its NumPy build."""

    def __init__(self, robot: ROS2RobotAdapter, config: Config):
        self.robot, self.config = robot, config
        self._image = self._info = None
        self._subscribed = False

    def _subscribe(self) -> None:
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import CameraInfo, Image
        if self.robot.node is None:
            raise CameraError("ROS 2 node is not connected")
        topic, info = self.config.get("perception.camera.image_topic"), self.config.get("perception.camera.info_topic")
        if not topic:
            raise CameraError("image_topic is not configured")
        self.robot.node.create_subscription(Image, topic, lambda m: setattr(self, "_image", (m, time.monotonic())), qos_profile_sensor_data)
        if info:
            self.robot.node.create_subscription(CameraInfo, info, lambda m: setattr(self, "_info", m), qos_profile_sensor_data)
        self._subscribed = True

    def capture(self) -> Frame:
        if not self._subscribed:
            self._subscribe()
        asked, clock = time.monotonic(), self.robot.node.get_clock().now().nanoseconds
        wait = self.config.get("perception.camera.max_wait_s", 2.0)
        while True:                      # only an image exposed after the request counts
            got = self._image
            if got and got[1] > asked:
                s = got[0].header.stamp
                if s.sec * 10**9 + s.nanosec >= clock:
                    break
            if time.monotonic() - asked > wait:
                raise CameraError("no new camera image (check the topic, and clock sync with the camera host)")
            time.sleep(0.005)
        m = got[0]
        channels = {"bgr8": 3, "rgb8": 3, "bgra8": 4, "rgba8": 4}.get(m.encoding)
        if channels is None:
            raise CameraError(f"unsupported encoding {m.encoding}")
        img = np.frombuffer(bytes(m.data), np.uint8).reshape(m.height, m.step)[:, :m.width * channels].reshape(m.height, m.width, channels)
        img = img[:, :, 2::-1] if m.encoding.startswith("rgb") else img[:, :, :3]
        K = dist = None
        if self._info and self._info.k[0] > 0:
            K, dist = np.array(self._info.k).reshape(3, 3), np.array(self._info.d) if len(self._info.d) else None
        t = self.robot._transform(m.header.frame_id)
        return Frame(np.ascontiguousarray(img), m.header.stamp.sec + m.header.stamp.nanosec / 1e9, m.header.frame_id,
                     "ros2", K, dist, to_matrix(t) if t else None)
