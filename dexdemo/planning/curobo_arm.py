"""Offline cuRobo v0.7.8 transit proposals for the seven-axis simulation."""
from copy import deepcopy
from dataclasses import dataclass
from hashlib import sha256
from itertools import combinations
import json
from time import perf_counter
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from .arm_grasp import ArmIK, edge_free, find_path, pose_error


@dataclass(frozen=True)
class ExportedArm:
    config: dict
    names: tuple
    limits: np.ndarray
    base_m: np.ndarray
    mount: np.ndarray

    @classmethod
    def load(cls, directory):
        document = json.loads((directory/"arm.json").read_text())
        urdf = directory/"arm.urdf"
        if sha256(urdf.read_bytes()).hexdigest() != document["kinematic_urdf_sha256"]:
            raise ValueError("arm export hash mismatch")
        config = document["config"]
        config["kinematics"]["urdf_path"] = str(urdf.resolve())
        return cls(config, tuple(document["joint_names"]), np.asarray(document["joint_limits_rad"]),
                   np.asarray(document["base_m"]), np.asarray(document["flange_to_palm"]))


def export_arm(rig, source_urdf, directory, *, cover_poses=None):
    """Write private kinematics and approximate spheres derived from collision meshes."""
    from dexdemo.simulation.arm_grasp import ARM_LIMITS
    write_arm_proxy(rig, source_urdf, directory, ARM_LIMITS, cover_poses=cover_poses)


def write_arm_proxy(rig, source_urdf, directory, planning_limits, *, cover_poses=None):
    """Export an offline proposal model clipped to the given joint-space window."""
    planning_limits = np.asarray(planning_limits, dtype=float)
    if planning_limits.shape != (7, 2) or not np.isfinite(planning_limits).all():
        raise ValueError("expected finite bounds for seven arm joints")
    model = rig.model
    raw = source_urdf.read_bytes()
    robot = ET.fromstring(raw)
    joints = robot.findall("joint")
    names = [model.joint(int(model.actuator_trnid[i, 0])).name for i in range(7)]
    if [joint.get("name") for joint in joints] != names:
        raise ValueError("URDF and simulator joint order differ")
    limits = model.jnt_range[:7].copy()
    # The offline planner imposes an additional, possibly narrower interval.
    limits[:, 0] = np.maximum(limits[:, 0], planning_limits[:, 0])
    limits[:, 1] = np.minimum(limits[:, 1], planning_limits[:, 1])
    if np.any(limits[:, 0] >= limits[:, 1]):
        raise ValueError("empty planning joint interval")
    for i, joint in enumerate(joints):
        limit = joint.find("limit")
        limit.set("lower", str(limits[i, 0]))
        limit.set("upper", str(limits[i, 1]))
        limit.set("velocity", str(rig.velocity[i]))
    links = [link.get("name") for link in robot.findall("link")]
    for link in robot.findall("link"):
        for item in list(link):
            link.remove(item)
    spheres = {}
    for name in links:
        body = model.body(name).id
        geoms = sorted(g for g in rig.robot if model.geom_bodyid[g] == body)
        spheres[name] = [dict(center=model.geom_pos[g].tolist(), radius=float(model.geom_rbound[g]))
                         for g in geoms if model.geom_rbound[g] > 0.]
        if not spheres[name]:
            raise ValueError(f"no collision geometry for {name}")
    ignored = {name: [] for name in links}
    excludes = set(model.exclude_signature)
    explicit = {tuple(sorted((int(a), int(b)))) for a, b in zip(model.pair_geom1, model.pair_geom2)}
    geom_ids = {name: [g for g in rig.robot if model.geom_bodyid[g] == model.body(name).id] for name in links}
    filter_parent = not model.opt.disableflags & mj.mjtDisableBit.mjDSBL_FILTERPARENT
    for a, b in combinations(links, 2):
        body_a, body_b = sorted((model.body(a).id, model.body(b).id))
        parent = model.body_parentid[body_b] == body_a
        masked = not any((model.geom_contype[g] & model.geom_conaffinity[h])
                         or (model.geom_contype[h] & model.geom_conaffinity[g])
                         for g in geom_ids[a] for h in geom_ids[b])
        override = any(tuple(sorted((g, h))) in explicit for g in geom_ids[a] for h in geom_ids[b])
        if not override and (masked or (parent and filter_parent) or (body_a << 16 | body_b) in excludes):
            ignored[a].append(b)
    proxy = "MuJoCo geom bounding spheres, arm only"
    diagnostics = {}
    if cover_poses is not None:
        from .wa37_spheres import cover_at_configurations

        poses = np.asarray(cover_poses, dtype=float)
        if poses.shape not in ((1, 7), (2, 7)) or not np.isfinite(poses).all() or np.any(
                (poses < limits[:, 0]) | (poses > limits[:, 1])):
            raise ValueError("refinement requires one or two finite poses inside the export limits")
        spheres, gaps = cover_at_configurations(rig, links, ignored, poses, depth=20, margin=.0004,
                                               reposition_centers=True, max_spheres=900)
        proxy = "MuJoCo convex mesh cells, fully enclosing spheres, arm only"
        diagnostics = dict(depth_limit=20, sphere_limit=900, reference_poses=poses.tolist(),
                           sphere_count=sum(map(len, spheres.values())),
                           reference_min_gap_m=min(gaps.values()))
    directory.mkdir(parents=True, exist_ok=True)
    urdf = ET.tostring(robot, encoding="utf-8", xml_declaration=True)
    (directory/"arm.urdf").write_bytes(urdf)
    config = dict(kinematics=dict(
        urdf_path="arm.urdf", base_link="base_link", ee_link=model.body(rig.flange).name,
        link_names=links, collision_link_names=links, collision_spheres=spheres,
        collision_sphere_buffer=0., self_collision_ignore=ignored,
        self_collision_buffer=dict.fromkeys(links, 0.),
        cspace=dict(joint_names=names, retract_config=np.mean(limits, axis=1).tolist(),
                    null_space_weight=[1.]*7, cspace_distance_weight=[1.]*7,
                    max_acceleration=2., max_jerk=20.)))
    document = dict(config=config, joint_names=names, joint_limits_rad=limits.tolist(),
                    base_m=model.body("base_link").pos.tolist(), flange_to_palm=rig.mount.tolist(),
                    source_urdf_sha256=sha256(raw).hexdigest(), kinematic_urdf_sha256=sha256(urdf).hexdigest(),
                    proxy=proxy, cover_diagnostics=diagnostics,
                    derivative_limits="simulation assumptions")
    (directory/"arm.json").write_text(json.dumps(document, indent=2)+"\n")


def collision_check(rig, hand):
    scratch = mj.MjData(rig.model)
    scratch.qpos[rig.qadr] = rig.hand.expand(hand)

    def free(q):
        scratch.qpos[:7] = q
        mj.mj_forward(rig.model, scratch)
        return not rig.blocked(scratch, allow_grasp=False)

    return free


def checked_path(rig, path, hand, *, flange_target=None, start=None):
    """Require limits, start/goal agreement and the CPU sampled collision gate."""
    from dexdemo.simulation.arm_grasp import ARM_LIMITS
    path = np.asarray(path, dtype=float)
    if (path.ndim != 2 or path.shape[1] != 7 or len(path) < 2 or not np.isfinite(path).all()
            or np.any((path < ARM_LIMITS[:, 0]) | (path > ARM_LIMITS[:, 1]))):
        return False
    if start is not None and not np.allclose(path[0], start, atol=1e-4, rtol=0):
        return False
    if flange_target is not None:
        data = mj.MjData(rig.model)
        data.qpos[:7] = path[-1]
        mj.mj_kinematics(rig.model, data)
        error = pose_error(data, rig.flange, flange_target)
        if np.linalg.norm(error[:3]) > .005 or np.linalg.norm(error[3:]) > .05:
            return False
    free = collision_check(rig, hand)
    return all(edge_free(a, b, free) for a, b in zip(path, path[1:]))


def cpu_transit(rig, start, flange, hand, guesses, *, seed=0):
    """Use the existing CPU IK/RRT for a bounded list of seeds."""
    from dexdemo.simulation.arm_grasp import ARM_LIMITS
    solver = ArmIK(rig.model, ARM_LIMITS, rig.flange)
    free = collision_check(rig, hand)
    if not free(start):
        return None, 0
    calls = 0
    for guess in guesses:
        calls += 1
        try:
            goal = solver.solve(flange, guess)
            return find_path(start, goal, ARM_LIMITS, free, seed=seed), calls
        except ValueError:
            continue
    return None, calls


class CuRoboTransit:
    """Lazily load CUDA. Robot model and obstacle coordinates are in the base frame."""

    def __init__(self, arm, obstacles, *, ik_seeds=12):
        import torch
        from curobo.geom.sdf.world import CollisionCheckerType
        from curobo.types.base import TensorDeviceType
        from curobo.wrap.reacher.motion_gen import MotionGen, MotionGenConfig

        if not torch.cuda.is_available():
            raise RuntimeError("cuRobo transit requires a CUDA device")
        self.torch = torch
        self.arm = arm
        self.device = TensorDeviceType()
        self.ik_seeds = ik_seeds
        world = {"cuboid": {box.name: dict(dims=(2*np.asarray(box.half_size)).tolist(),
                                         pose=[*(np.asarray(box.center)-arm.base_m).tolist(), 1., 0., 0., 0.])
                            for box in obstacles}}
        self.planner = MotionGen(MotionGenConfig.load_from_robot_config(
            deepcopy(arm.config), world, self.device, use_cuda_graph=False, num_ik_seeds=ik_seeds,
            num_batch_ik_seeds=ik_seeds, num_graph_seeds=1, num_trajopt_seeds=1, num_batch_trajopt_seeds=1,
            ik_opt_iters=200, collision_checker_type=CollisionCheckerType.PRIMITIVE,
            collision_cache={"obb": max(1, len(obstacles))}, position_threshold=.005,
            rotation_threshold=.05, interpolation_dt=.01))
        torch.cuda.synchronize()
        if tuple(self.planner.kinematics.joint_names) != arm.names:
            raise ValueError("cuRobo changed the joint order")

    def fk(self, configurations):
        from curobo.types.robot import JointState

        state = JointState.from_position(self.device.to_device(configurations), joint_names=list(self.arm.names))
        result = self.planner.compute_kinematics(state)
        return (result.ee_pos_seq.detach().cpu().numpy()+self.arm.base_m,
                result.ee_quat_seq.detach().cpu().numpy())

    def plan(self, starts, flange_targets):
        from curobo.types.math import Pose
        from curobo.types.robot import JointState
        from curobo.wrap.reacher.motion_gen import MotionGenPlanConfig

        clock = perf_counter()
        targets = np.asarray(flange_targets)
        quats = np.empty((len(targets), 4))
        for i, goal in enumerate(targets):
            mj.mju_mat2Quat(quats[i], np.ascontiguousarray(goal[:3, :3]).ravel())
        state = JointState.from_position(self.device.to_device(starts), joint_names=list(self.arm.names))
        pose = Pose(self.device.to_device(targets[:, :3, 3]-self.arm.base_m), self.device.to_device(quats))
        self.torch.cuda.synchronize()
        copied_in = perf_counter()
        result = self.planner.plan_batch(state, pose, MotionGenPlanConfig(max_attempts=1, enable_graph=False))
        self.torch.cuda.synchronize()
        solved = perf_counter()
        success = result.success.detach().cpu().numpy().reshape(-1)
        paths = [None]*len(starts)
        if success.any():
            # v0.7.8 returns [horizon, joints] for a singleton batch.
            if len(success) == 1 and result.interpolated_plan.position.ndim == 2:
                all_paths = [result.get_interpolated_plan()]
            else:
                all_paths = result.get_paths()
            paths = [path.position.detach().cpu().numpy() if ok else None for ok, path in zip(success, all_paths, strict=True)]
        return paths, dict(status=str(result.status), successes=success.tolist(),
                           input_seconds=copied_in-clock, solve_seconds=solved-copied_in,
                           output_seconds=perf_counter()-solved,
                           peak_allocated_bytes=self.torch.cuda.max_memory_allocated())


def transit_with_fallback(rig, start, flange_target, hand, guesses, *, gpu=None, seed=0):
    """A single bounded query. Reserve one IK seed for CPU when using CUDA."""
    guesses = list(guesses)
    status = "cpu"
    if gpu is not None:
        if gpu.ik_seeds + 1 > len(guesses):
            raise ValueError("GPU and CPU fallback exceed the joint IK seed budget")
        paths, _ = gpu.plan([start], [flange_target])
        path = paths[0]
        if path is not None and checked_path(rig, path, hand, start=start, flange_target=flange_target):
            return path, dict(backend="gpu", gpu_seeds=gpu.ik_seeds, cpu_seeds=0)
        status = "cpu_fallback"
        guesses = guesses[gpu.ik_seeds:]
    path, calls = cpu_transit(rig, start, flange_target, hand, guesses, seed=seed)
    return path, dict(backend=status, gpu_seeds=0 if gpu is None else gpu.ik_seeds, cpu_seeds=calls)
