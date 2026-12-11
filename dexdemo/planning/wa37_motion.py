"""Offline seven-axis/O6 proposals. All references are resolved JSON records.

The CPU profile supports the nominal box and versioned Worker C dishes,
optional world obstacles and the selected passive object as a payload. Rigid payload
transforms are used only for planning. No step or motion command is issued.
"""
from copy import deepcopy
from functools import lru_cache
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .wa37_geometry import (Rejected, integer, plan_articulation, plan_coverage,
                            quaternion, tool, vector)


TRANSIT_PHASES = {"transit", "pregrasp", "approach", "lift", "transport", "place", "retreat"}


def digest(record):
    return sha256(json.dumps(record, sort_keys=True, separators=(",", ":"),
                             allow_nan=False).encode()).hexdigest()


@lru_cache(maxsize=4)
def _rig(boxes):
    from dexdemo.simulation.scene import Box
    from scripts.v04_arm_gpu_benchmark import model
    return model([Box(name, center, size) for name, center, size in boxes])


@lru_cache(maxsize=4)
def _dish_rig(fixture, instance, version):
    from dexdemo.simulation.arm_grasp import ArmGraspScene
    from dexdemo.simulation.o6_grasp import O6Grasp
    rig = ArmGraspScene(fixture, O6Grasp())
    rig.payload_identity = (instance, version)
    return rig


def rig_for(scene):
    if type(scene["scene_revision"]) is not int:
        raise ValueError("expected versioned collision scene")
    boxes = []
    for item in scene["obstacles"]:
        size = vector(item["half_size"], 3)
        if not np.all(size > 0) or not isinstance(item["name"], str) or not item["name"]:
            raise ValueError("invalid obstacle")
        boxes.append((item["name"], tuple(vector(item["center"], 3)), tuple(size)))
    if len(boxes) > 32 or len(set(b[0] for b in boxes)) != len(boxes):
        raise ValueError("invalid obstacle set")
    if scene["fixture"] == "nominal_box":
        return _rig(tuple(boxes))
    if scene["fixture"] != "worker_c_dish":
        raise ValueError("unregistered collision fixture")
    from .wa37_assets import dish_fixture
    from dexdemo.simulation.scene import Box
    ref = scene["asset_ref"]
    fixture = dish_fixture(ref, scene["object_pose"], tuple(Box(*box) for box in boxes))
    return _dish_rig(fixture, ref["instance"], ref["version"])


def names(rig):
    return [rig.model.joint(i).name for i in range(7)]


def joints(state, order, limits):
    if state["joint_names"] != list(order):
        raise Rejected("trajectory_mismatch", detail="joint order")
    q = vector(state["positions"], len(order))
    if np.any((q < limits[:, 0]) | (q > limits[:, 1])):
        raise Rejected("joint_limit")
    return q


def pose(record, frame):
    import mujoco as mj
    if record["frame"] != frame:
        raise ValueError("unexpected pose frame")
    transform = np.eye(4)
    rotation = np.empty(9)
    mj.mju_quat2Mat(rotation, np.roll(quaternion(record["xyzw"]), 1))
    transform[:3, :3] = rotation.reshape(3, 3)
    transform[:3, 3] = vector(record["position"], 3)
    return transform


def ik(rig, start, target):
    from .arm_grasp import ArmIK, pose_error
    from dexdemo.simulation.arm_grasp import ARM_LIMITS
    solver = ArmIK(rig.model, ARM_LIMITS, rig.flange)
    flange = pose(target, "world") @ np.linalg.inv(rig.mount)
    try:
        q = solver.solve(flange, start)
    except ValueError as exc:
        raise Rejected("ik_unreachable") from exc
    err = pose_error(solver.data, rig.flange, flange)
    return q, err


@tool
def solve_ik(*, palm_pose_ref, start_state, hand_shape_ref, collision_scene_ref=None):
    from dexdemo.simulation.arm_grasp import ARM_LIMITS
    rig = _rig(()) if collision_scene_ref is None else rig_for(collision_scene_ref)
    start = joints(start_state, names(rig), ARM_LIMITS)
    joints(hand_shape_ref, rig.hand.names, rig.hand.bounds)
    q, err = ik(rig, start, palm_pose_ref)
    return dict(joint_names=names(rig), positions=q.tolist(), hand_shape_ref=hand_shape_ref,
                position_error_m=float(np.linalg.norm(err[:3])),
                rotation_error_rad=float(np.linalg.norm(err[3:])), evidence_level="simulation_ik")


def model_version(rig):
    m = rig.model
    h = sha256()
    for value in (m.names, m.mesh_vert, m.mesh_face, m.geom_size, m.geom_pos, m.geom_quat,
                  m.body_pos, m.body_quat, m.jnt_axis, m.jnt_range, m.eq_data, m.geom_contype,
                  m.geom_conaffinity, m.exclude_signature, rig.velocity):
        h.update(value if isinstance(value, bytes) else value.tobytes())
    return h.hexdigest()


class CollisionScan:
    """Independent sampled MuJoCo distances for robot and carried geometry."""
    def __init__(self, rig, payload, allowed, phase):
        import mujoco as mj
        self.rig = rig
        self.data = mj.MjData(rig.model)
        self.mount = None
        if payload is not None:
            identity = (payload["fixture_object"], payload["version"])
            if not identity[1] or identity != getattr(rig, "payload_identity", ("nominal_box", identity[1])):
                raise Rejected("asset_version_mismatch")
            self.mount = pose(payload["pose_in_palm"], "palm")
        m = rig.model
        permitted = set()
        if allowed and phase not in {"closure", "lift", "transport", "place"}:
            raise Rejected("unauthorized", detail="contact exemption outside grasp phase")
        # O6 collision meshes are unnamed. Stable distal body names identify
        # contacts across scenes even when obstacle geoms change MuJoCo IDs.
        tips = {m.body(m.geom_bodyid[g]).name: g for g in rig.hand_geoms
                if m.body(m.geom_bodyid[g]).name.endswith("_distal")}
        surfaces = {m.geom(g).name: g for g in rig.allowed}
        for pair in allowed:
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                raise ValueError("invalid allowed contact")
            tip, surface = pair
            if tip in surfaces:
                tip, surface = surface, tip
            if tip not in tips or surface not in surfaces:
                raise Rejected("unauthorized", detail="only named distal/target-surface contact is permitted")
            permitted.add(tuple(sorted((tips[tip], surfaces[surface]))))
        self.pairs = []
        exclusions = set(m.exclude_signature)
        explicit = {tuple(sorted((a,b))) for a,b in zip(m.pair_geom1, m.pair_geom2)}
        plane = mj.mjtGeom.mjGEOM_PLANE
        self.plane = m.geom_type == plane
        active = rig.robot | (rig.object_geoms if payload else set())
        for a in range(m.ngeom):
            for b in range(a+1, m.ngeom):
                if (a not in active and b not in active) or (a, b) in permitted:
                    continue
                ba, bb = sorted(map(int, m.geom_bodyid[[a, b]]))
                wa, wb = map(int, m.body_weldid[[ba, bb]])
                if {ba, bb} == {0, m.body("base_link").id} and (self.plane[a] or self.plane[b]):
                    continue
                if (a, b) not in explicit:
                    parent = wa and wb and (m.body_weldid[m.body_parentid[wb]] == wa
                                            or m.body_weldid[m.body_parentid[wa]] == wb)
                    if (wa == wb or (ba << 16 | bb) in exclusions or
                        (parent and not m.opt.disableflags & mj.mjtDisableBit.mjDSBL_FILTERPARENT) or
                        not ((m.geom_contype[a] & m.geom_conaffinity[b]) or
                             (m.geom_contype[b] & m.geom_conaffinity[a]))):
                        continue
                self.pairs.append((a,b))
        self.relevant = set(self.pairs)
        self.a, self.b = np.array(self.pairs).T
        self.min_distance = .05  # capped exact-distance queries
        self.nearest = None

    def at(self, arm, hand):
        import mujoco as mj
        rig, d = self.rig, self.data
        m = rig.model
        d.qpos[:7] = arm
        d.qpos[rig.qadr] = rig.hand.expand(hand)
        if self.mount is not None:
            mj.mj_kinematics(m, d)
            palm = np.eye(4)
            palm[:3,:3] = d.xmat[rig.palm].reshape(3, 3)
            palm[:3,3] = d.xpos[rig.palm]
            world = palm @ self.mount
            adr = rig.object_start
            d.qpos[adr:adr+3] = world[:3,3]
            mj.mju_mat2Quat(d.qpos[adr+3:adr+7], np.ascontiguousarray(world[:3,:3]).ravel())
        mj.mj_forward(m, d)
        a, b = self.a, self.b
        # Contact manifolds are authoritative for penetration. Exact distance
        # queries supplement them with clearance out to the reported cap.
        for contact in d.contact:
            pair = tuple(sorted(map(int, contact.geom)))
            if pair in self.relevant and contact.dist < -1e-5:
                self.record(*pair, float(contact.dist))
                return self.failure(pair)
        lower = np.linalg.norm(d.geom_xpos[a]-d.geom_xpos[b], axis=1)-m.geom_rbound[a]-m.geom_rbound[b]
        for index in np.flatnonzero((lower < self.min_distance) | self.plane[a] | self.plane[b]):
            ga, gb = self.pairs[index]
            dist = mj.mj_geomDistance(m, d, ga, gb, .05, None)
            if dist < self.min_distance:
                self.record(ga, gb, dist)
            if dist < -1e-5:
                return self.failure((ga, gb))
        return None

    def record(self, a, b, dist):
        self.min_distance = float(dist)
        self.nearest = [self.rig.model.geom(i).name or self.rig.model.body(self.rig.model.geom_bodyid[i]).name
                        for i in (a, b)]

    def failure(self, pair):
        return "payload_collision" if self.mount is not None and any(
            g in self.rig.object_geoms for g in pair) else "support_collision"


def gpu_budget():
    device = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    memory = os.environ.get("DEXDEMO_CUROBO_MEMORY_MIB", "")
    if not device or "," in device or not memory.isdigit() or int(memory) <= 0:
        raise Rejected("gpu_budget_unavailable")
    try:
        import torch
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise Rejected("gpu_unavailable")
        fraction = int(memory) * (1 << 20) / torch.cuda.get_device_properties(0).total_memory
        if fraction > 1:
            raise Rejected("gpu_budget_unavailable")
        torch.cuda.set_per_process_memory_fraction(fraction, 0)
    except (ImportError, RuntimeError) as exc:
        raise Rejected("gpu_unavailable", detail=type(exc).__name__) from exc


def gpu_proposal(rig, start, palm_target):
    """The GPU sees arm spheres; the CPU sees the full O6/scene geometry."""
    from .curobo_arm import CuRoboTransit, ExportedArm, export_arm
    from dexdemo.simulation.arm_o6 import URDF
    flange = pose(palm_target, "world") @ np.linalg.inv(rig.mount)
    try:
        with TemporaryDirectory(prefix="wa37-arm-") as directory:
            folder = Path(directory)
            export_arm(rig, URDF, folder, cover_poses=[start])
            planner = CuRoboTransit(ExportedArm.load(folder), rig.fixture.obstacles, ik_seeds=12)
            paths, stats = planner.plan([start], [flange])
    except (ImportError, RuntimeError, OSError) as exc:
        raise Rejected("gpu_unavailable", detail=str(exc)) from exc
    if paths[0] is None:
        raise Rejected("path_unavailable", backend_stats=stats)
    return paths[0], stats


def sample(rig, traj, hands, allowed, payload):
    from dexdemo.simulation.arm_grasp import ARM_LIMITS
    if traj["phase"] not in TRANSIT_PHASES | {"closure"}:
        raise ValueError("unknown phase")
    arm = np.asarray(traj["positions"], dtype=float)
    if (arm.ndim != 2 or arm.shape[1] != 7 or not 2 <= len(arm) <= 1024 or
            not np.isfinite(arm).all() or traj["joint_names"] != names(rig)):
        raise Rejected("trajectory_mismatch")
    if np.any((arm < ARM_LIMITS[:,0]) | (arm > ARM_LIMITS[:,1])):
        raise Rejected("joint_limit")
    t = vector(traj["times_s"], len(arm))
    if t[0] != 0 or np.any(np.diff(t) <= 0):
        raise Rejected("trajectory_mismatch")
    if np.any(1.5*abs(np.diff(arm, axis=0))/np.diff(t)[:,None] > rig.velocity + 1e-8):
        raise Rejected("trajectory_mismatch", detail="velocity")
    if len(hands) != len(arm):
        raise Rejected("trajectory_mismatch", detail="hand keyframes")
    hand = np.array([joints(s, rig.hand.names, rig.hand.bounds) for s in hands])
    if traj["phase"] == "closure" and np.any(arm != arm[0]):
        raise Rejected("trajectory_mismatch", detail="closure requires a fixed arm")
    scan = CollisionScan(rig, payload, allowed, traj["phase"])
    count = 0
    for i in range(len(arm)-1):
        movement = max(np.max(abs(arm[i+1]-arm[i])), np.max(abs(hand[i+1]-hand[i])))
        n = max(1, int(np.ceil(movement/.016)))
        for j in range(0 if i == 0 else 1, n+1):
            u = j/n
            reason = scan.at((1-u)*arm[i]+u*arm[i+1], (1-u)*hand[i]+u*hand[i+1])
            count += 1
            if count > 8192:
                raise Rejected("timeout", detail="sample budget exhausted")
            if reason:
                raise Rejected(reason, phase=traj["phase"], edge_index=i, edge_fraction=u,
                               collision_pair=scan.nearest, minimum_clearance_m=scan.min_distance)
    return dict(samples=count, minimum_clearance_m=scan.min_distance, clearance_cap_m=.05,
                nearest_pair=scan.nearest, max_joint_step_rad=.016, evidence_level="sampled_kinematics")


@tool
def check_collision(*, trajectory_ref, scene_revision, hand_sequence_ref=None,
                    allowed_contact_pairs=None, payload_ref=None):
    scene = trajectory_ref["collision_scene_ref"]
    if scene_revision != scene["scene_revision"]:
        raise Rejected("stale_snapshot")
    return sample(rig_for(scene), trajectory_ref,
                  trajectory_ref["hand_sequence_ref"] if hand_sequence_ref is None else hand_sequence_ref,
                  trajectory_ref["allowed_contact_pairs"] if allowed_contact_pairs is None else allowed_contact_pairs,
                  trajectory_ref["payload_ref"] if payload_ref is None else payload_ref)


def check_region_binding(goal, scene, allowed):
    ref = goal.get("task_pose_ref")
    if ref is None:
        return
    if ref["scene_version"] != scene.get("observed_scene_version"):
        raise Rejected("stale_snapshot")
    # C1's numbered dish IDs map to B's class:instance IDs. An allowed
    # affordance alone does not register a distal contact exemption on a geom.
    if (scene["fixture"] != "worker_c_dish" or allowed or
            scene["asset_ref"]["instance"].replace("_", ":") != ref["instance"] or
            ref.get("object_pose") != scene["object_pose"]):
        raise Rejected("task_region_binding_mismatch")


@tool
def plan_motion(*, start_state, goalset_ref, collision_scene_ref, phase, budget,
                payload_ref=None, allowed_contact_pairs=(), backend="cpu"):
    if backend not in ("cpu", "curobo"):
        raise ValueError("unknown planning backend")
    if backend == "curobo":
        gpu_budget()
        if payload_ref is not None or allowed_contact_pairs:
            raise Rejected("unsupported_profile", detail="GPU supports empty fixed-hand transit")
    from dexdemo.simulation.arm_grasp import ARM_LIMITS
    from .arm_grasp import find_path, time_path
    rig = rig_for(collision_scene_ref)
    if phase not in TRANSIT_PHASES:
        raise ValueError("unsupported fixed-hand phase")
    count = integer(budget, 32)
    start = joints(start_state, names(rig), ARM_LIMITS)
    last = Rejected("ik_unreachable")
    for goal in goalset_ref[:count]:
        if not goal["candidate_id"]:
            raise ValueError("missing candidate identity")
        check_region_binding(goal, collision_scene_ref, allowed_contact_pairs)
        hand = joints(goal["hand_shape_ref"], rig.hand.names, rig.hand.bounds)
        scan = CollisionScan(rig, payload_ref, allowed_contact_pairs, phase)
        try:
            reason = scan.at(start, hand)
            if reason:
                raise Rejected(reason, collision_pair=scan.nearest)
            stats = {}
            if backend == "curobo":
                path, stats = gpu_proposal(rig, start, goal["palm_pose_ref"])
            else:
                q, _ = ik(rig, start, goal["palm_pose_ref"])
                reason = scan.at(q, hand)
                if reason:
                    raise Rejected(reason, collision_pair=scan.nearest)
                try:
                    path = find_path(start, q, ARM_LIMITS, lambda x: scan.at(x, hand) is None, budget=64)
                except ValueError as exc:
                    raise Rejected("path_unavailable") from exc
            timed = time_path(path, rig.velocity)
            trajectory = dict(positions=path.tolist(), times_s=timed.times.tolist(),
                              joint_names=names(rig), phase=phase, start_state=start_state,
                              candidate_id=goal["candidate_id"], palm_pose_ref=goal["palm_pose_ref"],
                              collision_scene_ref=collision_scene_ref, allowed_contact_pairs=list(allowed_contact_pairs),
                              hand_sequence_ref=[goal["hand_shape_ref"] for _ in path], payload_ref=payload_ref,
                              robot_version=model_version(rig), payload_version=payload_ref["version"] if payload_ref else None)
            if "task_pose_ref" in goal:
                trajectory["task_pose_ref"] = goal["task_pose_ref"]
            expected = dict(start_state=start_state, goalset_ref=goalset_ref, phase=phase,
                            payload_ref=payload_ref, allowed_contact_pairs=list(allowed_contact_pairs))
            report = validate_motion(trajectory_ref=trajectory, trajectory_id=digest(trajectory),
                                     current_scene_ref=collision_scene_ref, expected_request=expected,
                                     scene_revision=collision_scene_ref["scene_revision"],
                                     robot_version=trajectory["robot_version"],
                                     payload_version=trajectory["payload_version"])
            if not report["ok"]:
                raise Rejected(report["reason_code"], detail=report)
            return dict(trajectory_ref=deepcopy(trajectory), backend_stats=stats,
                        backend="curobo" if backend == "curobo" else "cpu_mujoco_rrt", **report)
        except Rejected as exc:
            last = exc
    raise last


@tool
def validate_motion(*, trajectory_ref, trajectory_id, scene_revision, robot_version, payload_version,
                    current_scene_ref, expected_request):
    """Offline replay against the host's current scene and original plan request.

    The caller supplies both independently from the returned trajectory. This
    validates a candidate for the fixed-hand transit profile; Control owns
    authorization and the decision to execute.
    """
    import mujoco as mj
    from .arm_grasp import pose_error
    from dexdemo.simulation.arm_grasp import ARM_LIMITS
    tr = trajectory_ref
    if digest(tr) != trajectory_id:
        raise Rejected("trajectory_mismatch")
    scene = tr["collision_scene_ref"]
    if scene_revision != current_scene_ref["scene_revision"] or digest(scene) != digest(current_scene_ref):
        raise Rejected("stale_snapshot")
    expected = expected_request
    if (tr["phase"] != expected["phase"] or digest(tr["start_state"]) != digest(expected["start_state"])
            or digest(tr["payload_ref"]) != digest(expected.get("payload_ref"))
            or digest(tr["allowed_contact_pairs"]) != digest(expected.get("allowed_contact_pairs", []))):
        raise Rejected("trajectory_mismatch", detail="bound phase/start/payload/contact policy")
    matching = [g for g in expected["goalset_ref"] if g["candidate_id"] == tr["candidate_id"]]
    if (len(matching) != 1 or digest(tr["palm_pose_ref"]) != digest(matching[0]["palm_pose_ref"])
            or digest(tr.get("task_pose_ref")) != digest(matching[0].get("task_pose_ref"))
            or any(digest(hand) != digest(matching[0]["hand_shape_ref"]) for hand in tr["hand_sequence_ref"])):
        raise Rejected("trajectory_mismatch", detail="bound candidate, goal pose or hand shape")
    check_region_binding(matching[0], current_scene_ref, tr["allowed_contact_pairs"])
    rig = rig_for(current_scene_ref)
    if tr["robot_version"] != robot_version or model_version(rig) != robot_version or (
            tr["payload_version"] != payload_version or
            (tr["payload_ref"]["version"] if tr["payload_ref"] else None) != payload_version):
        raise Rejected("asset_version_mismatch")
    report = sample(rig, tr, tr["hand_sequence_ref"], tr["allowed_contact_pairs"], tr["payload_ref"])
    # Retain the independent CPU gate used by cuRobo proposals on its
    # supported fixed-hand empty transit profile.
    if (tr["payload_ref"] is None and not tr["allowed_contact_pairs"] and
            all(hand == tr["hand_sequence_ref"][0] for hand in tr["hand_sequence_ref"])):
        from .curobo_arm import checked_path
        if not checked_path(rig, tr["positions"], tr["hand_sequence_ref"][0]["positions"],
                            start=tr["start_state"]["positions"],
                            flange_target=pose(tr["palm_pose_ref"], "world") @ np.linalg.inv(rig.mount)):
            raise Rejected("trajectory_mismatch", detail="cuRobo CPU transit gate")
    if not np.allclose(joints(tr["start_state"], names(rig), ARM_LIMITS), tr["positions"][0], atol=1e-6, rtol=0):
        raise Rejected("trajectory_mismatch", detail="start")
    data = mj.MjData(rig.model)
    data.qpos[:7] = tr["positions"][-1]
    mj.mj_kinematics(rig.model, data)
    error = pose_error(data, rig.palm, pose(tr["palm_pose_ref"], "world"))
    if np.linalg.norm(error[:3]) > .005 or np.linalg.norm(error[3:]) > .05:
        raise Rejected("trajectory_mismatch", detail="goal")
    return dict(trajectory_id=trajectory_id, **report)


def pick_place(*, asset_ref, grasp_id, receiver=None, scene_version, task_spec=None, backend="cpu", placement_angles_deg=None):
    """Run and independently replay a version-bound C1 PickPlace request in simulation."""
    from .wa37_pickplace import pick_place as simulate
    return simulate(asset_ref=asset_ref, grasp_id=grasp_id, receiver=receiver, scene_version=scene_version, task_spec=task_spec, backend=backend, placement_angles_deg=placement_angles_deg)


TOOLS = {fn.__name__: fn for fn in (solve_ik, plan_motion, check_collision, validate_motion,
                                     plan_articulation, plan_coverage, pick_place)}
