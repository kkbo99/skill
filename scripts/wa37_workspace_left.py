"""Mirror the R6 carton pose in the native C1 left hand; offline geometric diagnosis."""

import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np
import trimesh

from dexdemo.planning.arm_grasp import ArmIK
from dexdemo.simulation.grasp_scene import APPROACH, LIFT
from dexdemo.simulation.o6_grasp import O6Grasp
from dexdemo.simulation.wa37_c1_scene import competition_model
from scripts.p4a2_arm.witness import surface_crossing
from scripts.wa37_workspace import arm_indices, checked_contacts, digest


def mirrored_pose(pose):
    # Reflection in object y (carton box collision geoms are symmetric in y)
    # and in palm y (Worker C's left O6 mirror) produces a proper rotation.
    reflection = np.diag([1.0, -1.0, 1.0, 1.0])
    return reflection @ np.asarray(pose) @ reflection


def original_clearance(root, d, side):
    import fcl

    objects, triangles = [], []
    for n in (5, 7):
        f = root / f"assets/robot/7NNaxis_arm/meshes/joint{n}_Link.STL"
        mesh = trimesh.load_mesh(f, process=False)
        b = d.body(f"{side}_joint{n}_Link")
        points = mesh.vertices @ b.xmat.reshape(3, 3).T + b.xpos
        bvh = fcl.BVHModel()
        bvh.beginModel()
        bvh.addSubModel(points, mesh.faces)
        bvh.endModel()
        objects.append(fcl.CollisionObject(bvh))
        triangles.append(points[mesh.faces])
    distance = fcl.distance(*objects, fcl.DistanceRequest(), fcl.DistanceResult())
    return {
        "distance_m": float(distance),
        "strict_triangle_crossing": surface_crossing(*triangles),
    }


def inspect(root, prior, output):
    source = json.loads(prior.read_text())
    rec = source["entries"][source["grasp_id"]]["record"]
    path = root / "generated/scene.xml"
    m = competition_model(path, digest(path))
    d = mj.MjData(m)
    mj.mj_resetDataKeyframe(m, d, m.key("home").id)
    mj.mj_forward(m, d)
    side = "left"
    row = {"body": "milk_carton_1", "stage": "approach"}
    qa, dv, bounds = arm_indices(m, side)
    qhome = d.qpos[qa].copy()
    palm = m.body("left_hand_base_link").id
    ik = ArmIK(m, bounds.T, palm, qpos=qa, dofs=dv)
    obj = d.body(row["body"])
    world = np.eye(4)
    world[:3, :3] = obj.xmat.reshape(3, 3)
    world[:3, 3] = obj.xpos
    obj_q = int(m.jnt_qposadr[m.body_jntadr[obj.id]])
    candidate = mirrored_pose(rec["T_object_palm"])
    target = world @ candidate
    retreat = world[:3, :3] @ (np.array([1.0, -1.0, 1.0]) * rec["retreat_object"])
    hand = O6Grasp()
    ha = [
        m.joint("left_" + hand.m.joint(i).name.removeprefix("rh_")).qposadr[0]
        for i in range(11)
    ]
    states = [
        hand.expand([rec[k][n] for n in hand.names])
        for k in ("u_pregrasp", "u_squeeze")
    ]
    # Test the actual compiled left chain against the right, in their own palm frames.
    right_ha = [
        m.joint("right_" + hand.m.joint(i).name.removeprefix("rh_")).qposadr[0]
        for i in range(11)
    ]
    mirror = np.diag([1.0, -1.0, 1.0])
    linkage = []
    for child, parent, ratio in zip(hand.passive, hand.parents, hand.ratios):
        cj = m.joint("left_" + hand.m.joint(child).name.removeprefix("rh_")).id
        pj = m.joint("left_" + hand.m.joint(parent).name.removeprefix("rh_")).id
        eq = np.flatnonzero(
            (m.eq_type == mj.mjtEq.mjEQ_JOINT)
            & (m.eq_obj1id == cj)
            & (m.eq_obj2id == pj)
        )
        linkage.append(
            bool(
                len(eq) == 1
                and m.eq_active0[eq[0]]
                and np.isclose(m.eq_data[eq[0], 1], ratio)
            )
        )
    mirror_errors = []
    for state in states:
        d.qpos[ha] = d.qpos[right_ha] = state
        mj.mj_kinematics(m, d)
        for i in range(11):
            name = hand.m.body(hand.m.jnt_bodyid[i]).name.removeprefix("rh_")
            poses = []
            for prefix in ("right_", "left_"):
                base = d.body(prefix + "hand_base_link")
                b = d.body(prefix + name)
                rot = base.xmat.reshape(3, 3).T
                poses.append((rot @ (b.xpos - base.xpos), rot @ b.xmat.reshape(3, 3)))
            mirror_errors.append(
                [
                    np.linalg.norm(mirror @ poses[0][0] - poses[1][0]),
                    np.max(abs(mirror @ poses[0][1] @ mirror - poses[1][1])),
                ]
            )
    mj.mj_resetDataKeyframe(m, d, m.key("home").id)
    contacts = checked_contacts(m, d, row, side)
    result = {
        "source": digest(prior),
        "grasp_id": rec["grasp_id"],
        "side": side,
        "mirrored_T_object_palm": candidate.tolist(),
        "native_home_contacts": contacts,
        "linkage_equality_checks": linkage,
        "mirror_fk_max_m_matrix": np.max(mirror_errors, axis=0).tolist(),
        "source_surface_left_J5_J7": original_clearance(root, d, "left"),
        "source_surface_right_J5_J7": original_clearance(root, d, "right"),
        "home_to_pregrasp_eligible": not contacts,
        "attempts": [],
    }
    goals = [
        ("pregrasp", target[:3, 3] + APPROACH * retreat),
        ("closure", target[:3, 3]),
        ("lift", target[:3, 3] + [0, 0, LIFT]),
    ]
    for seed in [qhome, *np.random.default_rng(37).uniform(*bounds, (15, 7))]:
        q = seed
        attempt = []
        for stage, xyz in goals:
            pose = target.copy()
            pose[:3, 3] = xyz
            try:
                q = ik.solve(pose, q)
            except ValueError:
                attempt.append(
                    {
                        "stage": stage,
                        "ik": False,
                        "residual_m_rad": ik.failure_residual.tolist(),
                    }
                )
                break
            d.qpos[qa] = q
            d.qpos[ha] = states[0 if stage == "pregrasp" else 1]
            d.qpos[obj_q + 2] = world[2, 3] + (LIFT if stage == "lift" else 0)
            pairs = checked_contacts(m, d, dict(row, stage=stage), side)
            attempt.append(
                {"stage": stage, "ik": True, "q_rad": q.tolist(), "contacts": pairs}
            )
        result["attempts"].append(attempt)
    # With the home already excluded by original surfaces, diagnose the remaining
    # poses independently. A failed prior waypoint must not hide a reachable endpoint.
    landing = target.copy()
    landing[:3, 3] += (
        d.site("dry_waste_bin_opening").xpos + [0, 0, 0.035] - world[:3, 3]
    )
    anchors = np.array([d.joint(f"left_j{i}").xanchor.copy() for i in range(1, 8)])
    d.qpos[qa] = qhome
    mj.mj_kinematics(m, d)
    wrist = d.body("left_hand_base_link")
    joint7_in_palm = wrist.xmat.reshape(3, 3).T @ (
        d.joint("left_j7").xanchor - wrist.xpos
    )
    result["independent_6D"] = {}
    for stage, xyz in [*goals, ("above_dry_opening", landing[:3, 3])]:
        pose = target.copy()
        pose[:3, 3] = xyz
        required = float(
            np.linalg.norm(pose[:3, :3] @ joint7_in_palm + xyz - anchors[0])
        )
        bound = float(np.linalg.norm(np.diff(anchors, axis=0), axis=1).sum())
        solved = []
        for seed in [qhome, *np.random.default_rng(73).uniform(*bounds, (15, 7))]:
            try:
                solved.append(ik.solve(pose, seed).tolist())
            except ValueError:
                pass
        result["independent_6D"][stage] = {
            "target_palm_world": pose.tolist(),
            "required_J1_J7_m": required,
            "upper_bound_m": bound,
            "seeds": 16,
            "ik_witnesses": solved,
        }
    output.write_text(json.dumps(result, indent=2))
    print(
        "attempts",
        len(result["attempts"]),
        "original",
        result["source_surface_left_J5_J7"],
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("worker_c", "prior", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    inspect(args.worker_c, args.prior, args.output)
