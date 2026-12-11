"""Bounded fixed-base O6 front-edge contact and passive bin-lid articulation audit."""

from copy import copy
import argparse
import json
import os
from hashlib import sha256
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from dexdemo.planning.arm_grasp import find_path, time_path
from dexdemo.planning.arm_ik import ArmIK
from dexdemo.planning.wa37_geometry import plan_articulation
from dexdemo.simulation.grasp_scene import descendants
from dexdemo.simulation.o6_grasp import O6Grasp
from dexdemo.simulation.wa37_c1_scene import competition_model


def edge_arc(m, d, bin_name, start, rotation):
    joint = m.joint(bin_name + "_hinge")
    site = m.site(bin_name + "_lid_front_edge")
    if (
        joint.type[0] != mj.mjtJoint.mjJNT_HINGE
        or site.bodyid[0] != joint.bodyid[0]
        or any(
            m.actuator_trnid[i, 0] == joint.id
            for i in range(m.nu)
            if m.actuator_trntype[i] == mj.mjtTrn.mjTRN_JOINT
        )
    ):
        raise ValueError("ExpectedPassiveLidHinge")
    spec = {
        "frame": "world",
        "joint_type": "hinge",
        "axis": d.xaxis[joint.id],
        "anchor": d.xanchor[joint.id],
        "limits": joint.range,
        "current": float(d.qpos[joint.qposadr[0]]),
        "target": float(joint.range[1]),
        "palm_pose": {
            "position": start,
            "xyzw": Rotation.from_matrix(rotation).as_quat(),
        },
    }
    return plan_articulation(part_ref=spec, grasp_id=bin_name + "/front_edge", steps=12)


def contact_conflict(m, d, robot, tip, lid):
    for c in d.contact:
        a, b = map(int, c.geom)
        if c.dist < -0.00001 and (a in robot or b in robot) and {a, b} != {tip, lid}:
            return [
                m.geom(g).name or m.body(m.geom_bodyid[g]).name if g >= 0 else "flex"
                for g in (a, b)
            ]
    return None


def drive_prefix(
    m,
    qadr,
    tip,
    lid,
    robot,
    joint,
    transit,
    arc,
    destination,
    *,
    data=None,
    record_positions=False,
):
    """Replayable position-servo probe from the original home keyframe."""
    from xml.etree import ElementTree as ET

    from dexdemo.simulation.arm_o6 import URDF

    if data is None:
        data = mj.MjData(m)
        mj.mj_resetDataKeyframe(m, data, m.key("home").id)
    negative = copy(data)
    mj.mj_forward(m, data)
    arm = [m.joint(f"right_j{i}") for i in range(1, 8)]
    drives = [m.actuator(j.name).id for j in arm]
    dofs = [j.dofadr[0] for j in arm]
    limits = np.array([j.range for j in arm])
    velocity = np.array(
        [
            float(j.find("limit").get("velocity"))
            for j in ET.parse(URDF).findall("joint")
        ]
    )
    hand_drives = [
        m.actuator(i).id
        for i in range(m.nu)
        if m.actuator(i).name.startswith("right_") and m.actuator(i).id not in drives
    ]
    m.actuator_forcelimited[hand_drives] = True
    m.actuator_forcerange[hand_drives] = [-4.0, 4.0]
    phases = [
        ("transit", time_path(transit, np.minimum(0.65, velocity), minimum_total=1.5)),
        ("arc", time_path(arc, np.minimum(0.35, velocity), minimum_total=1.5)),
    ]
    hand = O6Grasp()
    hand_q = [
        m.joint("right_" + hand.m.joint(i).name.removeprefix("rh_")).qposadr[0]
        for i in range(11)
    ]
    records, controls, positions, collision = [], [], [], None
    reason = "PrefixEnded"
    site = m.site(joint.name.replace("_hinge", "_lid_front_edge")).id
    for label, path in phases:
        for i in range(int(np.ceil(path.duration / m.opt.timestep))):
            data.ctrl[drives] = path.at((i + 1) * m.opt.timestep)
            mj.mj_step(m, data)
            mj.mj_forward(m, data)
            collision = contact_conflict(m, data, robot, tip, lid)
            force_z = normal = depth = 0.0
            for k, c in enumerate(data.contact):
                pair = set(c.geom)
                if pair.intersection(robot):
                    depth = max(depth, -c.dist)
                    if (
                        pair != {tip, lid}
                        and c.efc_address >= 0
                        and data.efc_force[c.efc_address] > 0.0001
                    ):
                        collision = [
                            m.geom(g).name or m.body(m.geom_bodyid[g]).name
                            if g >= 0
                            else "flex"
                            for g in c.geom
                        ]
                if pair != {tip, lid}:
                    continue
                local = data.site_xmat[site].reshape(3, 3).T @ (
                    c.pos - data.site_xpos[site]
                )
                if np.any(abs(local) > m.site_size[site] + 1e-6):
                    collision = ["finger", "outside_lid_front_edge"]
                    break
                wrench = np.zeros(6)
                mj.mj_contactForce(m, data, k, wrench)
                normal += wrench[0]
                force_z += (1 if c.geom2 == lid else -1) * (
                    c.frame.reshape(3, 3).T @ wrench[:3]
                )[2]
            controls.append(data.ctrl[drives].copy())
            if record_positions:
                positions.append(data.qpos.copy())
            hand_angles = data.qpos[hand_q]
            linkage = float(
                max(
                    abs(
                        hand_angles[hand.passive]
                        - hand_angles[hand.parents] * hand.ratios
                    )
                )
            )
            torque = float(max(abs(data.actuator_force[hand_drives])))
            records.append(
                [
                    data.time,
                    int(label == "arc"),
                    data.qpos[joint.qposadr[0]],
                    normal,
                    force_z,
                    depth,
                    torque,
                    linkage,
                ]
            )
            if collision:
                reason = "RobotCollision"
            elif depth > 0.002:
                reason = "PenetrationLimit"
            elif linkage > 0.020:
                reason = "HandLinkageLimit"
            elif (
                np.any(abs(data.qvel[dofs]) > velocity + 0.0001)
                or np.any(data.qpos[qadr] < limits[:, 0] - 0.0001)
                or np.any(data.qpos[qadr] > limits[:, 1] + 0.0001)
                or torque > 4.000001
            ):
                reason = "DriveLimit"
            elif np.any(data.warning.number) or not np.isfinite(data.qpos).all():
                reason = "UnstableSimulation"
            if reason != "PrefixEnded":
                break
        if reason != "PrefixEnded":
            break
    observations = np.asarray(records)
    np.savez_compressed(
        destination,
        ctrl_arm=np.asarray(controls),
        **({"qpos": np.asarray(positions)} if record_positions else {}),
        samples=observations,
        columns=[
            "time_s",
            "arc",
            "lid_rad",
            "front_edge_normal_N",
            "front_edge_upward_N",
            "robot_penetration_m",
            "hand_peak_torque_nm",
            "linkage_rad",
        ],
    )
    # Hold the initial actuator commands in a copy of this operation’s starting state.
    passive = [float(negative.qpos[joint.qposadr[0]])]
    for _ in records:
        mj.mj_step(m, negative)
        passive.append(float(negative.qpos[joint.qposadr[0]]))
    neg_path = destination.with_name(destination.stem + "-no-motion.npy")
    np.save(neg_path, passive, allow_pickle=False)
    return {
        "reason": reason,
        "collision": collision,
        "steps": len(records),
        "arc_steps": int(observations[:, 1].sum()),
        "max_robot_penetration_m": float(observations[:, 5].max()),
        "max_hand_torque_nm": float(observations[:, 6].max()),
        "max_linkage_rad": float(observations[:, 7].max()),
        "no_motion_max_rad": max(passive),
        "no_motion_trace": neg_path.name,
        "no_motion_sha256": sha256(neg_path.read_bytes()).hexdigest(),
        "stable_unloaded_open": bool(
            len(observations) >= 300
            and np.all(abs(observations[-300:, 2] - joint.range[1]) <= np.deg2rad(5))
            and np.all(observations[-300:, 3] <= 0.0001)
            and np.max(abs(np.diff(observations[-300:, 2]))) <= 0.01 * m.opt.timestep
        ),
        "max_hinge_rad": float(observations[:, 2].max()),
        "end_hinge_rad": float(observations[-1, 2]),
        "loaded_steps": int((observations[:, 3] > 0.0001).sum()),
        "max_front_edge_normal_N": float(observations[:, 3].max()),
        "trace": destination.name,
        "trace_sha256": sha256(destination.read_bytes()).hexdigest(),
    }


def advancing_prefix(result, initial):
    """Admit a preview only when controlled contact leaves the hinge farther open."""
    return (
        result["reason"] == "PrefixEnded"
        and result["loaded_steps"] > 0
        and result["end_hinge_rad"] > max(initial, result["no_motion_max_rad"]) + 0.01
    )


def audit(scene, bin_name, output, *, live=None, screen_drives=False):
    version = sha256(scene.read_bytes()).hexdigest()
    if live is None:
        m = competition_model(scene, version)
        d = mj.MjData(m)
        mj.mj_resetDataKeyframe(m, d, m.key("home").id)
    else:
        m, native = live
        d = copy(native)
    mj.mj_forward(m, d)
    arm = [m.joint(f"right_j{i}") for i in range(1, 8)]
    qadr = np.array([j.qposadr[0] for j in arm])
    limits = np.asarray([j.range.copy() for j in arm])
    home = d.qpos[qadr].copy()
    palm = m.body("right_hand_base_link").id
    tip_body = m.body("right_middle_distal").id
    robot = set(
        np.flatnonzero(descendants(m, m.body("right_sdk_base").id)[m.geom_bodyid])
    )
    tip = next(
        g
        for g in range(m.ngeom)
        if m.geom_bodyid[g] == tip_body and m.geom_contype[g] == 16
    )
    lid = m.geom(bin_name + "_lid_panel").id
    site = m.site(bin_name + "_lid_front_edge")
    joint = m.joint(bin_name + "_hinge")
    saved_q = d.qpos.copy()
    rotation = d.site_xmat[site.id].reshape(3, 3)
    edge = d.site_xpos[site.id].copy()
    palm_rot = d.xmat[palm].reshape(3, 3)
    mesh = m.geom_dataid[tip]
    vertices = m.mesh_vert[
        m.mesh_vertadr[mesh] : m.mesh_vertadr[mesh] + m.mesh_vertnum[mesh]
    ]
    vertices = (
        vertices @ d.geom_xmat[tip].reshape(3, 3).T + d.geom_xpos[tip] - d.xpos[palm]
    ) @ palm_rot
    seeds = [home, *np.random.default_rng(0).uniform(*limits.T, (2, 7))]
    ik = ArmIK(m, limits, palm, qpos=qadr, dofs=[j.dofadr[0] for j in arm], state=d.qpos)
    rows, prefixes = [], []
    report = {
        "bin": bin_name,
        "scene_sha256": version,
        "arm": "right",
        "hinge": joint.name,
        "home_angle_rad": float(d.qpos[joint.qposadr[0]]),
        "target_rad": float(joint.range[1]),
        "site": site.name,
        "site_xyz": edge.tolist(),
        "tip": m.body(tip_body).name,
        "seed": 0,
        "seeds_per_contact": 3,
        "rows": rows,
    }
    for x in (-0.8, 0.0, 0.8):
        for pitch, roll in ((0, 0), (0, 90), (0, -90), (0, 180), (25, 0), (-25, 0)):
            # The open middle fingertip faces toward the bin. Target its true
            # convex-mesh support vertex on the vertical front face of the panel.
            R = (
                rotation
                @ Rotation.from_euler("x", pitch - 90, degrees=True).as_matrix()
                @ Rotation.from_euler("z", roll, degrees=True).as_matrix()
            )
            forward = rotation[:, 1]
            local_tip = vertices[np.argmax(vertices @ R.T @ forward)]
            goal = edge + rotation @ [x * site.size[0], -site.size[1] + 0.0002, 0.0]
            pose = np.eye(4)
            pose[:3, :3], pose[:3, 3] = R, goal - R @ local_tip
            row = {
                "site_x_fraction": x,
                "pitch_roll_deg": [pitch, roll],
                "target_xyz": goal.tolist(),
                "attempts": [],
            }
            rows.append(row)
            arc = edge_arc(m, d, bin_name, pose[:3, 3], R)
            row["geometry_backend"] = arc["geometry_backend"]
            for seed in seeds:
                trial = {}
                row["attempts"].append(trial)
                try:
                    q = ik.solve(pose, seed)
                except ValueError:
                    trial.update(
                        reason="ContactIKUnreachable",
                        residual=ik.failure_residual.tolist(),
                    )
                    continue
                d.qpos[qadr] = q
                mj.mj_forward(m, d)
                conflict = contact_conflict(m, d, robot, tip, lid)
                tip_gap = mj.mj_geomDistance(m, d, tip, lid, 0.1, None)
                trial.update(
                    contact_q=q.tolist(), gap_m=float(tip_gap), collision=conflict
                )
                if conflict or abs(tip_gap) > 0.0005:
                    trial["reason"] = (
                        "ContactPoseCollision" if conflict else "NoTipContact"
                    )
                    continue
                path = [q]
                for waypoint in arc["palm_targets"][1:]:
                    pose_wp = np.eye(4)
                    pose_wp[:3, :3] = Rotation.from_quat(waypoint["xyzw"]).as_matrix()
                    pose_wp[:3, 3] = waypoint["position"]
                    try:
                        path.append(ik.solve(pose_wp, path[-1]))
                    except ValueError:
                        break
                trial["arc_nodes_reached"] = len(path)
                if len(path) >= 2:
                    prefixes.append(
                        (len(path), len(rows) - 1, len(row["attempts"]) - 1, path)
                    )
                if len(path) != len(arc["palm_targets"]):
                    trial["reason"] = "ArcIKUnreachable"
                    continue

                trial["reason"] = "FullArcIK"
    report["dynamics"] = {"reason": "NoCollisionFreeTransit", "steps": 0}
    # At most six transit searches and one actual drive per bin, longest arc first.
    report["transit_attempts"] = []
    selected = None
    for length, row_id, attempt, path in sorted(prefixes, key=lambda x: -x[0])[:6]:

        def free(q):
            d.qpos[qadr] = q
            mj.mj_forward(m, d)
            return contact_conflict(m, d, robot, tip, lid) is None

        summary = {"row": row_id, "initialization": attempt, "arc_nodes": length}
        report["transit_attempts"].append(summary)
        try:
            transit = find_path(home, path[0], limits, free, budget=64)
        except ValueError as exc:
            summary["reason"] = str(exc)
            continue
        summary["reason"] = "TransitFound"
        if screen_drives:
            preview = drive_prefix(
                m,
                qadr,
                tip,
                lid,
                robot,
                joint,
                transit,
                path,
                output / f"preview-{row_id}-{attempt}.npz",
                data=copy(native),
            )
            summary["preview"] = preview
            if not advancing_prefix(preview, report["home_angle_rad"]):
                report["dynamics"] = {"reason": "NoSafeOpeningProgress", "steps": 0}
                continue
        selected = (transit, path)
        report["selected"] = [row_id, attempt]
        break
    if selected is not None:
        report["dynamics"] = drive_prefix(
            m,
            qadr,
            tip,
            lid,
            robot,
            joint,
            *selected,
            output / (bin_name + ".npz"),
            data=None if live is None else native,
            record_positions=live is not None,
        )
    if not np.array_equal(d.qpos[joint.qposadr], saved_q[joint.qposadr]):
        raise ValueError("PassiveLidStateChanged")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=False, parents=True)
    scene = Path(os.environ["DEXDEMO_WORKER_C_ROOT"]) / "generated/scene.xml"
    for name in ("dry_waste_bin", "wet_waste_bin"):
        result = audit(scene, name, args.output)
        (args.output / (name + ".json")).write_text(
            json.dumps(result, indent=2, allow_nan=False)
        )
