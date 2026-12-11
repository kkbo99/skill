"""Offline C1 native-home endpoint audit. Raw outputs belong in controlled storage."""

import argparse
import json
import subprocess
from hashlib import sha256
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from dexdemo.planning.wa37_c1_tasks import competition_tasks
from dexdemo.simulation.wa37_c1_scene import competition_model


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def fk(m, d):
    mj.mj_kinematics(m, d)
    mj.mj_comPos(m, d)


def frame(d, site):
    s = d.site(site)
    return s.xpos.copy(), s.xmat.reshape(3, 3).copy()


def arm_indices(m, side):
    joints = [m.joint(f"{side}_j{i}").id for i in range(1, 8)]
    return m.jnt_qposadr[joints], m.jnt_dofadr[joints], m.jnt_range[joints].T


def lineage(root, m, d):
    repo = Path(__file__).resolve().parents[1]
    robot = root / "assets/robot"
    matches = {}
    for a, b in [
        (robot / "o6", repo / "assets/linker-sim-assets/hands/o6"),
        (robot / "7NNaxis_arm", repo / "third_party/7NNaxis_arm"),
    ]:
        for f in sorted(a.rglob("*")):
            if f.is_file() and f.suffix.lower() in {".urdf", ".xml", ".obj", ".stl"}:
                other = b / f.relative_to(a)
                matches[f"{a.name}/{f.relative_to(a)}"] = {
                    "source_sha256": digest(f),
                    "matches": other.is_file() and digest(f) == digest(other),
                }
    samples = json.loads(
        (root / "config/simulation/robot/fk_samples.json").read_text()
    )["samples"]
    stats = {}
    for side in ("left", "right"):
        qa, _, _ = arm_indices(m, side)
        err = []
        for row in samples:
            if row["arm"] != side:
                continue
            d.qpos[qa] = np.deg2rad(row["q_deg"])
            fk(m, d)
            p, R = frame(d, side + "_tcp")
            base, B = frame(d, side + "_sdk_base")
            truth = row["tcp_xyz_m_rpy_deg"]
            rel = Rotation.from_euler(
                "xyz", truth[3:], degrees=True
            ).inv() * Rotation.from_matrix(B.T @ R)
            err.append(
                [
                    1000 * np.linalg.norm(B.T @ (p - base) - truth[:3]),
                    np.rad2deg(rel.magnitude()),
                ]
            )
        stats[side] = {
            "samples": len(err),
            "mean_mm_deg": np.mean(err, axis=0).tolist(),
            "max_mm_deg": np.max(err, axis=0).tolist(),
        }
    return {"cad": matches, "fk_sdk": stats}


def cases(m, d, tasks):
    rows = []

    def add(name, stage, p, body, **kw):
        rows.append(
            dict(
                case=name,
                stage=stage,
                target_world_m=np.asarray(p).tolist(),
                body=body,
                **kw,
            )
        )

    for name, receiver in tasks["receiver_by_instance"].items():
        suffix = {
            "milk_carton_1": "col_0",
            "banana_peel_1": "stem",
            "spoon_1": "handle",
        }.get(name)
        gs = [i for i in range(m.ngeom) if m.geom(i).name.startswith(name + "_wall_")]
        gid = (
            m.geom(name + "_" + suffix).id
            if suffix
            else min(gs, key=lambda i: d.geom_xpos[i, 1])
        )
        p = d.geom_xpos[gid].copy()
        axes = d.geom_xmat[gid].reshape(3, 3)
        if m.geom_type[gid] == mj.mjtGeom.mjGEOM_BOX:
            # Front face for carton/rim; upper face of the flat spoon handle.
            direction = (
                np.array([0, 0, 1]) if suffix == "handle" else np.array([0, -1, 0])
            )
            axis = np.argmax(abs(axes.T @ direction))
            p += (
                axes[:, axis]
                * np.sign(axes[:, axis] @ direction)
                * m.geom_size[gid, axis]
            )
        else:
            p[2] += m.geom_size[gid, 0]
        add(name, "approach", p + [0, 0, 0.045], "", anchor=m.geom(gid).name)
        add(name, "functional_contact", p, name, anchor=m.geom(gid).name)
        inter = m.site(receiver + "_interior")
        centre = d.site(inter.name).xpos.copy()
        centre[2] += m.site_size[inter.id, 2] + 0.025
        # Maintain the native object rotation and a specified fixed tool/object transform.
        shift = centre - d.body(name).xpos
        add(
            name,
            "held_above_receiver",
            p + shift,
            name,
            receiver=receiver,
            object_translation_m=shift.tolist(),
            object_origin_world_m=centre.tolist(),
        )
    for bin_name in tasks["bin_lid_joints"]:
        j = m.joint(bin_name + "_hinge")
        for angle in (0, 30, 90):
            d.qpos[j.qposadr[0]] = np.deg2rad(angle)
            fk(m, d)
            edge = d.site(bin_name + "_lid_front_edge")
            p = edge.xpos + edge.xmat.reshape(3, 3) @ np.array([0.0, -0.005, -0.004])
            if angle == 0:
                add(bin_name, "approach", p + [0, -0.03, 0], "")
            add(bin_name, f"lid_edge_{angle}deg", p, bin_name + "_lid", hinge_deg=angle)
        d.qpos[j.qposadr[0]] = 0
        fk(m, d)
    flex = mj.mj_name2id(m, mj.mjtObj.mjOBJ_FLEX, "cloth")
    n = m.flex_vertadr[flex]
    p = d.xpos[m.flex_vertbodyid[n]].copy()
    add("cloth", "approach", p + [0, 0, 0.045], "")
    add("cloth", "functional_contact", p, "cloth")
    for anchor, stage, p in [
        ("debris_bead_00_geom", "wipe", d.geom("debris_bead_00_geom").xpos),
        (
            "debris_collector_interior",
            "sweep_into_collector",
            d.site("debris_collector_interior").xpos + [0, 0, 0.025],
        ),
        (
            "cloth_rack_hang_region",
            "hang",
            d.site("cloth_rack_hang_region").xpos + [0, 0, 0.01],
        ),
    ]:
        add("cloth", stage, p, "cloth", anchor=anchor)
    beads = [i for i in range(m.ngeom) if m.geom(i).name.startswith("debris_bead_")]
    for label, axis, sign in (
        ("left", 0, -1),
        ("right", 0, 1),
        ("front", 1, -1),
        ("back", 1, 1),
    ):
        g = max(beads, key=lambda i: sign * d.geom_xpos[i, axis])
        add("cloth", "wipe_" + label, d.geom_xpos[g], "cloth", anchor=m.geom(g).name)
    return rows


class Arm:
    def __init__(self, m, d, side, starts):
        self.m, self.d, self.side = m, d, side
        self.qa, self.dv, self.bounds = arm_indices(m, side)
        self.home = d.qpos[self.qa].copy()
        self.starts = [
            self.home,
            *np.random.default_rng(37).uniform(*self.bounds, (starts - 1, 7)),
        ]
        self.tcp = side + "_tcp"
        self.body = m.site(self.tcp).bodyid[0]
        tip = m.body(side + "_index_distal").id
        g = next(
            i for i in range(m.ngeom) if m.geom_bodyid[i] == tip and m.geom_contype[i]
        )
        mesh = m.geom_dataid[g]
        k = m.mesh_vertadr[mesh]
        verts = (
            m.mesh_vert[k : k + m.mesh_vertnum[mesh]] @ d.geom_xmat[g].reshape(3, 3).T
            + d.geom_xpos[g]
        )
        p, R = frame(d, self.tcp)
        self.tip = R.T @ (verts[np.argmax(np.linalg.norm(verts - p, axis=1))] - p)
        self.down = R.copy()
        anchors = np.array(
            [d.joint(f"{side}_j{i}").xanchor.copy() for i in range(1, 8)]
        )
        self.base = anchors[0]
        self.bound = np.linalg.norm(np.diff(anchors, axis=0), axis=1).sum()
        self.j7 = R.T @ (anchors[-1] - p)
        self.jp = np.zeros((3, m.nv))
        self.jr = np.zeros_like(self.jp)

    def solve(self, target, fixed):
        m, d = self.m, self.d
        radial = float(np.linalg.norm(target - self.base))
        bound = float(self.bound + np.linalg.norm(self.tip - self.j7))
        required = (
            float(np.linalg.norm(target + self.down @ (self.j7 - self.tip) - self.base))
            if fixed
            else radial
        )
        allowed = float(self.bound) if fixed else bound
        rec = {
            "required_m": required,
            "upper_bound_m": allowed,
            "mode": "home_orientation" if fixed else "free_orientation",
        }
        if required > allowed + 1e-6:
            return dict(**rec, status="link_length_exclusion")

        def state(q):
            d.qpos[self.qa] = q
            fk(m, d)
            p, R = frame(d, self.tcp)
            return p + R @ self.tip, R

        def fun(q):
            tip, R = state(q)
            return (
                np.r_[tip - target, 0.1 * (R[:, :2] - self.down[:, :2]).T.ravel()]
                if fixed
                else tip - target
            )

        def jac(q):
            tip, R = state(q)
            mj.mj_jac(m, d, self.jp, self.jr, tip, self.body)
            J = self.jp[:, self.dv]
            if fixed:
                omega = self.jr[:, self.dv].T
                J = np.vstack([J, *[0.1 * np.cross(omega, R[:, k]).T for k in (0, 1)]])
            return J

        best = None
        for seed in self.starts:
            opt = least_squares(
                fun,
                seed,
                jac=jac,
                bounds=self.bounds,
                max_nfev=60,
                ftol=1e-9,
                gtol=1e-9,
                xtol=1e-9,
            )
            pt, R = state(opt.x)
            pos = float(np.linalg.norm(pt - target))
            angle = float(np.rad2deg(Rotation.from_matrix(self.down.T @ R).magnitude()))
            hit = pos <= 0.002 and (not fixed or angle <= 2)
            contact = self.contacts() if hit else None
            trial = dict(
                **rec,
                status="ik_witness" if hit else "finite_search_miss",
                pos_err_m=pos,
                home_orientation_err_deg=angle,
                q_rad=opt.x.tolist(),
                contacts=contact,
            )
            score = (not hit, len(contact or []), pos + (0.001 * angle if fixed else 0))
            if best is None or score < best[0]:
                best = (score, trial)
            if hit and not contact:
                break
        return best[1]

    def contacts(self):
        m, d = self.m, self.d
        mj.mj_fwdPosition(m, d)
        records = []
        for c in d.contact:
            if c.dist >= -1e-5:
                continue
            names = [
                m.body(m.geom_bodyid[g]).name
                if g >= 0
                else mj.mj_id2name(m, mj.mjtObj.mjOBJ_FLEX, f)
                for g, f in zip(c.geom, c.flex)
            ]
            if any(n.startswith(self.side + "_") for n in names):
                records.append([*names, float(c.dist)])
        return records


def checked_contacts(m, d, row, side):
    mj.mj_fwdPosition(m, d)
    result = []
    for c in d.contact:
        if c.dist >= -1e-5:
            continue
        names = [
            m.body(m.geom_bodyid[g]).name
            if g >= 0
            else mj.mj_id2name(m, mj.mjtObj.mjOBJ_FLEX, f)
            for g, f in zip(c.geom, c.flex)
        ]
        robot = [n.startswith(side + "_") for n in names]
        if not any(robot):
            continue
        other = names[1] if robot[0] else names[0]
        finger = names[0] if robot[0] else names[1]
        expected = (
            other == row["body"]
            and finger == side + "_index_distal"
            and row["stage"] not in ("approach", "held_above_receiver")
        )
        result.append(
            {
                "bodies": names,
                "geoms": [m.geom(g).name if g >= 0 else "flex" for g in c.geom],
                "depth_m": float(-c.dist),
                "target_index_contact": expected,
            }
        )
    return result


def object_scene_contacts(model, data, row):
    """Evaluate the object at the requested pose even if there is no arm IK."""
    mj.mj_resetDataKeyframe(model, data, model.key("home").id)
    obj = model.body(row["case"]).id
    q = model.jnt_qposadr[model.body_jntadr[obj]]
    data.qpos[q : q + 3] += row["object_translation_m"]
    mj.mj_fwdPosition(model, data)
    records = []
    for contact in data.contact:
        if contact.dist >= -1e-5:
            continue
        bodies = [model.geom_bodyid[g] if g >= 0 else -1 for g in contact.geom]
        touched = [b >= 0 and model.body_rootid[b] == obj for b in bodies]
        if sum(touched) != 1:
            continue
        records.append(
            {
                "bodies": [model.body(b).name if b >= 0 else "flex" for b in bodies],
                "geoms": [
                    model.geom(g).name if g >= 0 else "flex" for g in contact.geom
                ],
                "depth_m": float(-contact.dist),
            }
        )
    return records


def replay_endpoints(scene, rows):
    model = competition_model(scene, digest(scene))
    data = mj.MjData(model)
    for row in rows:
        if "object_translation_m" in row:
            row["posed_object_scene_penetrations"] = object_scene_contacts(
                model, data, row
            )
        for side in ("right", "left"):
            qa, _, _ = arm_indices(model, side)
            for mode in ("constrained", "free"):
                record = row[side][mode]
                if record["status"] != "ik_witness":
                    continue
                mj.mj_resetDataKeyframe(model, data, model.key("home").id)
                home = data.qpos[qa].copy()
                if "hinge_deg" in row:
                    data.qpos[model.joint(row["case"] + "_hinge").qposadr[0]] = (
                        np.deg2rad(row["hinge_deg"])
                    )
                if "object_translation_m" in row:
                    q = model.jnt_qposadr[model.body_jntadr[model.body(row["case"]).id]]
                    data.qpos[q : q + 3] += row["object_translation_m"]
                data.qpos[qa] = record["q_rad"]
                contacts = checked_contacts(model, data, row, side)
                record["reviewed_endpoint_contacts"] = contacts
                record["forbidden_endpoint"] = any(
                    not c["target_index_contact"] for c in contacts
                )
                if row["stage"] == "approach":
                    steps = int(np.ceil(max(abs(data.qpos[qa] - home)) / 0.06)) + 1
                    first = None
                    for i, q in enumerate(
                        np.linspace(home, data.qpos[qa].copy(), steps)
                    ):
                        data.qpos[qa] = q
                        pairs = checked_contacts(model, data, row, side)
                        if pairs:
                            first = {"index": i, "contacts": pairs}
                            break
                    record["sampled_home_edge"] = {
                        "samples": steps,
                        "first_blocked": first,
                    }


def prior_landings(directory, tasks):
    results = {}
    for name, receiver in tasks["receiver_by_instance"].items():
        rel = (
            Path("accepted-carton-landing.json")
            if name == "milk_carton_1"
            else Path("assigned") / (name + ".json")
        )
        if name == "banana_peel_1":
            results[name] = {
                "status": "no validated grasp transform for deformable peel"
            }
            continue
        f = directory / rel
        prev = json.loads(f.read_text())
        if prev["asset"] != name or prev["receiver"] != receiver:
            raise ValueError("PriorReceiverMismatch")
        goals = prev["receiver_goals"]
        results[name] = {
            "scope": prev["scope"],
            "source": str(rel),
            "sha256": digest(f),
            "grasp_id": prev["grasp_id"],
            "candidates": len(goals),
            "fitting": sum(g["fits"] for g in goals),
            "excluded_by_arm_length": sum(
                g.get("outside_link_length_bound", False) for g in goals
            ),
            "remaining_ik_attempts": sum(g["seeds"] for g in goals),
            "ik": prev["found_terminal_ik"],
        }
    return results


def native_supports(model, tasks):
    """Free settling under the original controller and collision masks."""
    data = mj.MjData(model)
    mj.mj_resetDataKeyframe(model, data, model.key("home").id)
    mj.mj_forward(model, data)
    result = {}
    for label in ("initial", "after_1s"):
        result[label] = {}
        for name in tasks["receiver_by_instance"]:
            body = data.body(name)
            pairs = []
            for c in data.contact:
                ids = [model.geom_bodyid[g] if g >= 0 else -1 for g in c.geom]
                touched = [b >= 0 and model.body_rootid[b] == body.id for b in ids]
                if sum(touched) != 1:
                    continue
                pairs.append([model.body(b).name if b >= 0 else "flex" for b in ids])
            result[label][name] = {
                "xyz_world_m": body.xpos.tolist(),
                "rotation_world": body.xmat.reshape(3, 3).tolist(),
                "touching_body_pairs": sorted({tuple(p) for p in pairs}),
            }
        if label == "initial":
            for _ in range(round(1 / model.opt.timestep)):
                mj.mj_step(model, data)
            mj.mj_forward(model, data)
    return result


def audit(root, out, starts, prior=None):
    tasks = competition_tasks(root)
    m = mj.MjModel.from_xml_path(str(root / "generated/scene.xml"))
    d = mj.MjData(m)
    home = m.key("home").id
    source = lineage(root, m, d)
    source["native_passive_support"] = native_supports(m, tasks)
    mj.mj_resetDataKeyframe(m, d, home)
    mj.mj_forward(m, d)
    origin = d.site("table_frame").xpos.copy()
    rows = cases(m, d, tasks)
    for side in ("right", "left"):
        mj.mj_resetDataKeyframe(m, d, home)
        mj.mj_forward(m, d)
        arm = Arm(m, d, side, starts)
        src, axes = frame(d, side + "_sdk_base")
        source[side] = {
            "home_rad": arm.home.tolist(),
            "sdk_base_world_m": src.tolist(),
            "world_R_sdk": axes.tolist(),
            "index_tip_tcp_m": arm.tip.tolist(),
            "home_tcp_R": arm.down.tolist(),
            "j1_j7_upper_m": float(arm.bound),
        }
        for row in rows:
            mj.mj_resetDataKeyframe(m, d, home)
            if "hinge_deg" in row:
                d.qpos[m.joint(row["case"] + "_hinge").qposadr[0]] = np.deg2rad(
                    row["hinge_deg"]
                )
            if "object_translation_m" in row:
                body = m.body(row["case"]).id
                q = m.jnt_qposadr[m.body_jntadr[body]]
                d.qpos[q : q + 3] += row["object_translation_m"]
            target = np.array(row["target_world_m"])
            row["target_table_m"] = (target - origin).tolist()
            row[side] = {
                "target_sdk_m": (axes.T @ (target - src)).tolist(),
                "constrained": arm.solve(target, True),
                "free": arm.solve(target, False),
            }
        print(side, len(rows), flush=True)
    replay_endpoints(root / "generated/scene.xml", rows)
    if prior:
        landings = prior_landings(prior, tasks)
        for row in rows:
            if row["stage"] == "held_above_receiver":
                row["prior_right_held_inside_receiver"] = landings[row["case"]]
    out.mkdir(parents=True, exist_ok=True)
    for name in sorted({r["case"] for r in rows}):
        payload = {
            "case": name,
            "rule_status": tasks["rule_status"],
            "scene_sha256": tasks["scene_sha256"],
            "units": "metres and radians unless key ends in deg",
            "frames": "C1 world, C1 tabletop origin, arm-local SDK base. Tool point is an open index mesh vertex.",
            "planning": "bounded endpoint IK; contacts from separate checked model; straight edges sampled for approach only",
            "physical": "no dynamics, grasp, release, coverage, hardware or installation certification",
            "unknowns": [
                "measured hand adapter",
                "measured base-to-table installation",
                "object grasp mechanics",
                "continuous collision-free trajectory",
                "held cloth/peel deformation",
            ],
            "stages": [r for r in rows if r["case"] == name],
        }
        (out / (name + ".json")).write_text(json.dumps(payload, indent=2))
    (out / "lineage.json").write_text(
        json.dumps(
            dict(
                **source,
                task_binding=tasks,
                starts=starts,
                worker_c_head=subprocess.check_output(
                    ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
                ).strip(),
                robot_config_sha256=digest(
                    root / "config/simulation/robot/wy_dual_arm.json"
                ),
                fk_sample_sha256=digest(
                    root / "config/simulation/robot/fk_samples.json"
                ),
                dimensions_source={
                    "confirmed_design": "0.30 m behind front edge; 0.30 m between URDF bases",
                    "assumed": "base 0.30 m above tabletop; x centre 0.60 m; O6 adaptor and channel mapping",
                    "historical": "the 0.48 m tweezers height and .09 m SDK displacement precede C1",
                    "fit": "CAD to stationary SDK TCP; test rows overlap calibration acquisition, not independent seat installation",
                },
                table_origin_world_m=origin.tolist(),
                mujoco=mj.__version__,
                units="metres, radians; angles with deg suffix in degrees",
                physical="no dynamics or hardware; native home with open fingers; position endpoints",
                collision="original scene contact masks; then reviewed split arm, palm and robot/robot collision model on each IK witness",
                held="conditional object translated with its initial orientation and tool at home orientation; grasp, transport, release unverified",
                free="point-only relaxation; held transform and orientation discarded",
                uncertainty="height, centre x and O6 adapter assumptions; native asymmetric collision groups",
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("worker_c", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--starts", type=int, default=4)
    parser.add_argument("--prior-r6", type=Path)
    args = parser.parse_args()
    audit(args.worker_c, args.output, args.starts, args.prior_r6)
