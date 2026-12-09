"""Integrate the entire assembly. Only actuator targets are written after t=0."""
import json
import numpy as np
import mujoco as mj
from scripts.p4a3_tool.grasp import ROLES, ramp
from .plan import OUT, SOURCE, X, H, OPEN_DELTA, BASE, P, LO, HI, target, build, solve, pose_error


def command(m, path, i, mode):
    lift = 1-ramp(i, 100, 500)+ramp(i, 1100, 1650)
    u = np.clip(lift*60, 0., 60.)
    k = min(59, int(u))
    arm = path[k]+(path[k+1]-path[k])*(u-k)
    close = 0 if mode == "open" else ramp(i, 550, 1000)
    fingers = H.expand(X[3:]-OPEN_DELTA*(1-close))[m.actuator_trnid[7:, 0]-7]
    fingers[4] += (.665-X[7])*(ramp(i, 4800, 5100)-ramp(i, 5400, 5700))
    return np.r_[arm, fingers], lift*.06


def rollout(m, plan, mode):
    d = mj.MjData(m)
    path = np.array(plan["path"])
    d.qpos[:7] = path[-1]
    d.qpos[7:18] = H.expand(X[3:]-OPEN_DELTA)
    d.ctrl[:], height = command(m, path, 0, mode)
    for i in range(6201):
        mj.mj_forward(m, d)
        if any(w.number for w in d.warning) or not np.isfinite(d.qpos).all():
            raise RuntimeError(f"unstable dynamics at {i}")
        yield i, d, height
        if i < 6200:
            d.ctrl[:], height = command(m, path, i, mode)
            mj.mj_step(m, d)


def record(m, plan, name, mode):
    palm, tool = m.body("rh_hand_base_link").id, m.body("tool").id
    gids = np.array([m.geom(n).id for n in ROLES])
    grip, pad = m.geom("grip").id, m.geom("left_pad").id
    ring, thumb = m.body("rh_ring_distal").id, m.body("rh_thumb_distal").id
    robot = {i for i in range(m.nbody) if m.body(i).name.startswith(("joint","rh_","base_link","arm_spacer"))}
    rows, contacts, qs, us, velocities = [], [], [], [], []
    for i, d, height in rollout(m, plan, mode):
        r = d.xmat[palm].reshape(3, 3)
        xyz = d.xpos[tool]
        rt = d.xmat[tool].reshape(3, 3)
        rel, orient = r.T@(xyz-d.xpos[palm]), r.T@rt
        if i == 0:
            z = []
            for g in np.flatnonzero(m.geom_contype):
                if not m.body(m.geom_bodyid[g]).name.startswith("rh_"):
                    continue
                mesh = m.geom_dataid[g]
                a = m.mesh_vertadr[mesh]
                v = m.mesh_vert[a:a+m.mesh_vertnum[mesh]]
                z.append(min(v@d.geom_xmat[g, 6:])+d.geom_xpos[g, 2])
            initial = 1000*(min(z)-max(d.geom_xpos[gids, 2]+m.geom_size[gids, 2]))
        if i == 1100:
            anchor, basis = rel.copy(), orient.copy()
        slip = 1000*np.linalg.norm(rel-anchor) if i >= 1100 else 0.
        ang = np.degrees(np.arccos(np.clip((np.trace(basis.T@orient)-1)/2, -1, 1))) if i >= 1100 else 0.
        bottom = 1000*(min(d.geom_xpos[gids, 2]-(abs(d.geom_xmat[gids, 6:])*m.geom_size[gids]).sum(1))-P["stand_height_m"])
        gap = 1000*((d.site("left_inner").xpos-d.site("right_inner").xpos)@rt[:, 1])
        links = set()
        force = support = illegal = tip = press = depth = 0.
        for k, c in enumerate(d.contact):
            a, b = c.geom
            u, v = m.geom_bodyid[c.geom]
            wrench = np.zeros(6)
            mj.mj_contactForce(m, d, k, wrench)
            f = wrench[0]
            depth = max(depth, -1000*c.dist)
            contacts.append([i, a, b, u, v, *c.pos, *c.frame[:3], f, c.dist])
            if f <= 1e-6:
                continue
            if u in robot or v in robot:
                body, other = (u, b) if u in robot else (v, a)
                if not m.body(body).name.startswith("rh_") or other not in gids:
                    illegal += f
                    continue
                force += f
                if other == grip and f > .001:
                    links.add(body)
                if other == pad and body == ring:
                    press += f
                if ROLES[m.geom(other).name] == "work":
                    tip += f
            elif (a in gids) != (b in gids):
                support += f
        err = pose_error(d, palm, target(height))
        hq = d.qpos[7:18]
        coupling = max(abs(hq[H.passive]-hq[H.parents]*H.ratios))
        rows.append([d.time, bottom, slip, ang, gap, len(links), int(thumb in links), force,
                     support, illegal, press, tip, depth, coupling, *d.xpos[palm],
                     1000*np.linalg.norm(err[:3]), np.linalg.norm(err[3:]), *rel, *orient.ravel()])
        qs.append(d.qpos.copy())
        velocities.append(d.qvel.copy())
        us.append(d.ctrl.copy())
    a, q = np.array(rows), np.array(qs)
    np.savez_compressed(OUT/f"{name}.npz", states=a, qpos=q, qvel=velocities,
                        ctrl=us, contacts=contacts, bodies=[m.body(i).name for i in range(m.nbody)],
                        geoms=[m.geom(i).name for i in range(m.ngeom)])
    hold, cycle = a[1700:4701], a[4800:]
    result = dict(name=name, mode=mode, kp=m.actuator_gainprm[0, 0], kv=-m.actuator_biasprm[0, 2],
                  initial_separation_mm=initial, early_N=max(a[:551, 7]), forbidden_N=max(a[:, 9]),
                  tip_N=max(a[:, 11]), max_depth_mm=max(a[:, 12]), max_coupling_rad=max(a[:, 13]),
                  lift_support_N=a[1100, 8], lift_links=a[1100, 5], hold_links=min(hold[:, 5]),
                  hold_thumb=min(hold[:, 6]), hold_height_mm=min(hold[:, 1]), hold_support_N=max(hold[:, 8]),
                  hold_slip_mm=max(hold[:, 2]), max_slip_mm=max(a[:, 2]), max_angle_deg=max(a[:, 3]),
                  max_tracking_mm=max(a[:, 17]), max_tracking_rad=max(a[:, 18]),
                  palm_rise_mm=1000*(a[1700, 16]-a[1100, 16]), min_lift_links=min(a[1100:, 5]),
                  cycle_height_mm=min(cycle[:, 1]), cycle_support_N=max(cycle[:, 8]),
                  ring_pad_N=max(cycle[:, 10]), gap_mm=[cycle[0, 4], min(cycle[:, 4]), cycle[-1, 4]],
                  joint_margin_rad=min(np.min(q[:, :7]-LO), np.min(HI-q[:, :7])))
    print(json.dumps(result), flush=True)
    return result


if __name__ == "__main__":
    m = build()
    plan = solve(m)
    (OUT/"plan.json").write_text(json.dumps(dict(**plan, source=str(SOURCE/"search.json"),
        rank=4, x=X.tolist(), base_m=BASE, palm_at_grasp=target(0).tolist()), indent=2))
    results = []
    for name, kp, kv in [("baseline", 150, 15), ("stiff", 2000, 60),
                         ("a2000_150", 2000, 150), ("a150_45", 150, 45),
                         ("a600_60", 600, 60), ("a4000_180", 4000, 180),
                         ("open", 4000, 180)]:
        m.actuator_gainprm[:7, 0] = kp
        m.actuator_biasprm[:7, 1:3] = [-kp, -kv]
        results.append(record(m, plan, name, "open" if name == "open" else "normal"))
    (OUT/"results.json").write_text(json.dumps(results, indent=2))
