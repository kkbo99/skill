"""Independent pad-load and support checks, no hardware or hand model."""
import hashlib
import json
import math
from pathlib import Path

import mujoco as mj
import numpy as np

from dexdemo.simulation.tweezers import load, scene

OUT = Path("docs/evidence/p4a2_d")


def trial(name, changes, *, air=False, offset=0., force=.15, dt=.0005):
    p = dict(load(), **changes)
    xml = scene(p)
    m = mj.MjModel.from_xml_string(xml)
    assert m.nu == m.neq == 0
    m.opt.timestep = dt
    if air:
        m.opt.gravity[:] = 0
    d = mj.MjData(m)
    d.joint("tool_free").qpos[1] += offset
    mj.mj_forward(m, d)
    pads = [(m.geom(side + "_pad").id, m.body(side).id, sign)
            for side, sign in (("left", -1), ("right", 1))]
    row = dict(name=name, changes=changes, air=air, offset_m=offset, force_N=force,
               dt_s=dt, source_xml_sha256=hashlib.sha256(xml.encode()).hexdigest(),
               initial_contacts=d.ncon, failures=[])
    for stage, duration, load_n in (("rest", .3, 0), ("early", .025, force),
                                    ("loaded", .475, force), ("released", .5, 0)):
        for _ in range(round(duration / dt)):
            d.qfrc_applied[:] = 0
            if load_n:
                mj.mj_kinematics(m, d)
                mj.mj_comPos(m, d)
                for geom, body, sign in pads:
                    direction = d.body("tool").xmat.reshape(3, 3)[:, 1]
                    point = d.xpos[body] + d.xmat[body].reshape(3, 3) @ m.geom_pos[geom]
                    mj.mj_applyFT(m, d, sign * load_n * direction, np.zeros(3), point, body,
                                  d.qfrc_applied)
            mj.mj_step(m, d)
        mj.mj_forward(m, d)
        delta = d.site("left_inner").xpos - d.site("right_inner").xpos
        gap = float(delta @ d.body("tool").xmat.reshape(3, 3)[:, 1])
        normal = {"rear": 0., "front": 0.}
        pairs = set()
        for i, c in enumerate(d.contact):
            wrench = np.zeros(6)
            mj.mj_contactForce(m, d, i, wrench)
            names = [m.geom(int(g)).name or "ground" for g in c.geom]
            if wrench[0] > 1e-8:
                pairs.add("/".join(sorted(names)))
                for rail in normal.keys() & set(names):
                    normal[rail] += float(wrench[0])
        row[stage] = dict(gap_mm=1000 * gap, rail_normal_N=normal, pairs=sorted(pairs))
        if not air and not all(normal.values()):
            row["failures"].append(stage + "_support_loss")
        if gap < 0:
            row["failures"].append(stage + "_negative_gap")
        if not np.isfinite(d.qpos).all() or any(w.number for w in d.warning):
            raise RuntimeError(name + " unstable")
    if air:
        span = p["length_m"] - p["grip_m"]
        coefficient = force * (span - p["tip_m"]) / (2 * p["stiffness_Nm_rad"])
        angle = 0.
        for _ in range(10):
            angle = coefficient * math.cos(angle)
        predicted = p["gap_m"] + p["blade_m"] * (1 - math.cos(angle)) - 2 * span * math.sin(angle)
        row["analytic_error_mm"] = row["loaded"]["gap_mm"] - 1000 * predicted
    return row


def main():
    rows = [trial("baseline", {}), trial("half_step", {}, dt=.00025),
            trial("off_rail", {}, offset=.035), trial("overload", {}, force=.5)]
    for key, values in dict(mass_kg=[.012, .024], length_m=[.105, .135],
                            gap_m=[.008, .016], stiffness_Nm_rad=[.12, .24],
                            damping_Nms_rad=[.0015, .006], friction=[.1, .85],
                            stand_friction=[.1, .85]).items():
        rows.extend(trial(f"{key}_{v}", {key: v}) for v in values)
    rows.extend(trial(f"air_{k}", {"stiffness_Nm_rad": k}, air=True) for k in (.12, .16, .24))
    report = dict(mujoco=mj.__version__, status="simulation_hypothesis", measurements={},
                  defaults=load(), rows=rows)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "sweep.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    for r in rows:
        print(r["name"], *(round(r[s]["gap_mm"], 5) for s in ("early", "loaded", "released")),
              r["failures"], r.get("analytic_error_mm", ""))
    assert not rows[0]["failures"] and all(r["initial_contacts"] == 0 for r in rows)
    assert abs(sum(rows[0]["rest"]["rail_normal_N"].values()) - .018 * 9.81) < 1e-5
    assert abs(rows[0]["loaded"]["gap_mm"] - rows[1]["loaded"]["gap_mm"]) < .05
    assert "rest_support_loss" in rows[2]["failures"]
    assert "left_tip/right_tip" in rows[3]["loaded"]["pairs"]
    assert all(abs(r["analytic_error_mm"]) < .001 and not r["loaded"]["pairs"]
               for r in rows if r["air"])


if __name__ == "__main__":
    main()
