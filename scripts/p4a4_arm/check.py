"""Separate acceptance check. Reconstruct poses and active contact pairs from raw logs."""
import json
import numpy as np
import mujoco as mj
from .run import build, OUT, ROLES, LO, HI, P, X, SOURCE


def check(m, name):
    with np.load(OUT/f"{name}.npz") as data:
        a, q, u, c, bodies, geoms = [data[k] for k in ("states", "qpos", "ctrl", "contacts", "bodies", "geoms")]
    assert q.shape == (6201, 27) and u.shape == (6201, 13)
    assert all(np.isfinite(arr).all() for arr in (q, a, u, c))
    np.testing.assert_allclose(a[:, 0], np.arange(6201)*.001, atol=1e-10)
    assert (q[:, :7] >= LO).all() and (q[:, :7] <= HI).all()
    assert (u[:, :7] >= LO).all() and (u[:, :7] <= HI).all()
    links, support, pairs, illegal = [set() for _ in a], np.zeros(len(a)), set(), []
    for row in c[c[:, 11] > 1e-6]:
        i, g, h, b, j = map(int, row[:5])
        if bodies[j].startswith(("rh_", "base_link","arm_spacer", "joint")):
            b, j, g, h = j, b, h, g
        if bodies[b].startswith(("rh_", "base_link","arm_spacer", "joint")):
            key = str(bodies[b]), str(geoms[h])
            pairs.add(key)
            if not bodies[b].startswith("rh_") or geoms[h] not in ROLES or ROLES[geoms[h]] == "work":
                illegal.append(i)
            if geoms[h] == "grip" and row[11] > .001:
                links[i].add(b)
        elif bodies[b] in ("stand", "world") or bodies[j] in ("stand", "world"):
            support[i] += row[11]
    np.testing.assert_allclose(support, a[:, 8])
    np.testing.assert_array_equal([len(l) for l in links], a[:, 5])
    d = mj.MjData(m)
    gids = [m.geom(n).id for n in ROLES]
    relative, bottom = [], []
    for row in q:
        d.qpos[:] = row
        mj.mj_fwdPosition(m, d)
        p = d.body("rh_hand_base_link")
        relative.append(p.xmat.reshape(3, 3).T@(row[18:21]-p.xpos))
        bottom.append(min(d.geom_xpos[gids, 2]-(abs(d.geom_xmat[gids, 6:])*m.geom_size[gids]).sum(1)))
    slip = np.linalg.norm(np.array(relative)-relative[1100], axis=1)*1000
    np.testing.assert_allclose(slip[1100:], a[1100:, 2], atol=1e-8)
    np.testing.assert_allclose((np.array(bottom)-P["stand_height_m"])*1000, a[:, 1], atol=1e-8)
    valid_pairs = {("rh_"+f+"_distal", "grip") for f in ("thumb", "index", "middle")}
    valid_pairs.add(("rh_ring_distal", "left_pad"))
    checks = dict(separation=not a[:551, 7].any() and support[500] > 0,
                  forbidden=not illegal, allowed_pairs=pairs == valid_pairs,
                  lift=min(a[1100:, 5]) >= 2 and a[1700, 16]-a[1100, 16] >= .02,
                  support=support[1100] > 0 and not support[1700:].any(),
                  height=min(a[1700:, 1]) >= 20, slip=max(slip[1100:]) <= 5,
                  depth=-min(c[:, 12])*1000 <= 2, coupling=max(a[:, 13]) <= .02,
                  press=max(a[4800:, 10]) > 0 and min(a[:, 4]) >= 0 and
                        min(a[4800:, 4]) < a[4800, 4]-1 and abs(a[-1, 4]-a[4800, 4]) < .5)
    passed = all(checks.values())
    return dict(name=name, passed=passed, failed=[k for k, v in checks.items() if not v],
                pairs=sorted(pairs), last_support_ms=int(np.flatnonzero(support)[-1]),
                first_load_ms=int(np.flatnonzero(a[:, 7])[0]) if a[:, 7].any() else None)


if __name__ == "__main__":
    m = build()
    assert m.neq == 5 and all(m.eq_type == mj.mjtEq.mjEQ_JOINT)
    assert m.joint("tool_free").type[0] == mj.mjtJoint.mjJNT_FREE
    assert m.body_gravcomp[m.body("tool").id] == 0 and np.all(m.actuator_trnid[:, 0] < 18)
    np.testing.assert_allclose(m.opt.gravity, [0, 0, -9.81])
    np.testing.assert_array_equal(X, json.loads((SOURCE/"results.json").read_text())[0]["x"])
    rows = [check(m, row["name"]) for row in json.loads((OUT/"results.json").read_text())]
    print(json.dumps(rows, indent=2))
    assert {r["name"] for r in rows if r["passed"]} == {"a4000_180"}
