"""Where a D1 base stands, and what it would overlap."""
import sys
import numpy as np
from dexdemo.simulation.d1_dual import SIDES, dual_model, home

v = list(map(float, sys.argv[1:]))
m = dual_model(tuple(v[:2]), tuple(v[2:]))
d = home(m)


def box(g):
    a, R = m.geom_aabb[g], d.geom_xmat[g].reshape(3, 3)
    c, h = d.geom_xpos[g] + R @ a[:3], abs(R) @ a[3:]
    return c - h, c + h


fixed = [g for g in range(m.ngeom) if m.geom(g).name.endswith(tuple(f"{n}_col" for n in ("link_base", "link_0", "stick", "link_head_base", "link_head_yaw", "link_head_pitch", "435"))) and m.geom(g).name.startswith(SIDES)]
for g in fixed:
    lo, hi = box(g)
    hits = []
    for o in range(m.ngeom):
        if m.geom(o).name.startswith(SIDES) or not (m.geom_contype[o] | m.geom_conaffinity[o]) or m.body(m.geom_bodyid[o]).name.startswith(SIDES):
            continue
        l, h = box(o)
        if np.all(lo < h - 1e-3) and np.all(l < hi - 1e-3):
            hits.append(m.geom(o).name or m.body(m.geom_bodyid[o]).name)
    print(m.geom(g).name, lo.round(3), hi.round(3), "overlaps(box)", [h for h in hits if h != "floor"])
