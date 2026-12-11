"""Find one strict edge/triangle crossing in original STL surface data."""
import json
import mujoco as mj
import numpy as np
from .geometry import build, triangles


def crossing(q):
    m = build()
    d = mj.MjData(m)
    d.qpos[:7] = q
    mj.mj_forward(m, d)

    def world(name):
        b = d.body(name)
        return triangles(name) @ b.xmat.reshape(3, 3).T + b.xpos

    a, b = world("joint5_Link"), world("joint7_Link")
    witness = surface_crossing(a,b)
    if witness is not None:
        witness.update(q_rad=q,j5_face=witness.pop("face_a"),j7_face=witness.pop("face_b"))
    return witness


def surface_crossing(a,b):
    """Return one strict edge/triangle crossing of two surfaces in a common frame."""
    lo, hi = b.min(1), b.max(1)
    possible = np.flatnonzero(((a.min(1) <= hi.max(0)) & (a.max(1) >= lo.min(0))).all(1))
    for i in possible:
        js = np.flatnonzero(((a[i].min(0) <= hi) & (a[i].max(0) >= lo)).all(1))
        if not len(js):
            continue
        for k in range(3):
            p, r = a[i, k], a[i, (k+1) % 3]
            # p + t(r-p) = b0 + u(b1-b0) + v(b2-b0)
            origins = b[js, 0]
            mat = np.stack((np.broadcast_to(r-p, origins.shape), origins-b[js, 1],
                            origins-b[js, 2]), axis=2)
            valid = np.abs(np.linalg.det(mat)) > 1e-14
            if not valid.any():
                continue
            sol = np.linalg.solve(mat[valid], (origins[valid]-p)[..., None])[..., 0]
            for j, (t, u, v) in zip(js[valid], sol):
                if min(t, 1-t, u, v, 1-u-v) > 1e-5:
                    return dict(face_a=int(i), edge=k, face_b=int(j),
                                t=t, u=u, v=v, xyz_m=(p+t*(r-p)).tolist(),
                                residual_m=float(np.linalg.norm(p+t*(r-p) -
                                    np.array([1-u-v, u, v]) @ b[j])))
    return None


if __name__ == "__main__":
    print(json.dumps(crossing([0.]*5+[1.047, -1.256]), indent=2))
