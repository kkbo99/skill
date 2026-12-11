"""Audit the C1 home wrist and thumb using the original collision surface triangles."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path

import trimesh
import numpy as np
from dexdemo.planning.wa37_pickplace import CompetitionRig, dish_asset
from dexdemo.simulation.o6_grasp import O6Grasp
from scripts.p4a2_arm.witness import surface_crossing


def measure():
    root = Path(os.environ["DEXDEMO_WORKER_C_ROOT"])
    rig = CompetitionRig(dish_asset("cup_1", "wall"), "storage_box_blue", O6Grasp())
    d = rig.data
    surfaces = []
    hashes = []
    for name, path in (
        ("right_joint7_Link", "7NNaxis_arm/meshes/joint7_Link.STL"),
        ("right_thumb_metacarpals", "o6/meshes/collision/rh_thumb_metacarpals_col.obj"),
    ):
        file = root / "assets/robot" / path
        mesh = trimesh.load(file, force="mesh", process=False)
        pose = d.body(name)
        surfaces.append(mesh.triangles @ pose.xmat.reshape(3, 3).T + pose.xpos)
        hashes.append(sha256(file.read_bytes()).hexdigest())

    # Signed solid angle detects containment even when the surfaces do not cross.
    def winding(triangles, point):
        v = triangles - point
        a, b, c = v[:, 0], v[:, 1], v[:, 2]
        la, lb, lc = np.linalg.norm(v, axis=2).T
        dot = lambda x, y: np.einsum("ij,ij->i", x, y)
        return float(
            np.arctan2(
                dot(a, np.cross(b, c)),
                la * lb * lc + dot(a, b) * lc + dot(b, c) * la + dot(c, a) * lb,
            ).sum()
            / (2 * np.pi)
        )

    thumb_pts = surfaces[1].reshape(-1, 3)[::64]
    values = [winding(surfaces[0], p) for p in thumb_pts]
    contacts = [
        dict(
            pair=[rig.model.geom(int(g)).name for g in c.geom], distance_m=float(c.dist)
        )
        for c in d.contact
        if rig.robot.intersection(c.geom) and c.dist < -1e-5
    ]
    return dict(
        scene=sha256((root / "generated/scene.xml").read_bytes()).hexdigest(),
        meshes=hashes,
        home_contacts=contacts,
        winding_range=[min(values), max(values)],
        sampled_thumb_points=len(values),
        wrist_edge_witness=surface_crossing(*surfaces),
        thumb_edge_witness=surface_crossing(*reversed(surfaces)),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.parse_args().output.write_text(json.dumps(measure(), indent=2))
