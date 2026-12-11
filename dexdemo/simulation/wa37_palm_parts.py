"""Conservative surface partitions for the right C1 palm / thumb CMC pair."""
from functools import lru_cache
from hashlib import sha256
from xml.etree import ElementTree as ET

import numpy as np
from scipy.spatial import ConvexHull
import trimesh

from .o6 import ROOT


@lru_cache(maxsize=1)
def palm_hulls(path, checksum):
    if sha256(path.read_bytes()).hexdigest() != checksum:
        raise ValueError("UnverifiedPalmSurface")
    mesh = trimesh.load(path, force="mesh", process=False)
    # Refine at the thumb socket, in palm-local metres. Every cut retains both
    # sides and clips all crossing triangles. Unrefined regions also get hulls.
    landmarks = np.array([[.013, .025, .037], [.013, .020, .037],
                          [.011, .016, .039], [.014, .010, .025]])
    pending = [(mesh.vertices, mesh.faces, landmarks, 0)]
    hulls = []
    while pending:
        vertices, faces, points, depth = pending.pop()
        cloud = np.unique(vertices[np.unique(faces)], axis=0)
        if depth < 12 and len(points):
            axis = int(np.argmax(np.ptp(cloud, axis=0)))
            origin = (cloud.min(0) + cloud.max(0)) / 2
            normal = np.eye(3)[axis]
            for sign in [-1, 1]:
                verts, tris, _ = trimesh.intersections.slice_faces_plane(
                    vertices, faces, sign * normal, origin)
                if len(tris):
                    selected = sign * (points[:, axis] - origin[axis]) >= 0
                    pending.append((verts, tris, points[selected], depth + 1))
        else:
            hulls.append(cloud[ConvexHull(cloud).vertices])
    return hulls


def refine_right_palm(xml, meshdir):
    meshes = xml.find("asset")
    palm = xml.find(".//body[@name='right_hand_base_link']")
    thumb = xml.find(".//body[@name='right_thumb_metacarpals']")
    palm_self = palm.find("geom[@mesh='wy_r_hand_base_col_hull'][@contype='32']")
    thumb_self = thumb.find("geom[@mesh='wy_r_thumb_metacarpals_col_hull'][@contype='32']")
    palm_self.set("contype", "64")
    thumb_self.set("contype", "128")
    thumb_self.set("conaffinity", "288")  # common self layer 32 and detailed palm 256
    # Original hulls continue to check all other robot links. C1 environment
    # geoms keep their original materials, shapes and collision masks.
    visual = meshes.find("mesh[@name='wy_r_hand_base_vis']")
    path = (meshdir / visual.attrib["file"]).resolve()
    checksum = sha256((ROOT / "meshes/visual/rh_hand_base_link_vis.obj").read_bytes()).hexdigest()
    for i, vertices in enumerate(palm_hulls(path, checksum)):
        name = f"right_palm_thumb_patch_{i}"
        ET.SubElement(meshes, "mesh", name=name,
                      vertex=" ".join(format(n, ".17g") for n in vertices.ravel()))
        ET.SubElement(palm, "geom", {"class": palm_self.attrib["class"]}, name=name, mesh=name,
                      contype="256", conaffinity="0", mass="0", group="3", rgba="0 0 0 0")


def support_plane_bound(model, data, a, b):
    """Projection of the two complete convex meshes onto candidate unit axes.

    Gilbert iterations only select directions. At every iteration the extremal
    projected vertices provide a lower bound even if the search terminates early.
    """
    clouds = []
    for geom in (a, b):
        mesh = model.geom_dataid[geom]
        start = model.mesh_vertadr[mesh]
        vertices = model.mesh_vert[start:start + model.mesh_vertnum[mesh]]
        clouds.append(vertices @ data.geom_xmat[geom].reshape(3, 3).T + data.geom_xpos[geom])
    first, second = clouds
    v = first.mean(0) - second.mean(0)
    best = -np.inf
    for _ in range(32):
        length = np.linalg.norm(v)
        if length < 1e-10:
            break
        axis = v / length
        point = first[np.argmin(first @ axis)] - second[np.argmax(second @ axis)]
        gap = point @ axis
        best = max(best, gap - 1e-8)
        if best >= .001 or length - gap < 1e-8:
            break
        step = point - v
        v += np.clip(-v @ step / (step @ step), 0, 1) * step
    return best
