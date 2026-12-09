"""Source meshes, passive fixtures and Oracle tabletop workspaces for MuJoCo."""
from dataclasses import dataclass
from hashlib import sha256
from importlib.metadata import version
from io import BytesIO
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from .grasp_scene import GraspScene, numbers, wxyz
from .scene import Box


def mesh_bytes(vertices, faces):
    vert = "".join("v %.9g %.9g %.9g\n" % tuple(v) for v in vertices)
    faces = "".join("f %d %d %d\n" % tuple(f+1) for f in faces)
    return (vert+faces).encode()


@dataclass(frozen=True)
class PreparedScan:
    asset: object
    meshes: tuple[tuple[str, bytes], ...]
    metadata: dict


@dataclass(frozen=True)
class Placement:
    scan: PreparedScan
    xyz: tuple[float, float, float]
    xyzw: tuple[float, float, float, float] = (0., 0., 0., 1.)
    mass_kg: float | None = None
    friction: float | None = None


@dataclass(frozen=True)
class TableWorkspace:
    height_m: float = .06
    half_size_m: tuple[float, float] = (.42, .35)
    extras: tuple[Placement, ...] = ()
    obstacles: tuple[Box, ...] = ()
    camera_xyz: tuple[float, float, float] = (.56, -.65, .45)

    @staticmethod
    def bin_walls(x, y, floor, half_x=.10, half_y=.09, height=.055):
        wall = .005
        return tuple(Box(f"bin_{i}", (x+dx, y+dy, floor+height/2),
                         (sx, sy, height/2))
                     for i, (dx, dy, sx, sy) in enumerate((
                         (-half_x, 0., wall, half_y), (half_x, 0., wall, half_y),
                         (0., -half_y, half_x, wall), (0., half_y, half_x, wall))))

    def xml(self):
        if not np.isfinite((self.height_m, *self.half_size_m)).all() or min(self.half_size_m) <= 0:
            raise ValueError("invalid table dimensions")
        root = ET.Element("mujoco")
        ET.SubElement(root, "asset")
        world = ET.SubElement(root, "worldbody")
        ET.SubElement(world, "geom", name="table", type="box", friction=".9 .005 .0001",
                      size=numbers((*self.half_size_m, .018)), pos=numbers((0, 0, self.height_m-.018)),
                      rgba=".55 .53 .48 1")
        camera = np.asarray(self.camera_xyz, dtype=float)
        forward = camera-np.array([0., 0., self.height_m+.055])
        forward /= np.linalg.norm(forward)
        right = np.cross([0., 0., 1.], forward)
        right /= np.linalg.norm(right)
        up = np.cross(forward, right)
        ET.SubElement(world, "camera", name="oracle_rgbd", pos=numbers(camera),
                      xyaxes=numbers((*right, *up)), fovy="39")
        ET.SubElement(world, "light", name="scene_light", pos=".3 -.25 .8", dir="-.3 .25 -1")
        return root

    def grasp(self, primary):
        root = self.xml()
        regions, files = add_scan(root, primary, "tool")
        for i, item in enumerate(self.extras):
            _, extra = add_scan(root, item, f"extra{i}")
            files.extend(extra)
        scene = GraspScene(ET.tostring(root, encoding="unicode"), regions,
                           primary.friction or primary.scan.asset.physical["friction"],
                           self.obstacles, assets=tuple(files))
        return scene


def preparation_inputs(asset):
    return dict(scan_sha256=asset.acquisition["members"]["scan.obj"]["sha256"],
                metres_per_unit=asset.geometry["metres_per_unit"],
                asset_from_source=asset.geometry.get("asset_from_source", np.eye(3).tolist()),
                simplify_faces=5200, coacd_threshold=asset.geometry["coacd_threshold"],
                preprocess_resolution=45, coacd_resolution=1600,
                mcts_nodes=16, mcts_iterations=32, mcts_max_depth=3, seed=0,
                packages={name: version(name) for name in ("coacd", "trimesh", "fast-simplification", "numpy")})


def prepare_scan(registry, asset_id):
    """Convert validated YCB metres to a centered frame and compute convex pieces."""
    import coacd
    import trimesh

    asset = registry.entries[asset_id]
    source = registry.fetch(asset_id)["scan.obj"]
    inputs = preparation_inputs(asset)
    mesh = trimesh.load_mesh(BytesIO(source.read_bytes()), file_type="obj", skip_materials=True, process=False)
    vertices = np.asarray(mesh.vertices, dtype=float)*asset.geometry["metres_per_unit"]
    if not np.isfinite(vertices).all() or len(mesh.faces) < 12:
        raise ValueError("invalid visual mesh")
    rotation = np.asarray(asset.geometry.get("asset_from_source", np.eye(3)), dtype=float)
    if not np.allclose(rotation.T@rotation, np.eye(3)) or not np.isclose(np.linalg.det(rotation), 1.):
        raise ValueError("invalid source frame rotation")
    vertices = vertices @ rotation.T
    low, high = vertices.min(0), vertices.max(0)
    origin = (low+high)/2
    origin[2] = low[2]
    vertices -= origin
    source_mesh = trimesh.Trimesh(vertices=vertices, faces=mesh.faces, process=True)
    reduced = source_mesh.simplify_quadric_decimation(face_count=5200)
    coacd.set_log_level("warn")
    pieces = coacd.run_coacd(coacd.Mesh(reduced.vertices, reduced.faces),
                             threshold=asset.geometry["coacd_threshold"], preprocess_mode="on",
                             preprocess_resolution=45, resolution=1600,
                             mcts_nodes=16, mcts_iterations=32, mcts_max_depth=3, seed=0)
    meshes = [("visual.obj", mesh_bytes(source_mesh.vertices, source_mesh.faces))]
    for index, (verts, faces) in enumerate(pieces):
        if len(verts) >= 4 and len(faces) >= 4:
            meshes.append((f"hull_{index:02}.obj", mesh_bytes(verts, faces)))
    if len(meshes) < 2:
        raise ValueError("CoACD returned no collision pieces")
    return PreparedScan(asset, tuple(meshes), dict(preparation=inputs, dimensions_m=(high-low).tolist(),
                        source_origin_m=origin.tolist(), source_triangles=len(mesh.faces),
                        collision_input_triangles=len(reduced.faces), collision_parts=len(meshes)-1,
                        sha256={name: sha256(raw).hexdigest() for name, raw in meshes}))


def add_scan(root, placement, prefix):
    scan = placement.scan
    quat = np.asarray(placement.xyzw, dtype=float)
    position = np.asarray(placement.xyz, dtype=float)
    friction = scan.asset.physical["friction"] if placement.friction is None else placement.friction
    mass = scan.asset.physical["mass_kg"] if placement.mass_kg is None else placement.mass_kg
    if (quat.shape != (4,) or not np.isclose(np.linalg.norm(quat), 1.) or position.shape != (3,)
            or not np.isfinite([*position, mass, friction]).all() or min(mass, friction) <= 0):
        raise ValueError("invalid placement or physical parameters")
    body = ET.SubElement(root.find("worldbody"), "body", name=prefix,
                         pos=numbers(position), quat=numbers(wxyz(quat)))
    ET.SubElement(body, "freejoint", name=f"{prefix}_free")
    files, names = [], []
    for basename, data in scan.meshes:
        name = prefix+"_"+Path(basename).stem
        filename = name+".obj"
        ET.SubElement(root.find("asset"), "mesh", name=name, file=filename)
        files.append((filename, data))
        if basename == "visual.obj":
            ET.SubElement(body, "geom", name=name, type="mesh", mesh=name, group="1",
                          conaffinity="0", contype="0", mass="0", rgba=numbers(scan.asset.geometry["rgba"]))
        else:
            names.append(name)
            ET.SubElement(body, "geom", name=name, type="mesh", mesh=name, group="3",
                          mass=str(mass/scan.metadata["collision_parts"]), rgba="0 .7 .9 1",
                          priority="1", condim="4", friction=f"{friction} .005 .0001", solref=".004 1")
    return tuple(names), files


def load_articulated(registry, asset_id):
    """RoboCasa MJCF using original colliders and joints with passive actuators."""
    asset = registry.entries[asset_id]
    files = registry.fetch(asset_id)
    xml = ET.parse(files["model.xml"]).getroot()
    if xml.find("actuator") is not None:
        xml.remove(xml.find("actuator"))
    for element in xml.iter():
        filename = element.get("file")
        if filename:
            key = Path(filename).name
            if key not in files:
                raise ValueError(f"unregistered MJCF dependency {filename}")
            element.set("file", key)
    xml.find("option").set("timestep", ".001")
    return asset, xml, {name: path.read_bytes() for name, path in files.items() if name != "model.xml"}


def articulated_workspace(registry, asset_id, table=TableWorkspace()):
    asset, source, assets = load_articulated(registry, asset_id)
    root = table.xml()
    root.find("asset").extend(source.find("asset"))
    obj = source.find(".//body[@name='object']")
    moving = obj.find(f"body[@name='{asset.regions['moving_body']}']")
    moving.set("name", "tool")
    handle = moving.find(f"geom[@name='{asset.regions['grasp'][0]}']")
    point = np.fromstring(handle.get("pos"), sep=" ")
    obj.set("pos", numbers((-point[0], -point[1], table.height_m+.177)))
    for i, geom in enumerate(obj.iter("geom")):
        role = geom.attrib.pop("class", "")
        if "name" not in geom.attrib:
            geom.set("name", f"fixture_geom_{i:02}")
        if role in ("visual", "spawn", "region"):
            geom.attrib.update(contype="0", conaffinity="0", mass="0")
            if role != "visual":
                geom.set("rgba", "0 0 0 0")
            geom.set("group", "1" if role == "visual" else "4")
        elif role == "collision":
            geom.set("group", "3")
    root.find("worldbody").append(obj)
    return GraspScene(ET.tostring(root, encoding="unicode"), tuple(asset.regions["grasp"]),
                      asset.physical["friction"], table.obstacles, assets=tuple(assets.items()),
                      target_joint=asset.regions["joint"], screen_load_kg=asset.physical["screen_load_kg"])
