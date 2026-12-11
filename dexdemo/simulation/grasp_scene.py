"""Oracle geometry for offline O6 grasp trials, in metres, kg and world xyzw."""
from dataclasses import dataclass
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from .o6 import ROOT
from .scene import Box, numbers
from .tweezers import load, scene as tweezer_fixture


PALM = "rh_hand_base_link"
APPROACH = .105
LIFT = .065


def wxyz(xyzw):
    return np.roll(xyzw, 1)


@dataclass(frozen=True)
class GraspScene:
    """Trusted fixture construction and named contact policy.

    The object body must have a free joint. All its geoms may contact
    the environment, but hand contacts are restricted to allowed_regions.
    """
    fixture_xml: str
    allowed_regions: tuple[str, ...]
    friction: float
    obstacles: tuple[Box, ...] = ()
    source: str = "oracle_simulation"
    assets: tuple[tuple[str, bytes], ...] = ()
    target_joint: str = "tool_free"
    screen_load_kg: float | None = None
    # Explicit sliding policy for the controlled wrist experiment only.
    support_friction: float | None = None
    independent_friction: bool = False

    def __post_init__(self):
        if (not self.allowed_regions or len(set(self.allowed_regions)) != len(self.allowed_regions)
                or not np.isfinite(self.friction) or self.friction <= 0 or self.source != "oracle_simulation"):
            raise ValueError("invalid oracle scene or contact parameters")
        if self.support_friction is not None and (
                not np.isfinite(self.support_friction) or self.support_friction <= 0
                or (not self.independent_friction and self.support_friction < self.friction)):
            raise ValueError("invalid support friction for the selected contact policy")
        if self.independent_friction and self.support_friction is None:
            raise ValueError("independent contact policy requires support friction")

    @classmethod
    def primitive(cls, shape, size, *, mass, friction, xy=(0., 0.), xyzw=None, obstacles=(), support_height=0.):
        if xyzw is None:
            xyzw = (0., 0., 0., 1.) if shape == "box" else (2**-.5, 0., 0., 2**-.5)
        quat = np.asarray(xyzw, dtype=float)
        count = {"box": 3, "ellipsoid": 3, "capsule": 2, "cylinder": 2, "bottle": 2}.get(shape)
        if (count is None or len(size) != count or len(xy) != 2 or quat.shape != (4,)
                or not np.isfinite([*size, mass, friction, *xy, *quat, support_height]).all()
                or support_height < 0
                or min(*size, mass, friction) <= 0 or not np.isclose(np.linalg.norm(quat), 1, atol=1e-8)):
            raise ValueError("invalid primitive, pose or physical parameters")
        rotation = np.empty(9)
        mj.mju_quat2Mat(rotation, wxyz(quat))
        up = rotation.reshape(3, 3)[2]
        if shape == "box":
            extent = abs(up) @ size
        elif shape == "ellipsoid":
            extent = np.linalg.norm(up*size)
        elif shape == "capsule":
            extent = size[0] + size[1] * abs(up[2])
        else:
            extent = size[0] * np.linalg.norm(up[:2]) + size[1] * abs(up[2])
            if shape == "bottle":
                neck_extent = (.55*size[0]*np.linalg.norm(up[:2]) + .22*size[1]*abs(up[2])
                               - 1.20*size[1]*up[2])
                extent = max(extent, neck_extent)
        root = ET.Element("mujoco")
        world = ET.SubElement(root, "worldbody")
        ET.SubElement(world, "geom", name="support", type="plane", size="1 1 .02",
                      friction="1 .005 .0001", rgba=".24 .27 .30 1")
        if support_height:
            axis = rotation.reshape(3, 3)[:, 2]
            if shape in ("box", "ellipsoid") or abs(axis[2]) > .01:
                centers = [np.asarray(xy)]
                support_size = (.012, .012)
            else:
                centers = [np.asarray(xy) + sign*.78*size[1]*axis[:2] for sign in (-1, 1)]
                support_size = (.0025, .045)
            heading = np.arctan2(axis[1], axis[0])
            for index, center in enumerate(centers):
                ET.SubElement(world, "geom", name=f"pedestal_{index}", type="box",
                              pos=numbers((*center, support_height/2)), euler=numbers((0., 0., heading)),
                              size=numbers((*support_size, support_height/2)), friction="1 .005 .0001")
        obj = ET.SubElement(world, "body", name="tool", pos=numbers((*xy, support_height + extent + .0003)),
                            quat=numbers(wxyz(quat)))
        ET.SubElement(obj, "freejoint", name="tool_free")
        kind = "cylinder" if shape == "bottle" else shape
        ET.SubElement(obj, "geom", name="surface", type=kind, size=numbers(size),
                      mass=str(.90*mass if shape == "bottle" else mass),
                      friction=f"{friction} .005 .0001", solref=".004 1", rgba=".95 .45 .07 1")
        if shape == "bottle":
            ET.SubElement(obj, "geom", name="neck", type="cylinder",
                          size=numbers((.55*size[0], .22*size[1])),
                          pos=numbers((0, 0, 1.20*size[1])), mass=str(.10*mass),
                          friction=f"{friction} .005 .0001", solref=".004 1", rgba=".85 .35 .07 1")
        return cls(ET.tostring(root, encoding="unicode"), ("surface",), friction, tuple(obstacles))

    @classmethod
    def tweezers(cls, *, obstacles=()):
        parameters = load()
        return cls(tweezer_fixture(parameters), ("grip",), parameters["friction"], tuple(obstacles))

    def build(self, position, xyzw, *, approach_axis=None, planar_wrist=False):
        fixture = ET.fromstring(self.fixture_xml)
        world = fixture.find("worldbody")
        xml = ET.parse(ROOT / "o6_right.xml").getroot()
        xml.find("compiler").set("assetdir", str(ROOT))
        xml.find("option").set("timestep", ".001")
        palm = xml.find("worldbody/body")
        palm.set("pos", numbers(position))
        palm.set("quat", numbers(wxyz(xyzw)))
        rotation = np.empty(9)
        mj.mju_quat2Mat(rotation, wxyz(xyzw))
        local_axis = rotation.reshape(3, 3)[2]
        if approach_axis is not None:
            outward = np.asarray(approach_axis, dtype=float)
            if outward.shape != (3,) or not np.isclose(np.linalg.norm(outward), 1.) or outward[2] <= 0:
                raise ValueError("expected unit approach axis with positive vertical component")
            local_axis = rotation.reshape(3, 3).T @ outward
        ET.SubElement(palm, "joint", name="vertical", type="slide",
                      axis=numbers(local_axis), armature=".25")
        ET.SubElement(xml.find("actuator"), "position", joint="vertical", name="wrist", kp="12000", kv="200")
        if planar_wrist:
            for i, name in enumerate(("planar_x", "planar_y")):
                ET.SubElement(palm, "joint", name=name, type="slide", axis=numbers(rotation.reshape(3, 3)[i]),
                              armature=".25")
                ET.SubElement(xml.find("actuator"), "position", joint=name, name=name, kp="12000", kv="200")
        xml.find("worldbody").extend(world)
        fixture_assets = fixture.find("asset")
        if fixture_assets is not None:
            xml.find("asset").extend(fixture_assets)
        for obstacle in self.obstacles:
            if (not obstacle.name or len(obstacle.center) != 3 or len(obstacle.half_size) != 3
                    or not np.isfinite([*obstacle.center, *obstacle.half_size]).all()
                    or min(obstacle.half_size) <= 0):
                raise ValueError("invalid obstacle")
            ET.SubElement(xml.find("worldbody"), "geom", name="obstacle_" + obstacle.name, type="box",
                          pos=numbers(obstacle.center), size=numbers(obstacle.half_size), rgba=".8 .2 .2 1")
        if self.independent_friction:
            for index, geom in enumerate(xml.findall(".//worldbody//geom")):
                if "name" not in geom.attrib:
                    geom.set("name", f"phy_geom_{index}")
        model = mj.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"), assets=dict(self.assets))
        if model.neq != 5 or model.nu != (9 if planar_wrist else 7) or not np.all(model.eq_type == mj.mjtEq.mjEQ_JOINT):
            raise ValueError("expected O6 joint couplings and a passive fixture")
        tool = model.body("tool").id
        tool_bodies = descendants(model, tool)
        joint = model.joint(self.target_joint)
        if self.target_joint == "tool_free":
            if (joint.type[0] != mj.mjtJoint.mjJNT_FREE or model.jnt_bodyid[joint.id] != tool
                    or np.any(model.body_gravcomp[tool_bodies])):
                raise ValueError("object must remain a free body under gravity")
        elif (joint.type[0] not in (mj.mjtJoint.mjJNT_HINGE, mj.mjtJoint.mjJNT_SLIDE)
              or model.jnt_bodyid[joint.id] != tool or np.any(model.body_gravcomp[tool_bodies])
              or self.screen_load_kg is None or not np.isfinite(self.screen_load_kg) or self.screen_load_kg <= 0):
            raise ValueError("expected passive hinge or slider with explicit screening load")
        if self.independent_friction:
            self._add_contact_pairs(xml, model, tool_bodies)
            model = mj.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"), assets=dict(self.assets))
        return model

    def _add_contact_pairs(self, xml, model, tool_bodies, *, robot_bodies=None):
        """Override only the two requested contact families in the wrist fixture."""
        section = xml.find("contact")
        collidable = np.flatnonzero(model.geom_contype | model.geom_conaffinity)
        hand_bodies = descendants(model, model.body(PALM).id)
        existing = {tuple(sorted(pair)) for pair in zip(model.pair_geom1, model.pair_geom2)}
        for obj in collidable:
            if not tool_bodies[model.geom_bodyid[obj]]:
                continue
            for other in collidable:
                body = model.geom_bodyid[other]
                name = model.geom(other).name
                if robot_bodies is not None and robot_bodies[body] and not hand_bodies[body]:
                    continue
                if tool_bodies[body] or name.startswith("obstacle_"):
                    continue
                if not (model.geom_contype[obj] & model.geom_conaffinity[other]
                        or model.geom_contype[other] & model.geom_conaffinity[obj]):
                    continue
                if tuple(sorted((obj, other))) in existing:
                    raise ValueError("independent friction cannot replace a pre-existing pair")
                if model.geom_priority[obj] != model.geom_priority[other]:
                    raise ValueError("independent friction requires matching geom priorities")
                weights = model.geom_solmix[[obj, other]]
                mix = weights / weights.sum() if weights.sum() else np.full(2, .5)
                solref = model.geom_solref[[obj, other]]
                friction = np.maximum(model.geom_friction[obj], model.geom_friction[other])
                sliding = self.friction if hand_bodies[body] else self.support_friction
                ET.SubElement(
                    section, "pair", geom1=model.geom(obj).name, geom2=name,
                    condim=str(max(model.geom_condim[obj], model.geom_condim[other])),
                    friction=numbers((sliding, sliding, friction[1], friction[2], friction[2])),
                    margin=str(max(model.geom_margin[obj], model.geom_margin[other])),
                    gap=str(max(model.geom_gap[obj], model.geom_gap[other])),
                    solimp=numbers(mix @ model.geom_solimp[[obj, other]]),
                    solref=numbers(mix @ solref if np.all(solref > 0) else solref.min(axis=0)),
                )


def descendants(model, root):
    included = np.zeros(model.nbody, dtype=bool)
    included[root] = True
    for body in range(root+1, model.nbody):
        included[body] = included[model.body_parentid[body]]
    return included


class GraspModel:
    """Access the same O6 coupling map in both scratch FK and dynamics."""
    def __init__(self, scene, hand, position, xyzw, *, approach_axis=None, planar_wrist=False):
        self.model = model = scene.build(position, xyzw, approach_axis=approach_axis, planar_wrist=planar_wrist)
        self.data = mj.MjData(model)
        self.hand = hand
        self.palm = model.body(PALM).id
        self.tool = model.body("tool").id
        self.wrist = model.joint("vertical").qposadr[0]
        self.arm_drive = model.actuator("wrist").id
        self.qadr = np.array([model.joint(hand.m.joint(i).name).qposadr[0] for i in range(11)])
        self.drives = np.array([model.actuator(name + "_drive").id for name in hand.names])
        collision_geoms = np.flatnonzero(model.geom_contype | model.geom_conaffinity)
        self.hand_geoms = tuple(int(i) for i in collision_geoms
                                if model.body_rootid[model.geom_bodyid[i]] == self.palm)
        tool_bodies = descendants(model, self.tool)
        self.object_geoms = tuple(int(i) for i in collision_geoms if tool_bodies[model.geom_bodyid[i]])
        self.support_geoms = tuple(int(i) for i in collision_geoms
                                   if i not in self.hand_geoms and i not in self.object_geoms
                                   and not model.geom(i).name.startswith("obstacle_"))
        if scene.support_friction is not None and not scene.independent_friction:
            if (not self.support_geoms or
                    np.min(model.geom_priority[list(self.support_geoms)]) <
                    np.max(model.geom_priority[list(self.object_geoms)])):
                raise ValueError("support friction policy would override existing contact priority")
            model.geom_friction[list(self.hand_geoms + self.object_geoms), 0] = scene.friction
            model.geom_friction[list(self.support_geoms), 0] = scene.support_friction
        self.allowed = tuple(model.geom(name).id for name in scene.allowed_regions)
        if not set(self.allowed) <= set(self.object_geoms):
            raise ValueError("allowed regions must be collidable object geoms")

    def initialize_hand(self, controls, height):
        self.data.qpos[self.qadr] = self.hand.expand(controls)
        self.data.qpos[self.wrist] = height
        self.command(controls, height)
        mj.mj_forward(self.model, self.data)

    def command(self, controls, height):
        self.data.ctrl[self.drives] = controls
        self.data.ctrl[self.arm_drive] = height
