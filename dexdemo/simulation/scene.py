"""Rebuildable offline MuJoCo scenes. SI, world frame, public quaternions xyzw."""
from dataclasses import dataclass
from hashlib import sha256
import json
from math import cos, sin, isfinite
from typing import Protocol
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from .o6 import ROOT
from .tweezers import load, scene, ROLES


class ToolModel(Protocol):
    def fixture(self) -> ET.Element: ...
    def regions(self) -> dict[int,str]: ...


class RobotModel(Protocol):
    def compose(self, fixture: ET.Element) -> ET.Element: ...


@dataclass(frozen=True)
class Box:
    name: str
    center: tuple[float,float,float]
    half_size: tuple[float,float,float]


@dataclass(frozen=True)
class SceneSnapshot:
    scene_id: str
    revision: int
    observed_at_s: float
    base_frame: str
    asset_hash: str
    tool_pose: tuple[float,...]
    stand_pose: tuple[float,...]
    obstacles: tuple[Box,...]
    contact_policy: str
    scene_hash: str


@dataclass(frozen=True)
class ElasticTweezers:
    stand_height: float = .025
    stand_width: float = .045
    rail: float = .006

    def fixture(self):
        parameters = load()
        parameters.update(stand_height_m=self.stand_height,stand_width_m=self.stand_width,
                          rail_m=self.rail)
        return ET.fromstring(scene(parameters))

    def regions(self):
        # Opaque IDs. The model sees only the overlay and the set of IDs.
        return dict(zip((37,18,64,52,29),ROLES,strict=True))


class RightO6:
    def compose(self,fixture):
        xml = ET.parse(ROOT/'o6_right.xml').getroot()
        xml.find('compiler').set('assetdir',str(ROOT))
        xml.find('option').set('timestep','.001')
        palm = xml.find('worldbody/body')
        # Local +X approaches down. Align closing axis with tool transverse axis.
        yaw = np.fromstring(fixture.find("worldbody/body[@name='tool']").get('quat'),sep=' ')
        axis = np.empty(4)
        mj.mju_mat2Quat(axis,np.array([[0.,-1,0],[0,0,1],[-1,0,0]]).flatten())
        quat = np.empty(4)
        mj.mju_mulQuat(quat,yaw,axis)
        palm.set('quat',numbers(quat))
        ET.SubElement(palm,'joint',name='vertical',type='slide',axis='-1 0 0',armature='.25')
        ET.SubElement(xml.find('actuator'),'position',joint='vertical',name='wrist',
                      kp='12000',kv='200')
        xml.find('worldbody').extend(fixture.find('worldbody'))
        return xml


def numbers(values):
    return ' '.join(map(str,values))


def pose(body,offset):
    if len(offset)!=4 or not all(isfinite(v) for v in offset):
        raise ValueError('expected xyz offset and yaw in radians')
    x,y,z,angle = offset
    xyz = np.fromstring(body.get('pos','0 0 0'),sep=' ')+[x,y,z]
    q = (0.,0.,sin(angle/2),cos(angle/2))
    body.set('pos',numbers(xyz))
    body.set('quat',numbers((q[3],*q[:3])))
    return (*xyz,*q)


class SceneBuilder:
    def __init__(self,tool: ToolModel,robot: RobotModel | None=None,scene_id='fixture'):
        self.tool = tool
        self.robot = robot
        self.scene_id = scene_id
        self.revision = 0

    def build(self,*,tool_offset=(0,0,0,0),stand_offset=(0,0,0,0),obstacles=()):
        fixture = self.tool.fixture()
        asset = sha256(ET.tostring(fixture)+json.dumps(self.tool.regions()).encode()).hexdigest()
        world = fixture.find('worldbody')
        a = pose(world.find("body[@name='tool']"),tool_offset)
        b = pose(world.find("body[@name='stand']"),stand_offset)
        obstacles = tuple(obstacles)
        for obs in obstacles:
            if (not obs.name or len(obs.center)!=3 or len(obs.half_size)!=3 or
                    not all(isfinite(x) for x in (*obs.center,*obs.half_size)) or min(obs.half_size)<=0):
                raise ValueError('invalid obstacle')
            ET.SubElement(world,'geom',name='obstacle_'+obs.name,type='box',pos=numbers(obs.center),
                          size=numbers(obs.half_size),rgba='.55 .26 .25 1')
        root = self.robot.compose(fixture) if self.robot else fixture
        xml = ET.tostring(root,encoding='unicode')
        model = mj.MjModel.from_xml_string(xml)
        data = mj.MjData(model)
        mj.mj_forward(model,data)
        self.revision += 1
        key = sha256(xml.replace(str(ROOT),'O6_ROOT').encode()).hexdigest()
        snapshot = SceneSnapshot(self.scene_id,self.revision,float(data.time),'world',asset,a,b,
            obstacles,'grip and actuation surfaces only; exclude tips, stand and obstacles',key)
        return model,data,snapshot


def surface_map(tool,m,d):
    """12 triangular faces per oriented box, updated from the current joint state."""
    origin = d.body('tool').xpos
    axes = d.body('tool').xmat.reshape(3,3)
    output = {}
    for label,name in tool.regions().items():
        geom = m.geom(name)
        if geom.type[0]!=mj.mjtGeom.mjGEOM_BOX:
            raise ValueError('box geometry required')
        rot = axes.T@d.geom(name).xmat.reshape(3,3)
        center = axes.T@(d.geom(name).xpos-origin)
        vertices = []
        faces = []
        for k in range(3):
            for sign in (-1,1):
                normal = sign*rot[:,k]
                start = len(vertices)
                for u,v in ((-1,-1),(1,-1),(1,1),(-1,1)):
                    corner = np.roll([sign,u,sign*v],k)
                    vertices.append((center+rot@(corner*geom.size)).tolist())
                for tri in ((0,1,2),(0,2,3)):
                    faces.append(dict(id=f'{label}.{len(faces)}',indices=[start+j for j in tri],
                                      normal=normal.tolist()))
        output[str(label)] = dict(geom=name,geom_id=geom.id,center=center.tolist(),
                                  vertices=vertices,faces=faces)
    return output
