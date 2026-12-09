"""Export nominal, unloaded geometry in the tool frame plus source identities."""
import hashlib
import json
from pathlib import Path
import numpy as np
import mujoco as mj
from dexdemo.simulation.tweezers import CONFIG, ROLES, scene
from .grasp import P, ROOT, OUT, R, H, model


def geometry():
    m=model()
    d=mj.MjData(m)
    mj.mj_forward(m,d)
    origin=d.body('tool').xpos
    axes=d.body('tool').xmat.reshape(3,3)
    boxes={}
    for name,role in ROLES.items():
        boxes[name]=dict(role=role,body=m.body(m.geom(name).bodyid[0]).name,
                         center_m=(axes.T@(d.geom(name).xpos-origin)).tolist(),
                         rotation=(axes.T@d.geom(name).xmat.reshape(3,3)).tolist(),
                         half_size_m=m.geom(name).size.tolist())
    return dict(frame='tool',status='simulation_hypothesis',measurements={},
                nominal_boxes=boxes,channels=H.names,world_from_hand_rotation=R.tolist(),
                sha256={str(path.relative_to(Path.cwd())):hashlib.sha256(path.read_bytes()).hexdigest()
                        for path in (ROOT/'o6_right.xml',CONFIG,Path.cwd()/'dexdemo/simulation/tweezers.py')},
                fixture_sha256=hashlib.sha256(scene(P).encode()).hexdigest())


if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/'regions.json').write_text(json.dumps(geometry(),indent=2))
