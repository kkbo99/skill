"""Archive explicit tool, wrist and palm transforms and their source hashes."""
import hashlib
import json
import numpy as np
import mujoco as mj
from .plan import build, target, SOURCE, OUT, Z


def transform(body):
    t = np.eye(4)
    t[:3, :3], t[:3, 3] = body.xmat.reshape(3, 3), body.xpos
    return t


if __name__ == "__main__":
    m = build()
    d = mj.MjData(m)
    plan = json.loads((OUT/"plan.json").read_text())
    world_tool = np.eye(4)
    world_tool[2, 3] = Z
    measurements = []
    for i, q in enumerate(plan["path"]):
        d.qpos[:7] = q
        mj.mj_kinematics(m, d)
        joint7 = transform(d.body("joint7_Link"))
        palm = transform(d.body("rh_hand_base_link"))
        if not i:
            wrist_palm = np.linalg.inv(joint7)@palm
            tool_palm = np.linalg.inv(world_tool)@target(0)
        requested = world_tool@tool_palm@np.linalg.inv(wrist_palm)
        requested[2, 3] += i*.001
        np.testing.assert_allclose(requested, joint7, atol=1e-8, rtol=0.)
        measurements.append(requested.tolist())
    paths = [SOURCE/"search.json", SOURCE/"results.json", OUT/"plan.json"]
    print(json.dumps(dict(rank=4, sha256={str(f): hashlib.sha256(f.read_bytes()).hexdigest() for f in paths},
        world_from_resting_tool=world_tool.tolist(), tool_from_palm=tool_palm.tolist(),
        joint7_from_palm=wrist_palm.tolist(), world_from_joint7=measurements), indent=2))
