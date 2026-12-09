"""Re-integrate a saved candidate and render the true collision geometry."""
import json
import sys
from pathlib import Path
import numpy as np
import mujoco as mj
import validate as v
from refine import rollout

src, out = map(Path, sys.argv[1:3])
name, mode = sys.argv[3:5]
scale, index, n = name.split('_')
path, = (src/'grasp_data').rglob(scale + '_grasp.npy')
d = np.load(path, allow_pickle=True).item()
mesh, = d['world_cfg'][0]['mesh'].values()
fk, radii, links = v.hand(Path('BODex/src/curobo/content'), d['joint_names'])
m = v.model(mesh, radii)
raw = d['robot_pose'][0, int(index)]
with np.load(out / (name + '.npz')) as f:
    q = f['poses'][1] if mode == 'refined' else raw[1]
    positions = fk(q)[0]
    t, stats = rollout(m, positions, 3000)
    if mode == 'refined':
        np.testing.assert_allclose(t, f['trajectory'], rtol=0, atol=1e-10)
stem = out / (name + '_' + mode)
np.savez_compressed(str(stem) + '.npz', trajectory=t, points=positions, pose=q)
np.savez_compressed(str(stem) + '_geometry.npz', radii=radii, scale=mesh['scale'],
                    links=links, names=d['joint_names'])
state = mj.MjData(m)
state.mocap_pos[:] = positions
loaded, angles = [], []
for j, row in enumerate(t):
    state.qpos[:] = row[1:8]
    mj.mj_forward(m, state)
    contact_links = {links[min(c.geom1, c.geom2)] for c in state.contact if c.dist <= 0}
    loaded.append(len(contact_links))
    angles.append(float(np.degrees(2*np.arccos(min(abs(state.qpos[3]), 1.)))))
stats.update(min_touching_links=min(loaded), max_rotation_deg=max(angles), source=name, mode=mode)
Path(str(stem)+'.json').write_text(json.dumps(stats, indent=2))
print(stats)
