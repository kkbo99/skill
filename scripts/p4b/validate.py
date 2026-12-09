"""Independent, simulation-only screening of trusted BODex Shadow artifacts."""
import hashlib
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np

SHAPES = dict(robot_pose=(3, 29), contact_point=(1, 5, 3), contact_frame=(5, 3, 3),
              contact_force=(6, 5, 3), grasp_error=(6,), dist_error=(2,))


def finite_mask(data):
    mask = np.ones(20, dtype=bool)
    for key, tail in SHAPES.items():
        a = np.asarray(data[key])
        if a.shape != (1, 20, *tail) or a.dtype.kind != 'f':
            raise ValueError(key)
        mask &= np.isfinite(a).reshape(20, -1).all(1)
    return mask


def vec(node, key):
    return np.fromstring(node.attrib[key], sep=' ')


def hand(content, names):
    import yaml
    from scipy.spatial.transform import Rotation
    cfg = content / 'configs/robot'
    kin = yaml.safe_load((cfg / 'right_shadow_hand_sim.yml').read_text())['robot_cfg']['kinematics']
    parts = yaml.safe_load((cfg / kin['collision_spheres']).read_text())['collision_spheres']
    links = [k for k in kin['collision_link_names'] for _ in parts[k]]
    spheres = [s for k in kin['collision_link_names'] for s in parts[k]]
    radii = np.array([s['radius'] for s in spheres])
    ignore = kin['self_collision_ignore']
    pairs = np.array([(i, j) for i, a in enumerate(links) for j, b in enumerate(links)
                      if i < j and a != b and b not in ignore.get(a, []) and a not in ignore.get(b, [])])
    joints = ET.parse(content / 'assets' / kin['urdf_path']).findall('joint')
    joints = [j for j in joints if j.attrib['name'] not in ('rh_WRJ1', 'rh_WRJ2')]
    if len(names) != 22 or set(names) != {j.attrib['name'] for j in joints}:
        raise ValueError('joint mapping')

    def fk(q):
        pose = {'rh_palm': (q[:3], Rotation.from_quat(q[[4, 5, 6, 3]]))}
        angles = dict(zip(names, q[7:]))
        excess = 0.
        for j in joints:
            p, r = pose[j.find('parent').attrib['link']]
            origin = j.find('origin')
            angle = angles[j.attrib['name']]
            limits = j.find('limit').attrib
            excess = max(excess, float(limits['lower']) - angle, angle - float(limits['upper']))
            pose[j.find('child').attrib['link']] = (
                p + r.apply(vec(origin, 'xyz')),
                r * Rotation.from_euler('xyz', vec(origin, 'rpy')) *
                Rotation.from_rotvec(angle * vec(j.find('axis'), 'xyz')))
        points = np.array([pose[k][0] + pose[k][1].apply(s['center']) for k, s in zip(links, spheres)])
        i, j = pairs.T
        depth = np.max(radii[i] + radii[j] - np.linalg.norm(points[i] - points[j], axis=1))
        return points, float(max(depth, 0)), float(excess)
    return fk, radii, links


def model(mesh, radii):
    import mujoco as mj
    assets, geoms = '', ''
    urdf = Path(mesh['urdf_path'])
    scale = ' '.join(map(str, mesh['scale']))
    for i, part in enumerate(ET.parse(urdf).findall('.//collision/geometry/mesh')):
        file = urdf.parent / part.attrib['filename']
        assets += f'<mesh name="p{i}" file="{file}" scale="{scale}"/>'
        geoms += f'<geom type="mesh" mesh="p{i}" density="500"/>'
    fixed = ''.join(f'<body mocap="true"><geom type="sphere" size="{r}"/></body>' for r in radii)
    xml = f'''<mujoco><option timestep="0.001" gravity="0 0 -9.81"/>
    <default><geom friction="0.8 0.005 0.0001"/></default>
    <asset>{assets}</asset><worldbody>{fixed}<body><freejoint/>{geoms}</body></worldbody></mujoco>'''
    return mj.MjModel.from_xml_string(xml)


def check(m, fk, links, poses):
    import mujoco as mj
    d = mj.MjData(m)
    stats = []
    for pose in poses:
        if abs(np.linalg.norm(pose[3:7]) - 1) > 1e-3:
            return dict(reason='invalid quaternion', passed=False)
        points, self_depth, excess = fk(pose)
        mj.mj_resetData(m, d)
        d.mocap_pos[:] = points
        mj.mj_forward(m, d)
        touching = {links[min(c.geom1, c.geom2)] for c in d.contact if c.dist <= 0}
        stats.append(dict(self_m=self_depth, object_m=max([0.] + [-c.dist for c in d.contact]),
                          limit_rad=excess, links=sorted(touching)))
    # The squeeze command is extrapolated by upstream. Hold the actual grasp pose.
    mj.mj_resetData(m, d)
    d.mocap_pos[:] = fk(poses[1])[0]
    peak = 0.
    for _ in range(500):
        mj.mj_step(m, d)
        if not np.isfinite(d.qpos).all() or not np.isfinite(d.qvel).all() or any(d.warning.number):
            return dict(reason='invalid dynamics', passed=False, poses=stats)
        peak = max(peak, float(np.linalg.norm(d.qpos[:3])))
    mj.mj_forward(m, d)
    collision_ok = all(s['self_m'] <= .001 and s['object_m'] <= .002 for s in stats)
    limits_ok = all(s['limit_rad'] <= 1e-5 for s in stats)
    hold = peak <= .01 and len(stats[1]['links']) >= 2 and d.ncon > 0
    return dict(poses=stats, peak_translation_m=peak, collision_ok=collision_ok,
                limits_ok=limits_ok, gravity_hold=hold, passed=collision_ok and limits_ok and hold)


def evaluate(root, content):
    import mujoco as mj
    files = sorted((root / 'grasp_data').rglob('*_grasp.npy'))
    if [f.name for f in files] != [f'scale{i:03}_grasp.npy' for i in (6, 8, 10, 12)]:
        raise ValueError('expected four scales')
    results = {}
    for f in files:
        data = np.load(f, allow_pickle=True).item()
        valid = finite_mask(data)
        mesh, = data['world_cfg'][0]['mesh'].values()
        if not np.allclose(mesh['pose'], [0, 0, 0, 1, 0, 0, 0]) or not np.allclose(
                mesh['scale'], int(f.name[5:8]) / 100):
            raise ValueError('scene mismatch')
        fk, radii, links = hand(content, data['joint_names'])
        m = model(mesh, radii)
        rows = {str(i): check(m, fk, links, data['robot_pose'][0, i]) for i in np.flatnonzero(valid)}
        results[f.name] = dict(sha256=hashlib.sha256(f.read_bytes()).hexdigest(),
            mass_kg=float(m.body_mass[-1]), rejected=np.flatnonzero(~valid).tolist(),
            finite=len(rows), checks=rows,
            **{k: sum(bool(r.get(k)) for r in rows.values())
               for k in ('collision_ok', 'limits_ok', 'gravity_hold', 'passed')})
    return dict(source=root.name, mujoco=mj.__version__, results=results)


if __name__ == '__main__':
    print(json.dumps(evaluate(Path(sys.argv[1]), Path('BODex/src/curobo/content')), allow_nan=False))
