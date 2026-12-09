"""Search along the original BODex squeeze vector. No geometry changes."""
import hashlib
import json
import sys
from pathlib import Path
import numpy as np


def bounded_poses(poses, alpha):
    if not 0 <= alpha <= .98 or not np.isfinite(poses).all():
        raise ValueError('invalid squeeze fraction or pose')
    q = poses.astype(float).copy()
    delta = q[2, 7:] - q[1, 7:]
    q[2, 7:] = q[1, 7:] + (alpha + .02) * delta
    q[1, 7:] += alpha * delta
    return q


def rollout(m, points, steps):
    import mujoco as mj
    d = mj.MjData(m)
    d.mocap_pos[:] = points
    states = []
    for step in range(steps + 1):
        mj.mj_forward(m, d)
        depth = max([0.] + [-c.dist for c in d.contact])
        if any(d.warning.number) or not np.isfinite(d.qpos).all() or not np.isfinite(d.qvel).all():
            raise RuntimeError('invalid dynamics')
        states.append([d.time, *d.qpos, depth, d.ncon])
        if step < steps:
            mj.mj_step(m, d)
    t = np.asarray(states)
    return t, dict(peak_m=float(np.linalg.norm(t[:, 1:4], axis=1).max()),
                   depth_m=float(t[:, 8].max()), min_contacts=int(t[:, 9].min()))


def main(src, out):
    import mujoco as mj
    import validate as v
    out.mkdir()
    records = []
    for path in sorted((src/'grasp_data').rglob('*_grasp.npy')):
        data = np.load(path, allow_pickle=True).item()
        mask = v.finite_mask(data)
        mesh, = data['world_cfg'][0]['mesh'].values()
        fk, radii, links = v.hand(Path('BODex/src/curobo/content'), data['joint_names'])
        m = v.model(mesh, radii)
        scale = path.name[:8]
        np.savez_compressed(out / f'{scale}.npz', poses=data['robot_pose'][0], names=data['joint_names'])
        assert np.allclose(mesh['pose'], [0,0,0,1,0,0,0])
        assert np.allclose(mesh['scale'], int(scale[5:])/100)
        batch = dict(scale=scale, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                     rejected=np.flatnonzero(~mask).tolist(), rows=[])
        records.append(batch)
        for i in np.flatnonzero(mask):
            raw = data['robot_pose'][0, i]
            row = dict(index=int(i), baseline=v.check(m, fk, links, raw), trials=[])
            batch['rows'].append(row)
            for n in range(16):
                alpha = n * .02
                q = bounded_poses(raw, alpha)
                r = v.check(m, fk, links, q)
                r['alpha'] = alpha
                row['trials'].append(r)
                if r['passed']:
                    t, extra = rollout(m, fk(q[1])[0], 3000)
                    extended = extra['peak_m'] <= .005 and extra['depth_m'] <= .002 and extra['min_contacts'] > 0
                    name = f'{scale}_{i}_{n}'
                    np.savez_compressed(out / f'{name}.npz', trajectory=t, poses=q, points=fk(q[1])[0])
                    r.update(three_seconds=extra, extended=extended, trajectory=name)
                    print(name, extra, extended, flush=True)
        print(scale, 'done', flush=True)
        (out/'results.json').write_text(json.dumps(dict(mujoco=mj.__version__, batches=records), allow_nan=False))
    assert len(records) == 4


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
