"""Verify A2 and define all cases before executing the controller."""
import hashlib
import json
from pathlib import Path
import numpy as np
from scripts.p4a2.evaluate import evaluate

BASE = Path('docs/evidence/p4a2')
ROOT = Path('docs/evidence/p4a3')


def main():
    rows = json.loads((BASE/'results.json').read_text())
    for line in (BASE/'SHA256SUMS').read_text().splitlines():
        digest, name = line.split('  ')
        if hashlib.sha256(Path(name).read_bytes()).hexdigest()!=digest:
            raise ValueError(name)
    old = {}
    diagnosis = {}
    for row in rows:
        if row['group'] not in ('variation','baseline','negative'):
            continue
        name = row['name']
        with np.load(BASE/f'{name}.npz') as data:
            a = dict(data)
        assert evaluate(a)['failed']==row['failed']
        old[name] = row['params']
        j = int(a['coupling'][:2521].argmax())
        k = int(a['depth'][:2521].argmax())
        diagnosis[name] = dict(peak_time=j/480, coupling=a['coupling'][j],
                    peak_depth_time=k/480, depth=a['depth'][k],
                    early_force=a['hand_force'][:408].max(),failed=row['failed'])
    rng = np.random.default_rng(825)
    for i in range(18):
        old[f'n{i:02}'] = dict(dx=rng.uniform(-.003,.011),dy=rng.uniform(-.005,.005),
                               yaw=rng.uniform(-.20,.20),opening=rng.uniform(.12,.46))
    ROOT.mkdir(exist_ok=True,parents=True)
    for key,value in [('cases',old),('a2_diagnosis',diagnosis)]:
        (ROOT/f'{key}.json').write_text(json.dumps(value,indent=2))


if __name__=='__main__':
    main()
