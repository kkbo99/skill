"""Independent geometry replay checks for recorded trajectories."""
from collections import Counter
import json
import numpy as np
from .freeze import ROOT,BASE
from .suite import OUT
from .bench import evaluate,observation
from scripts.p4a2.evaluate import evaluate as baseline


def main():
    cases = json.loads((ROOT/'cases.json').read_text())
    rows = json.loads((OUT/'results.json').read_text())
    assert len(rows)==len(cases)*2
    assert {(r['source'],r['name']) for r in rows}=={(s,k) for s in ('truth','rgb') for k in cases}
    for r in rows:
        name = r['name']
        with np.load(OUT/(r['source']+'_'+name+'.npz'),allow_pickle=False) as f:
            a = dict(f)
        result = evaluate(a,r['events'])
        assert all(r[k]==v for k,v in result.items())
        # Local Y of the free body is the capsule axis.
        w,x,y,z = a['qpos'][:,15:19].T
        height = a['qpos'][:,14]-.017-.070*abs(2*(y*z+w*x))
        np.testing.assert_allclose(height,a['height'],atol=1e-10)
        forces = np.zeros(len(height))
        if a['contacts'].size:
            np.add.at(forces,a['contacts'][:,0].astype(int),a['contacts'][:,-1])
        np.testing.assert_allclose(forces,a['force'])
        if result['success']:
            e = r['events']
            p = a['qpos'][:,12:15]-a['palm']
            slip = np.linalg.norm(p-p[e['lift']],axis=1)
            assert slip[e['lift']:e['release']+1].max()<=.005
            assert height[e['hold']:e['release']+1].min()>=.020
            assert e['release']-e['hold']>=1440
        if r['source']=='rgb':
            np.testing.assert_allclose(r['pose'],observation(name,'rgb',{}))
            file = OUT/f'a2_{name}.npz' if r['group']=='new' else BASE/f'{name}.npz'
            with np.load(file,allow_pickle=False) as f:
                assert baseline(dict(f))['failed']==r['a2']['failed']
    for group in ('old','new'):
        for source in ('truth','rgb'):
            sub = [r for r in rows if r['group']==group and r['source']==source]
            errors = np.array([np.array(r['pose'])-observation(r['name'],'truth',cases[r['name']]) for r in sub])
            valid = [r for r in sub if r['success']]
            print(group,source,'A2',sum(r['a2']['success'] for r in sub),'A3',len(valid),'/',len(sub),
                  'seeds',Counter(r['plans'][0]['index'] for r in sub),
                  'peak_xy_mm',np.linalg.norm(errors[:,:2],axis=1).max()*1000,
                  'peak_yaw_deg',np.rad2deg(abs(errors[:,2]).max()))
            if valid:
                print('min_height_mm',min(r['height_mm'] for r in valid),
                      'max_slip_mm',max(r['slip_mm'] for r in valid),
                      'max_coupling_rad',max(r['coupling'] for r in valid),
                      'peak_depth_mm',max(r['depth_mm'] for r in valid))
    for row in rows:
        if row['group']=='control':
            assert row['success']==(row['name']=='normal')
    print('rechecked',len(rows),'traces')


if __name__=='__main__':
    main()
