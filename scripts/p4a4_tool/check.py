"""Independent acceptance over named geometry, side-specific forces and poses."""
import json
import numpy as np
from .record import OUT, CASES, setup
from .controller import mj, R


def evaluate(name):
    with np.load(OUT/f'{name}.npz') as file:
        z=dict(file)
    q=z['qpos']
    n=len(q)
    assert np.array_equal(z['ms'],np.arange(n))
    assert all(np.isfinite(a).all() for a in z.values() if a.dtype.kind=='f')
    t=z['contacts']
    a,b=z['geoms'][t[:,1:3].astype(int)].T
    cell=(a=='cell')|(b=='cell')
    other=np.where(a=='cell',b,a)
    active=t[:,11]>1e-6
    off_tip=sorted(set(other[cell&active])-{'left_tip','right_tip','plinth'})
    depths={}
    for side in ('left','right'):
        ids=(other==side+'_tip')&cell&active
        measured=np.bincount(t[ids,0].astype(int),weights=t[ids,11],minlength=n)
        np.testing.assert_allclose(measured,z[side+'_N'])
        depths[side]=max(0.,float(-1000*np.min(t[ids,12],initial=0)))
    lift=np.where(z['phase']=='lift')[0]
    summary=dict(steps=n,off_tip=off_tip,tip_depth_mm=depths,grip_depth_mm=max(z['depth_grip']),
                 pad_depth_mm=max(z['depth_pad']),coupling_rad=max(z['coupling_rad']))
    if not len(lift):
        assert name=='open' and max(z['grip_N'])==0
        return summary
    k=lift[0]
    pos=(q[:,12:15]-q[:,0,None]*[0,0,1])@R
    slip=1000*np.linalg.norm(pos-pos[k],axis=1)
    theta=2*np.degrees(np.arccos(np.clip(abs(q[:,15:19]@q[k,15:19]),0,1)))
    np.testing.assert_allclose(slip[k:],z['slip_mm'][k:],atol=1e-9)
    np.testing.assert_allclose(theta[k:],z['angle_deg'][k:],atol=1e-5)
    tcp=np.column_stack([z['tcp_'+s+'_mm'] for s in 'xyz'])
    local=tcp-q[:,0,None]*[0,0,1000]
    drift=np.linalg.norm(local-local[k],axis=1)
    np.testing.assert_allclose(drift[k:],z['tcp_drift_mm'][k:],atol=1e-9)
    hold=z['phase']=='hold'
    summary.update(max_slip_mm=max(slip[k:]),max_rotation_deg=max(theta[k:]),
                   max_tcp_mm=max(drift[k:]),min_grip_links=int(min(z['links'][k:])),
                   hold_bottom_mm=min(z['bottom_mm'][hold]),max_support_N=max(z['rail_N'][hold.argmax():]),
                   final_tcp_mm=tcp[-1].tolist())
    if name in ('cycles','tip_only'):
        assert np.count_nonzero(hold)>=3000 and min(z['bottom_mm'][hold])>=20
        assert min(z['links'][k:])>=2 and max(slip[k:])<=5 and max(z['rail_N'][hold.argmax():])==0
        assert max(z['depth_forbidden'])==0 and max(z['coupling_rad'])<=.02
        assert max(z['grip_N'][:551])==0 and min(z['grip_N'][k:])>.05
    if name=='cycles':
        phase=z['phase']
        edges=np.where(phase[1:]!=phase[:-1])[0]+1
        presses=edges[phase[edges]=='press']
        releases=edges[phase[edges]=='unload']
        assert len(presses)==len(releases)==5
        rows=[]
        for i,j,e in zip(presses,releases,[*presses[1:],int(np.where(phase=='finish')[0][0])]):
            assert max(z['pad_N'][i:j])>.04 and z['pad_N'][e]<.001
            rows.append(dict(start_ms=int(i),release_ms=int(j),end_ms=int(e),
                             loaded_mm=z['gap_mm'][j],min_mm=min(z['gap_mm'][i:e]),
                             restored_mm=z['gap_mm'][e],peak_pad_N=max(z['pad_N'][i:e])))
        closed=np.array([r['loaded_mm'] for r in rows])
        restored=np.array([r['restored_mm'] for r in rows])
        assert min(z['gap_mm'])>0 and max(abs(closed-4))<.5 and max(abs(restored-12))<.1
        summary.update(cycles=rows,loaded_range_mm=np.ptp(closed),loaded_mae_mm=np.mean(abs(closed-4)),
                       restored_mae_mm=np.mean(abs(restored-12)))
    if 'cell' in z['geoms']:
        both=np.minimum(z['left_N'],z['right_N'])
        last=slice(-1001,None)
        height=z['cell_rise_mm']
        bilateral=bool(min(both[last])>.001 and max(z['plinth_N'][last])==0 and
                       min(height[last])>=20 and not off_tip)
        summary.update(bilateral_last_second=bilateral,peak_rise_mm=max(height),end_rise_mm=height[-1],
                       last_second_sink_mm=height[-1001]-height[-1],min_force_N=min(both[last]),
                       last_gap_mm=z['gap_mm'][-1],final_support_N=z['plinth_N'][-1])
        if name=='tip_only':
            assert bilateral and max(depths.values())<.2
        if name=='drop':
            assert max(height)>20 and not bilateral and height[-1]<1
    return summary


if __name__=='__main__':
    rows={name:evaluate(name) for name in CASES}
    (OUT/'metrics.json').write_text(json.dumps(rows,indent=2,allow_nan=False))
    print('Verified',len(rows),'episodes')
