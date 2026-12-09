"""Recompute acceptance from saved per-step contact forces and free-body poses."""
import json
import numpy as np
from .grasp import OUT, P, R, ROLES, model, mj


def check(name):
    with np.load(OUT/f"{name}.npz") as data:
        s,c,bodies,geoms=(data[k] for k in ("states","contacts","bodies","geoms"))
    assert s.shape==(6201,42) and np.isfinite(s).all() and np.isfinite(c).all()
    np.testing.assert_allclose(s[:,0],np.arange(6201)/1000,atol=1e-10)
    active=c[c[:,14]>1e-6]
    hold=np.arange(1700,4701)
    links=np.zeros((len(s),len(bodies)),dtype=bool)
    support=np.zeros(len(s))
    forbidden=[]
    contacts=set()
    for row in active:
        i,g,h,a,b=map(int,row[:5])
        if 0<a<13 or 0<b<13:
            if max(a,b)<14:
                forbidden.append(i)
                continue
            hand,tool=(a,h) if a<13 else (b,g)
            pair=(str(bodies[hand]),str(geoms[tool]))
            contacts.add(pair)
            if ROLES[pair[1]]=='work':
                forbidden.append(i)
            if pair[1]=='grip' and row[14]>.001:
                links[i,hand]=True
        elif min(a,b)<14<=max(a,b):
            support[i]+=row[14]
    assert not forbidden
    np.testing.assert_allclose(s[:,8],support)
    np.testing.assert_array_equal(s[:,5],links.sum(axis=1))
    q=s[:,14:35]
    relative=(q[:,12:15]-q[:,0,None]*[0.,0.,1.])@R
    slip=1000*np.linalg.norm(relative-relative[1100],axis=1)
    angle=np.degrees(2*np.arccos(np.clip(abs(q[:,15:19]@q[1100,15:19]),0,1)))
    np.testing.assert_allclose(s[1100:,2],slip[1100:],atol=1e-9)
    np.testing.assert_allclose(s[1100:,3],angle[1100:],atol=1e-5)
    assert not np.any(s[:551,7]) and support[500]>0
    acquired=bool(np.min(links[1100:4701].sum(axis=1))>=2 and
                  np.max(slip[1100:4701])<=5 and np.min(s[hold,1])>=20 and
                  not np.any(support[hold]) and q[1700,0]-q[1100,0]>=.02)
    cycled=bool(acquired and np.min(links[4701:].sum(axis=1))>=2 and
                np.max(slip[4701:])<=5 and not np.any(support[4701:]) and
                np.max(s[4800:,10])>0 and np.min(s[4800:,4])<s[4800,4]-1 and
                abs(s[-1,4]-s[4800,4])<.5)
    if name=='normal':
        assert contacts=={('rh_'+f+'_distal','grip') for f in ('thumb','index','middle')} | {
            ('rh_ring_distal','left_pad')}
        assert np.min(s[:,4])>=0 and np.max(s[:,12])<=2 and np.max(s[:,13])<=.02
    if name=='open':
        assert not contacts and support[-1]>0
    if name=='drop':
        assert support[-1]>0 and not links[-1].any()
    assert (acquired,cycled)=={'normal':(True,True),'open':(False,False),'drop':(True,False)}[name]
    return dict(name=name,acquired=acquired,cycled=cycled,pairs=sorted(contacts),
                max_hold_rotation_deg=float(max(angle[hold])),last_supported_ms=int(np.flatnonzero(support)[-1]))


if __name__=='__main__':
    m=model()
    assert m.neq==5 and all(m.eq_type==mj.mjtEq.mjEQ_JOINT)
    assert m.joint('tool_free').type[0]==mj.mjtJoint.mjJNT_FREE and m.body_gravcomp[m.body('tool').id]==0
    np.testing.assert_allclose(m.opt.gravity,[0,0,-9.81])
    rows=[check(n) for n in ('normal','drop','open')]
    print(json.dumps(rows,indent=2))
