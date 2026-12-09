from .search import *
def test(args):
    idx,x,target=args
    m=model()
    gaps=[]
    grip=[]
    angles=[]
    shift=[]
    for i,d in run(m,x,6200,20,pulse=target-x[7]):
        if i==1100:
            ref=d.qpos[12:19].copy()
            ref[2]-=d.qpos[0]
        if i>=1100:
            angles.append(114.59156*np.arccos(min(1,abs(ref[3:]@d.qpos[15:19]))))
            shift.append(1000*np.linalg.norm(d.qpos[12:15]-[0,0,d.qpos[0]]-ref[:3]))
            grip.append(len(set(b for a,b,f,g in info(m,d) if a=='grip' and b.startswith('rh_') and f>.001)))
        if i>=4800:
            gaps.append(1000*np.linalg.norm(d.site('left_inner').xpos-d.site('right_inner').xpos))
    return dict(idx=idx,target=target,min_gap=min(gaps),end_gap=gaps[-1],max_slip=max(shift),max_rotation=max(angles),min_links=min(grip))

if __name__=='__main__':
    rows=json.loads((OUT/'search.json').read_text())
    jobs=[(i,r['x'],t) for i,r in enumerate(rows[:24]) for t in (.635,.645,.655,.665)]
    with Pool(5) as pool:
        results=pool.map(test,jobs,chunksize=1)
    (OUT/'press.json').write_text(json.dumps(results,indent=2))
    print([r for r in results if r['min_links']>=2 and r['min_gap']<10 and r['max_rotation']<12][:10])
