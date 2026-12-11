"""Recover raw hit and native free-ray contributors for a reviewed map cell."""
import argparse
from pathlib import Path

import numpy as np

from dexdemo.perception.occupancy import OccupancyConfig, ScanView, clearance_m, prepare_scan
from dexdemo.perception.octomap_backend import OctomapBackend
from dexdemo.perception.rgbd import load_observation
from scripts.perception.sem45_publish import write


def sample(frame, xyz):
    optical = (xyz-frame.T_base_optical[:3,3]) @ frame.T_base_optical[:3,:3]
    projected = frame.K @ optical
    uv = np.floor(projected[:2]/projected[2]+.5).astype(int)
    u,v = uv
    measured = None
    if optical[2]>0 and 0<=v<frame.valid.shape[0] and 0<=u<frame.valid.shape[1] and frame.valid[v,u]:
        measured = float(frame.depth_m[v,u])
    return dict(uv=uv.tolist(), predicted_z_m=float(optical[2]), measured_z_m=measured,
                delta_m=None if measured is None else measured-float(optical[2]))


def intersects(origin, ends, lo, hi):
    direction = ends-origin
    parallel = direction == 0
    denom = np.where(parallel, 1., direction)
    first, last = (lo-origin)/denom, (hi-origin)/denom
    near = np.where(parallel,-np.inf,np.minimum(first,last)).max(axis=1)
    far = np.where(parallel,np.inf,np.maximum(first,last)).min(axis=1)
    return ((np.maximum(near,0) <= np.minimum(far,1))
            & ~np.any(parallel & ((origin<lo)|(origin>hi)),axis=1))


def audit(folder, output, key):
    config = OccupancyConfig()
    backend = OctomapBackend(config.resolution_m)
    frames = [load_observation(folder/f"00-{cam}.npz") for cam in ("fixed","wrist")]
    lo = np.asarray(key)*config.resolution_m
    hi = lo+config.resolution_m
    center = (lo+hi)/2
    out = {}
    for frame,other in (frames,frames[::-1]):
        origin,hits,ends,free_depth,_,_ = prepare_scan(ScanView(frame),config,True)
        free, occupied = backend.scan(origin,hits,ends)
        evidence = []
        for point in hits[np.all(np.floor(hits/config.resolution_m)==key,axis=1)]:
            evidence.append(dict(xyz_m=point.tolist(),source=sample(frame,point),other=sample(other,point)))
        rays = []
        for end in ends[intersects(origin,ends,lo,hi)]:
            keys,_ = backend.scan(origin,np.empty((0,3)),end[None,:])
            if tuple(key) in keys:
                rays.append(dict(shortened_end_m=end.tolist(),source=sample(frame,end)))
        c = sample(frame,center)
        u,v = c["uv"]
        c["usable_depth_for_free_m"] = float(free_depth[v,u]) if np.isfinite(free_depth[v,u]) else None
        out[frame.camera] = dict(origin_m=origin.tolist(),hits=evidence,free_rays=rays,center=c,
                                 native_free=tuple(key) in free,native_occupied=tuple(key) in occupied)
    write(output,dict(key=key, lo_m=lo.tolist(), hi_m=hi.tolist(), center_m=center.tolist(),
                      clearance_m=clearance_m(config),cameras=out))


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("capture",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--key",type=int,nargs=3,required=True)
    a=p.parse_args()
    audit(a.capture,a.output,a.key)
