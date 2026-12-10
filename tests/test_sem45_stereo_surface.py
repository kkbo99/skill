from dataclasses import replace

import numpy as np
import pytest

from dexdemo.perception.geometry import reconstruct
from dexdemo.perception.rgbd import RGBDFrame
from dexdemo.perception.stereo_surface import cross_view_support


def test_cross_view_support_records_occlusion_and_disagreement():
    mask = np.ones((1,5), bool)
    frame = RGBDFrame(np.zeros((1,5,3),np.uint8), np.ones((1,5)), mask,
                      np.eye(3),np.eye(4),"fixed","world","sim",0,0,0,"scene")
    raw = reconstruct(frame,mask)
    other = replace(frame,camera="oblique",depth_m=np.array([[1.,.97,1.03,1.,np.nan]]),
                    valid=np.array([[True,True,True,True,False]]))
    visible = np.array([[True,True,True,False,True]])
    surface,reasons,_ = cross_view_support(raw,other,visible,.003)
    assert reasons.tolist() == ["supported","foreground_occluded","behind_sample","other_instance","outside_or_no_depth"]
    assert surface.uv.tolist() == [[0,0]]
    assert mask.all()
    with pytest.raises(ValueError,match="different scenes"):
        cross_view_support(raw,replace(other,scene_version="other"),visible,.003)
    with pytest.raises(ValueError,match="aligned"):
        cross_view_support(raw,other,visible[:,:2],.003)
