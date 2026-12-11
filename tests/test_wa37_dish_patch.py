import os
from pathlib import Path

import mujoco as mj
import numpy as np
import pytest

from scripts.wa37_cup_wall import patch_faces
from scripts.wa37_dish_patch import PATCHES


@pytest.mark.parametrize("obj", PATCHES)
def test_targets_lie_on_opposite_faces_of_native_geometry(obj):
    root = Path(os.getenv("DEXDEMO_WORKER_C_ROOT", Path.home() / "Downloads/worker_c_c1"))
    xml = root / "generated/scene.xml"
    if not xml.exists():
        pytest.skip("C1 scene unavailable")
    m = mj.MjModel.from_xml_path(str(xml))
    d = mj.MjData(m)
    mj.mj_resetDataKeyframe(m, d, m.key("home").id)
    mj.mj_forward(m, d)
    patch, seeds = PATCHES[obj]
    g = m.geom(patch).id
    axis = 0 if obj == "spoon_1" else 1
    assert len(seeds) == 2
    for depth, _ in seeds:
        center, normal, faces = patch_faces(m, d, m.body(obj).id, patch, depth, obj == "spoon_1")
        local = (faces - d.geom_xpos[g]) @ d.geom_xmat[g].reshape(3, 3)
        np.testing.assert_allclose(np.sort(local[:, axis]), [-m.geom_size[g, axis], m.geom_size[g, axis]])
        assert np.all(np.abs(local) <= m.geom_size[g] + 1e-10)
        np.testing.assert_allclose((faces[0] - faces[1]) / (2*m.geom_size[g, axis]), normal, atol=1e-12)
        np.testing.assert_allclose(center, np.mean(faces, axis=0))
