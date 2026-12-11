import os
from pathlib import Path

import numpy as np
import pytest

mj = pytest.importorskip("mujoco")

from dexdemo.planning.wa37_assets import dish_asset
from dexdemo.planning.wa37_c1_transit import joint_mapping
from dexdemo.planning.wa37_pickplace import CompetitionRig
from dexdemo.toolbox import Toolbox
from scripts.v04_arm_gpu_benchmark import model


@pytest.fixture(scope="module")
def rigs():
    root = os.environ.get("DEXDEMO_WORKER_C_ROOT")
    if not root or not (Path(root) / "generated/scene.xml").exists():
        pytest.skip("Worker C scene required")
    proxy = model()
    native = CompetitionRig(dish_asset("cup_1", "wall"), "storage_box_blue", proxy.hand)
    return native, proxy


def test_registry_rejects_stale_and_live_backend():
    box = Toolbox()
    try:
        args = dict(
            asset_ref={"version": "known"},
            grasp_id="new",
            receiver="any",
            scene_version="old",
        )
        assert box.call("pick_place", args)["reason_code"] == "StaleScene"
        assert (
            box.call("pick_place", dict(args, backend="hardware"))["reason_code"]
            == "UnknownBackend"
        )
        wrong = dict(
            id="wrong",
            action="rigid",
            timeout_s=60.0,
            goals=[
                dict(kind="inside", subject="cup_1", reference="other", unit="bool")
            ],
        )
        assert (
            box.call(
                "pick_place",
                dict(
                    args,
                    scene_version="known",
                    asset_ref={"version": "known", "instance": "cup_1"},
                    task_spec=wrong,
                ),
            )["reason_code"]
            == "TaskRegionMismatch"
        )
    finally:
        box.close()


def test_self_collision_layer_and_gpu_joint_frame(rigs):
    native, proxy = rigs
    m = native.model
    assert (m.geom_contype == 32).any()
    assert not native.blocked(native.data, allow_grasp=False)
    signs, offsets = joint_mapping(m, proxy.model)

    def local(d, base, flange):
        p = d.body(base)
        q = d.body(flange)
        r = p.xmat.reshape(3, 3).T
        return r @ (q.xpos - p.xpos), r @ q.xmat.reshape(3, 3)

    d = mj.MjData(m)
    for q in (native.data.qpos[native.arm_q], np.zeros(7)):
        d.qpos[native.arm_q] = q
        proxy.data.qpos[:7] = signs * q + offsets
        mj.mj_kinematics(m, d)
        mj.mj_kinematics(proxy.model, proxy.data)
        for a, b in zip(
            local(d, "right_base_link", "right_joint7_Link"),
            local(proxy.data, "base_link", "joint7_Link"),
        ):
            np.testing.assert_allclose(a, b, atol=1e-5, rtol=0)


def test_projected_box_must_contain_entire_cup(rigs):
    rig, _ = rigs
    d = mj.MjData(rig.model)
    d.qpos[:] = rig.data.qpos
    d.qpos[rig.object_start : rig.object_start + 3] = rig.target
    mj.mj_forward(rig.model, d)
    assert rig.fits(d)
    # The centre is still inside, while the rim now crosses the side wall.
    d.qpos[rig.object_start] += rig.model.site_size[rig.interior, 0] - 0.001
    mj.mj_forward(rig.model, d)
    assert not rig.fits(d)
