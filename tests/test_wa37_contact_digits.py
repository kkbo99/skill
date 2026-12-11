"""Digit counts on the two supported O6 naming schemes, with measured contact forces."""
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.mark.parametrize("prefix", ["rh", "right"])
@pytest.mark.parametrize(("links", "expected"), [
    (["hand_base_link"], 0),
    (["hand_base_link", "index_distal"], 1),
    (["thumb_distal", "index_distal", "middle_distal", "ring_distal", "pinky_distal"], 5),
    (["ring_proximal", "ring_distal"], 1),
])
def test_loaded_digits_exclude_palm_and_count_distinct_fingers(prefix, links, expected):
    mj = pytest.importorskip("mujoco")
    from dexdemo.simulation.grasp_validation import contact_sample

    pads = "".join(
        f'<body name="{prefix}_{link}" pos="{i * .03} 0 0">'
        f'<geom name="pad_{i}" type="sphere" size=".01"/></body>'
        for i, link in enumerate(links)
    )
    xml = f"""<mujoco><worldbody>{pads}
        <body name="target" pos="{.015 * (len(links) - 1)} 0 .0185"><freejoint/>
        <geom name="target" type="box" size=".09 .02 .01" mass=".1"/></body>
        </worldbody></mujoco>"""
    m = mj.MjModel.from_xml_string(xml)
    d = mj.MjData(m)
    mj.mj_forward(m, d)
    obj = m.geom("target").id
    pads = {m.geom(f"pad_{i}").id for i in range(len(links))}
    rig = SimpleNamespace(model=m, data=d, hand_geoms=pads, object_geoms={obj}, allowed={obj})
    digits, _, load, _, _, records = contact_sample(rig, 0)
    assert len(records) == len(links) and np.min(np.asarray(records)[:, 9]) > .0001
    assert load > 0 and digits == expected
