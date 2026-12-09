import numpy as np
import pytest

pytest.importorskip("mujoco")
from scripts.p4a3.bench import observation, evaluate
from scripts.p4a3.controller import Controller
from scripts.p4a3.freeze import ROOT
from scripts.p4a3.suite import OUT
import json


@pytest.mark.skipif(not (ROOT / "rgb/normal.png").is_file(), reason="P4-A3 archived RGB frame missing")
def test_rgb_does_not_need_scene_labels():
    assert np.allclose(observation("normal","rgb",{}),[.004,0,0],atol=.001)


def test_tracking_alone_cannot_trigger_lift():
    c = Controller(np.zeros(6),np.ones(6)*.1,"normal")
    c.transition("close",0)
    for i in range(920):
        c.update(i,dict(force=0,links=0,tracking=0,coupling=0))
    assert c.reason=="no_stable_contacts" and "lift" not in c.events


def test_early_contact_disallows_close():
    c = Controller(np.zeros(6),np.ones(6)*.1,"normal")
    c.transition("approach",0)
    c.update(3,dict(force=.1,wrist=.1))
    assert c.state=="abort" and "close" not in c.events


def test_slip_and_linkage_limits():
    if not all((OUT / name).is_file() for name in ("results.json", "rgb_normal.npz")):
        pytest.skip("P4-A3 archived result and trace missing")
    rows = json.loads((OUT/"results.json").read_text())
    row = next(r for r in rows if r["source"]=="rgb" and r["name"]=="normal")
    e = row["events"]
    with np.load(OUT/"rgb_normal.npz") as data:
        a = dict(data)
    assert evaluate(a,e)["success"]
    a["relative"][e["hold"]] = a["relative"][e["lift"]]+[.00501,0,0]
    a["coupling"][e["lift"]] = .02001
    assert {"slip","coupling"}<=set(evaluate(a,e)["failed"])
