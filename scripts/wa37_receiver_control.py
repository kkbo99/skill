"""Isolated passive landing controls using the exact C1 collision surfaces."""

import argparse
import json
from pathlib import Path
import os
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
from dexdemo.planning.wa37_assets import dish_asset, dish_fixture
from scripts.wa37_replay import replay


def run(output):
    output.mkdir(parents=True, exist_ok=False)
    src = ET.parse(Path(os.environ["DEXDEMO_WORKER_C_ROOT"]) / "generated/scene.xml")
    receiver = "storage_box_blue"
    results = []
    for case, x in (("inside", 0.0), ("outside", 0.2)):
        a = dish_asset("cup_1", "wall")
        pose = {**a["source_world_pose"], "position": [0.425 + x, 0.53, 0.766]}
        fixture = ET.fromstring(dish_fixture(a, pose).fixture_xml)
        fixture.insert(0, src.find("option"))
        default = ET.Element("default")
        default.append(src.find("./default/geom"))
        fixture.insert(0, default)
        world = fixture.find("worldbody")
        world.find("geom").set("pos", "0 0 .75")
        container = src.find(f".//body[@name='{receiver}']")
        for geom in list(container.findall("geom")):
            if geom.get("contype") == "0":
                container.remove(geom)
        world.append(container)
        m = mj.MjModel.from_xml_string(ET.tostring(fixture, encoding="unicode"))
        m.opt.timestep = 0.001
        d = mj.MjData(m)
        mj.mj_forward(m, d)
        model = output / (case + ".mjb")
        mj.mj_saveModel(m, str(model), None)
        rows = []
        for i in range(1001):
            if i:
                mj.mj_step(m, d)
                mj.mj_forward(m, d)
            rows.append((d.time, d.qpos.copy(), d.qvel.copy(), d.ctrl.copy()))
        arrays = dict(
            zip(("time_s", "qpos", "qvel", "ctrl"), map(np.asarray, zip(*rows)))
        )
        arrays.update(
            phase=np.repeat("settled", len(rows)),
            target_xyz=np.array([0.425, 0.53, 0.754]),
            receiver_geom=receiver + "_floor",
            receiver_site=receiver + "_interior",
            object_body="tool",
            object_joint="tool_free",
        )
        trace = output / (case + ".npz")
        np.savez_compressed(trace, **arrays)
        audit = replay(model, trace, output / (case + ".mp4"))
        if audit["stable_receiver_release"] != (case == "inside"):
            raise ValueError((case, audit))
        results.append(
            dict(case=case, scope="isolated_passive_receiver_control", audit=audit)
        )
    (output / "report.json").write_text(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    print(run(p.parse_args().output))
