"""Read vendor configuration as data only. Never load SDK code."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile
from xml.etree import ElementTree as ET

import mujoco
import numpy as np

from dexdemo.simulation.arm_o6 import URDF, build_xml, validate


def audit(folder):
    rar = folder / "7NNaxis_arm.rar"
    sdk = folder / "forcerobot-customer-sdk-v1.0-main.zip"
    with ZipFile(sdk) as archive:
        def config(name):
            return json.loads(archive.read(f"{sdk.stem}/config/{name}.json"))
        devices = config("devices")["arms"]
        mdh = config("mdh")["arms"]
        params = config("parameter")["shared"]["joints"]
        header = archive.read(f"{sdk.stem}/include/forcerobot_sdk.h").decode()
        if "measured_q_deg" not in header or "关节角 deg" not in header:
            raise ValueError("SDK joint unit contract changed")
    rows = []
    for i, joint in enumerate(ET.parse(URDF).findall("joint")):
        limits = params[i]["limits"]
        bounds = [float(joint.find("limit").get(k)) for k in ("lower", "upper")]
        rows.append(dict(name=joint.get("name"), axis=joint.find("axis").get("xyz"),
                         origin_rpy_rad=joint.find("origin").get("rpy"),
                         urdf_rad=bounds, urdf_deg=np.rad2deg(bounds).tolist(),
                         sdk_deg=[limits["soft_min_deg"], limits["soft_max_deg"]],
                         encoder_sign=[a["conversion"]["joints"][i]["encoder_sign"] for a in devices],
                         mdh_offset_rad=[a["mdh"][i]["theta_offset_rad"] for a in mdh]))
    return dict(sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (rar, sdk, URDF)},
                joints=rows, sdk_to_urdf_sign=None, sdk_to_urdf_zero=None,
                mount_calibrated=False, sdk_base=[a["base"] for a in mdh])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--downloads", type=Path, default=Path.home() / "Downloads")
    parser.add_argument("--xml", type=Path)
    args = parser.parse_args()
    report = audit(args.downloads)
    xml = build_xml()
    report["mujoco"] = mujoco.__version__
    report["validation"] = validate(mujoco.MjModel.from_xml_string(xml))
    if args.xml:
        args.xml.write_text(xml)
    print(json.dumps(report, indent=2))
