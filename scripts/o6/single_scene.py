"""Small smoke scene from the first complete official DGN_2k bottle, not the benchmark split."""
import hashlib
import json
from pathlib import Path
import sys
import tarfile

import numpy as np


def prepare(root):
    source = root / "datasets/BODex-parts/0"
    if hashlib.sha256(source.read_bytes()).hexdigest() != "f413ec09d09b4eafb3c9dfe657f67ad88876d1026dbaa4d19f47dc49e6a3d26d":
        raise ValueError("wrong DGN_2k first 4 MiB")
    name = "core_bottle_523cddb320608c09a37f3fc191551700"
    obj = root / "smoke" / name
    prefix = "DGN_2k/processed_data/" + name + "/"
    with tarfile.open(source, "r|gz") as tar:
        for entry in tar:
            if entry.name.startswith(prefix) and entry.isfile():
                path = obj / entry.name[len(prefix):]
                if not path.resolve().is_relative_to(obj.resolve()):
                    raise ValueError("unsafe path")
                path.parent.mkdir(exist_ok=True, parents=True)
                path.write_bytes(tar.extractfile(entry).read())
            elif (obj / "info/tabletop_pose.json").exists() and not entry.name.startswith(prefix):
                break
    low, high = json.loads((obj / "info/tabletop_scale.json").read_text())[0]
    # Test-design choice within the published asset interval, unrelated to O6 calibration.
    size = low + (high - low) / 4
    scene = dict(type="rigid_object", scale=[size]*3, pose=[0., 0., 0., 1., 0., 0., 0.],
                 file_path=str(obj / "mesh/simplified.obj"), info_path=str(obj / "info/simplified.json"),
                 urdf_path=str(obj / "urdf/coacd.urdf"), xml_path=str(obj / "urdf/coacd.xml"))
    out = root / "smoke/scene_cfg" / name / "floating"
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "bottle.npy", dict(scene_id="bottle", scene={"bottle": scene},
                                     task={"obj_name": "bottle", "type": "force_closure"}))
    print(json.dumps(scene))


if __name__ == "__main__":
    prepare(Path(sys.argv[1]).resolve())
