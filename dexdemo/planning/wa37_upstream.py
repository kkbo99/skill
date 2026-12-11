"""Bounded one-object, one-template CPU experiment using pinned Dexonomy operators."""
from hashlib import sha256
import importlib.util
import json
import logging
import os
from pathlib import Path
import random
import signal
import subprocess
import sys
from time import monotonic
from xml.etree import ElementTree as ET

from .wa37_grasp import BASE, read_source, storage

FILES = {"tmpl": ("convert_template", "d5ea3abdd8dbc99b5b401a8b6fadddb5b7d1093a008b02fd50471776c3b785a4"),
         "init": ("gen_init", "0411fcf466db105e1ee72b3cd295cd5a0f4774ac9c4d076cb1022560dc246708"),
         "grasp": ("gen_grasp", "9b6d7d64b636f770f1fc11fd7244601a7d853beed1e2e6a7ce6e08ad47625272"),
         "grasp_admm": ("gen_grasp_admm", "3b3694f12b0f78c80879c4d78fef841761c7166b7f9e672350c760a245b7b0f4"),
         "eval": ("eval_data", "4ba5932d05fc050251a97b77b5db5b9b73662f5db348dfb3cf447604a31daf2b")}
UPSTREAM = BASE / "third_party/Dexonomy"
BOX_CENTER = (0., 0., .0783)


OPPOSITION_COSINE = -.35


def contact_patches(candidate, hand, meshes, allowed_regions):
    import mujoco as mj
    import numpy as np
    import trimesh
    from scipy.spatial.transform import Rotation

    rot = Rotation.from_quat(candidate.xyzw).as_matrix()
    hand.d.qpos[:11] = hand.expand(candidate.controls)
    mj.mj_forward(hand.m, hand.d)
    kp, patches, normals = {}, {}, {}
    for contact in candidate.contacts:
        link = contact.link
        if allowed_regions is not None and (
                not link.endswith("_distal") or contact.region not in allowed_regions):
            continue
        mesh = meshes[link]
        body = hand.m.body(link).id
        body_rot = hand.d.xmat[body].reshape(3, 3)
        palm_point = rot.T @ (contact.point - np.asarray(candidate.position))
        point = body_rot.T @ (palm_point - hand.d.xpos[body])
        closest, dist, face = trimesh.proximity.closest_point_naive(mesh, [point])
        normal = mesh.face_normals[face[0]]
        expected = body_rot.T @ rot.T @ contact.inward
        if dist[0] > .002 or normal @ expected <= 0:
            if allowed_regions is not None:
                continue
            raise ValueError(f"ContactGeometryMismatch: {link} {dist[0]} {normal @ expected}")
        if allowed_regions is not None:
            if link in patches and patches[link]["distance_m"] <= dist[0]:
                continue
            # Each local surface normal must be expressed in the same O6 palm frame.
            normals[link] = body_rot @ normal
            patches[link] = dict(region=contact.region, distance_m=float(dist[0]),
                                 outward_alignment=float(normal @ expected))
        kp[link] = {"patch": np.r_[closest[0], normal].tolist()}
    dots = {}
    if "rh_thumb_distal" in normals:
        thumb = normals["rh_thumb_distal"]
        dots = {link: float(thumb @ normal / (np.linalg.norm(thumb) * np.linalg.norm(normal)))
                for link, normal in normals.items() if link != "rh_thumb_distal"}
    return kp, patches, dots


def prepare(run_dir, dish=None, seed=0):
    import mujoco as mj
    import numpy as np
    import trimesh
    import yaml
    from scipy.spatial.transform import Rotation
    from dexdemo.simulation.o6 import ROOT

    if dish is None:
        _, _, c, _, hand = read_source()
        template = "box21"
    else:
        from .wa37_assets import dish_fixture
        from .dexterous_grasp import DexterousGraspPlanner

        asset, pose = dish
        scene = dish_fixture(asset, pose)
        planner = DexterousGraspPlanner()
        hand = planner.hand
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "raw_anno").mkdir()
    xml = ET.parse(ROOT / "o6_right.xml")
    for mesh_file in xml.findall("asset/*[@file]"):
        mesh_file.set("file", str((ROOT / mesh_file.get("file")).resolve()))
    xml.write(run_dir / "right.xml")
    groups, skeleton, meshes = {}, {}, {}
    for idx in hand.geoms:
        body = hand.m.geom_bodyid[idx]
        link = hand.m.body(body).name
        mesh = trimesh.load(ROOT / f"meshes/collision/{link}_col.obj", force="mesh", process=False)
        meshes[link] = mesh
        lo, hi = mesh.bounds
        midpoint = (lo + hi) / 2
        start, end = midpoint.copy(), midpoint.copy()
        axis = np.argmax(hi - lo)
        start[axis], end[axis] = lo[axis], hi[axis]
        skeleton[link] = [np.r_[start, end].tolist()]
        groups.setdefault(link.split("_")[1], []).append(link)
    if dish is None:
        kp, _, _ = contact_patches(c, hand, meshes, None)
    else:
        ranked = planner.plan(scene, budget=8, seed=seed, orientation_search="side_access")
        inspected = []
        for c in ranked:
            kp, patches, dots = contact_patches(c, hand, meshes, scene.allowed_regions)
            inspected.append(dict(proposal=c.index, thumb_dot=dots))
            if dots and min(dots.values()) <= OPPOSITION_COSINE:
                break
        else:
            (run_dir / "template-rejections.json").write_text(json.dumps(inspected, indent=2))
            raise ValueError("NoOpposingTaskTemplate")
        template = f"{asset['instance']}_{asset['region']}_side_{c.index}"
        (run_dir / "template-profile.json").write_text(json.dumps(dict(
            template=template, asset=asset, object_pose=pose, proposal_budget=8, seed=seed,
            proposal=c.index, clearance_m=c.clearance, geometry_failures=c.failures,
            controls=dict(zip(hand.names, c.controls)), patches=patches, inspected=inspected,
            thumb_dot=dots, max_opposing_dot=OPPOSITION_COSINE), indent=2))
    for name, obj in (("body_group", {"body_group": list(groups.values())}),
                      ("keypoint", kp), ("skeleton", skeleton),
                      (f"raw_anno/{template}", {"qpos": hand.expand(c.controls).tolist(),
                                          "contact": {name: "patch" for name in kp}})):
        (run_dir / f"{name}.yaml").write_text(yaml.safe_dump(obj))
    if dish is None:
        mesh = trimesh.creation.box(extents=(.042,.042,.036))
        center = np.asarray(BOX_CENTER)
        position, orientation, mass, instance = center, [1.,0.,0.,0.], .05, "box"
        xml_root = ET.fromstring('<mujoco><asset><mesh name="object" file="object.obj"/></asset><worldbody><geom type="mesh" mesh="object"/></worldbody></mujoco>')
    else:
        body = ET.fromstring(scene.fixture_xml).find(".//body[@name='tool']")
        pieces = []
        xml_root = ET.fromstring("<mujoco><worldbody/></mujoco>")
        for geom in body.findall("geom"):
            size = np.fromstring(geom.get("size"),sep=" ")
            if geom.get("type") == "box":
                part=trimesh.creation.box(extents=2*size)
            elif geom.get("type") == "cylinder":
                part=trimesh.creation.cylinder(radius=size[0],height=2*size[1],sections=48)
            elif geom.get("type") == "ellipsoid":
                part=trimesh.creation.icosphere(subdivisions=3)
                part.apply_scale(size)
            else:
                raise ValueError("UnknownCollisionGeometry")
            # Use MuJoCo's compiled local geom poses, including Euler conventions.
            xml_root.find("worldbody").append(geom)
            pieces.append(part)
        local=mj.MjModel.from_xml_string(ET.tostring(xml_root,encoding="unicode"))
        for i,part in enumerate(pieces):
            T=np.eye(4)
            T[:3,:3]=Rotation.from_quat(np.roll(local.geom_quat[i],-1)).as_matrix()
            T[:3,3]=local.geom_pos[i]
            part.apply_transform(T)
        mesh=trimesh.util.concatenate(pieces)
        position=pose["position"]
        orientation=np.roll(pose["xyzw"],1)
        physical=mj.MjModel.from_xml_string(scene.fixture_xml)
        tool=physical.body("tool").id
        mass=float(physical.body_mass[tool])
        center=np.asarray(position)+Rotation.from_quat(pose["xyzw"]).apply(physical.body_ipos[tool])
        instance=asset["instance"]
    mesh.export(run_dir/"object.obj")
    ET.ElementTree(xml_root).write(run_dir/"object.xml")
    obj=dict(type="rigid_object", file_path="object.obj", xml_path="object.xml", scale=[1.,1.,1.],
             pose=[*position,*orientation], density=mass/mesh.volume)
    np.save(run_dir/"scene.npy",dict(scene_id=instance,scene={instance:obj},task={"obj_name":instance,"type":"force_closure"}))
    (run_dir/"object-profile.json").write_text(json.dumps(dict(center=center.tolist(),mass=mass,template=template)))



def stage(name, seed):
    import numpy as np
    from omegaconf import OmegaConf
    import torch

    config = UPSTREAM / "dexonomy/config"
    src, digest = FILES[name]
    path = UPSTREAM / f"dexonomy/op/{src}.py"
    if sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError("UpstreamSourceMismatch")
    qp = UPSTREAM / "dexonomy/qp/qp_single.py"
    if sha256(qp.read_bytes()).hexdigest() != "5de5484ed350aae6631fb410210b247a8eacdf7e4ac6d7052c8bfe88b4198d60":
        raise ValueError("UpstreamQPMismatch")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    op = OmegaConf.load(config / f"op/{name}.yaml")
    if name == "init":
        op.device = "cpu"
        op.epoch = 1
        op.object.update(dict(batch_size=1, n_cfg=1, n_init_point=32, n_init_inplane=2,
                              cfg_path=str(Path("scene.npy").resolve())))
        op.filter.general.n_final = 1
    profile=json.loads(Path("object-profile.json").read_text())
    cfg = OmegaConf.merge(OmegaConf.load(config / "base.yaml"), dict(
        op=op, op_name=name, hand_name="o6", hand={"xml_path": str(Path("right.xml").resolve())},
        obj_mass=profile["mass"], n_worker=1, tmpl_name=profile.get("template", "box21"), tmpl_upd_mode="disabled", skip_done=False,
        save_dir="data", raw_anno_dir="raw_anno", init_tmpl_dir="init_tmpl", hand_kp_path="keypoint.yaml",
        hand_bgroup_path="body_group.yaml", hand_skt_path="skeleton.yaml"))
    Path(cfg.log_dir).mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.DEBUG if name in ("init", "grasp", "grasp_admm") else logging.INFO)
    logging.getLogger("trimesh").setLevel(logging.WARNING)
    # Load a single operator without eager imports of USD/visualization operators.
    sys.path.insert(0, str(UPSTREAM))
    spec = importlib.util.spec_from_file_location(src, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if name == "init":
        # Upstream unconditionally requests a CUDA stream, even for CPU tensors.
        # Warp's CPU launch uses its synchronous default stream.
        import warp as wp
        def cpu_stream(device):
            if torch.device(device).type != "cpu":
                raise ValueError("CPU-only stage")
            return None
        wp.set_device("cpu")
        wp.stream_from_torch = cpu_stream
    if name in ("grasp", "grasp_admm"):
        from .wa37_o6 import install_squeeze_adapter
        install_squeeze_adapter(np.array(profile["center"]))
    getattr(module, "operate_" + name)(cfg)


def run(backend, seed, run_id, dish=None):
    directory = (storage() / run_id).resolve()
    prepare(directory, dish, seed)
    optimize = "grasp_admm" if backend == "grasp_admm" else "grasp"
    results = []
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    # Normalize caller paths before changing the working directory.
    paths = [str(Path(p).resolve()) for p in env.get("PYTHONPATH", "").split(os.pathsep) if p]
    env["PYTHONPATH"] = os.pathsep.join([str(BASE), *paths])
    deadline = monotonic() + 90
    reason = "NoUpstreamCandidate"
    for name, output in (("tmpl", "init_tmpl"), ("init", "data/init_data"),
                         (optimize, "data/grasp_data"), ("eval", "data/succ_grasp")):
        with (directory / f"{name}.log").open("wb") as log:
            proc = subprocess.Popen([sys.executable, "-m", __name__, name, str(seed)],
                                    cwd=directory, env=env, stdout=log, stderr=subprocess.STDOUT,
                                    start_new_session=True)
            try:
                status = proc.wait(timeout=max(.01, deadline-monotonic()))
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
                status = -9
        artifacts = sorted((directory / output).rglob("*.npy"))
        log_text = (directory / f"{name}.log").read_text(errors="replace")
        gate_message = next((line.split("grasp required:", 1)[1].strip()
                             for line in log_text.splitlines() if "grasp required:" in line), None)
        filter_lines = [line for line in log_text.splitlines()
                        if any(word in line for word in (" filtering remain ", " collision hh ",
                               " collision ho ", " no contact", " required: ", " bad QP error ", " qpos limit"))]
        results.append(dict(stage=name, exit_code=status, artifacts=len(artifacts),
                            source_sha256=FILES[name][1], missing_required_contacts=gate_message,
                            filter_diagnostics=filter_lines))
        if status or len(artifacts) != 1:
            if status == -9:
                reason = "StageTimeout"
            elif gate_message:
                reason = "MissingRequiredContacts"
            elif status or "Traceback (most recent call last)" in log_text:
                reason = "UpstreamStageFailed"
            else:
                reason = "NoUpstreamCandidate"
            break
    candidates = []
    if len(results) == 4 and results[-1]["artifacts"] == 1 and not results[-1]["exit_code"]:
        # Only artifacts from this invocation of trusted upstream code are eligible.
        import numpy as np
        candidate = np.load(artifacts[0], allow_pickle=True).item()
        from dexdemo.simulation.o6_grasp import O6Grasp
        hand = O6Grasp()
        commands = {}
        for key in ("pregrasp_qpos", "grasp_qpos", "squeeze_qpos"):
            poses = np.atleast_2d(candidate[key])
            if poses.shape[1] != 18 or not np.isfinite(poses).all():
                raise ValueError("InvalidUpstreamPose")
            named = []
            for pose in poses:
                q = pose[7:]
                u = q[hand.drivers]
                if not np.allclose(hand.expand(u), q, atol=.02, rtol=0):
                    raise ValueError("UpstreamLinkageViolation")
                named.append(dict(zip(hand.names, map(float, u))))
            commands[key] = named
        candidates.append(dict(grasp_id=f"{run_id}/0", validation_level="generated",
                               backend=backend, upstream_eval=True, hand_poses=commands,
                               grasp_pose_world_wxyz=candidate["grasp_qpos"][0][:7].tolist(),
                               evidence_sha256=sha256(artifacts[0].read_bytes()).hexdigest()))
    result = dict(ok=bool(candidates), run_id=run_id, backend=backend, seed=seed,
                  candidates=candidates, stages=results, reason_code="Generated" if candidates else reason)
    (directory / "report.json").write_text(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    stage(sys.argv[1], int(sys.argv[2]))
