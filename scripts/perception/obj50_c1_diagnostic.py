"""Evaluator-only replay of the two frozen SEM44 C1 cameras on MuJoCo 3.3.7."""
import argparse
import hashlib
import json
import platform
from pathlib import Path

import cv2
import mujoco as mj
import numpy as np
from OpenGL import GL

from dexdemo.perception.rgbd import load_observation

CAMERAS = (("00-fixed", "third_top"), ("00-wrist", "third_oblique"))
SCENE = "e1d05d3ebed04962e07792f2522d6755d19e4e8995feb6d4e79a6c9618497cc1"
BUILD = "9f9f8de0fa74b51076ee057275fdcd74924040abbfcf717a83c760560ea1fa3c"
KEYS = ("a44fe36f0c8cc18ea616f7457b1a030ee31590006359d3a0e76a38ec1ddd4804",
        "d85b1e645dd4e54856cea1df9a033f06693b3f32503bed61692729e8ac69f858")


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def ray_depth(model, data, flex, frame):
    """Rasterize ray / zero-thickness simulation triangle intersections at pixel centers."""
    if model.flex_dim[flex] != 2:
        raise ValueError("expected triangle elements")
    start = model.flex_elemdataadr[flex]
    size = model.flex_elemnum[flex] * 3
    faces = model.flex_elem[start:start + size].reshape(-1, 3) + model.flex_vertadr[flex]
    return ray_triangles(data.flexvert_xpos[faces], frame)


def ray_triangles(triangles, frame):
    transform = frame.T_base_optical
    optical = (triangles - transform[:3, 3]) @ transform[:3, :3]
    target = np.full(frame.valid.shape, np.inf)
    h, w = target.shape
    for xyz in optical:
        if (xyz[:, 2] <= 0).any():
            raise ValueError("C1 diagnostic requires geometry in front of camera")
        uv = xyz @ frame.K.T
        p = uv[:, :2] / uv[:, 2:]
        x0, y0 = np.maximum(np.ceil(p.min(axis=0)).astype(int), 0)
        x1, y1 = np.minimum(np.floor(p.max(axis=0)).astype(int), [w - 1, h - 1])
        if x0 > x1 or y0 > y1:
            continue
        u, v = np.meshgrid(np.arange(x0, x1 + 1), np.arange(y0, y1 + 1))
        basis = (p[1:] - p[0]).T
        if abs(np.linalg.det(basis)) < 1e-10:
            continue
        a, b = np.linalg.inv(basis) @ np.stack([u.ravel() - p[0, 0], v.ravel() - p[0, 1]])
        weights = np.array([1 - a - b, a, b])
        z = np.full(a.shape, np.inf)
        hit = weights.min(axis=0) >= 0
        z[hit] = 1 / ((1 / xyz[:, 2]) @ weights[:, hit])
        patch = target[y0:y1 + 1, x0:x1 + 1]
        np.minimum(patch, z.reshape(patch.shape), out=patch)
    return target


def ordinary_depth(renderer, near, far):
    # MuJoCo 3.3.7 GLFW backend, same reverse-Z convention as Renderer.render.
    if int(renderer._mjr_context.readDepthMap) != int(mj.mjtDepthMap.mjDEPTH_ZEROFAR):
        raise ValueError("unsupported depth mapping")
    buffer = np.empty((500, 800), np.float32)
    mj.mjr_readPixels(None, buffer, renderer._rect, renderer._mjr_context)
    n, f = np.float32(near), np.float32(far)
    c = np.float32(-.5) * (-(f + n) / (f - n)) - np.float32(.5)
    d = np.float32(-.5) * (-np.float32(2) * f * n / (f - n))
    return d / (buffer[::-1].astype(float) + c)


def stats(pixel_mask, truth, stock, ordinary, table):
    hit = pixel_mask & np.isfinite(truth)
    result = dict(pixels=int(pixel_mask.sum()), ray_hits=int(hit.sum()),
                  segmented_table_pixels=int(table[pixel_mask].sum()))
    for name, image in (("stock", stock), ("ordinary", ordinary)):
        err = np.abs(image[hit] - truth[hit]) * 1000
        result[name + "_abs_mm_p50_p95"] = np.percentile(err, [50, 95]).tolist() if err.size else None
    return result


def diagnose(scene, capture, keys, out):
    manifest = scene.with_name("build_manifest.json")
    if (mj.__version__, checksum(scene), checksum(manifest)) != ("3.3.7", SCENE, BUILD):
        raise ValueError("C1 source or MuJoCo version mismatch")
    for rel, expected in json.loads(manifest.read_bytes())["sha256"].items():
        path = (manifest.parent / rel).resolve()
        if not path.is_relative_to(manifest.parent.parent.resolve()) or checksum(path) != expected:
            raise ValueError("asset mismatch")
    out.mkdir(parents=True, exist_ok=False)
    model = mj.MjModel.from_xml_path(str(scene))
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    options = mj.MjvOption()
    options.geomgroup[3:] = 0
    near = model.vis.map.znear * model.stat.extent
    far = model.vis.map.zfar * model.stat.extent
    cloth = mj.mj_name2id(model, mj.mjtObj.mjOBJ_FLEX, "cloth")
    report = dict(mujoco=mj.__version__, platform=platform.platform(), scene=SCENE, build=BUILD,
                  geomgroup=options.geomgroup.tolist(), flexgroup=options.flexgroup.tolist(),
                  vis_flags=options.flags.tolist(), near=near, far=far, time=data.time,
                  cloth_rgba=model.flex_rgba[cloth].tolist(), qpos=hashlib.sha256(data.qpos.tobytes()).hexdigest(),
                  libraries={p.name: checksum(p) for p in Path(mj.__file__).parent.rglob("*")
                             if p.is_file() and (p.name.endswith(".dylib") or p.name.startswith("libmujoco.so"))},
                  views={})
    for (view, camera), key_sha in zip(CAMERAS, KEYS):
        file = view + ".npz"
        obs = capture / "observations/worker_c_c1" / file
        frame = load_observation(obs)
        if checksum(keys / file) != key_sha:
            raise ValueError("mask digest mismatch")
        with np.load(keys / file) as key:
            if str(key["observation_sha256"]) != checksum(obs):
                raise ValueError("detached mask")
            mask = key["instances"].astype(bool)
        with mj.Renderer(model, 500, 800) as renderer:
            renderer.update_scene(data, camera=camera, scene_option=options)
            start = renderer.scene.flexfaceadr[cloth]
            count = renderer.scene.flexfaceused[cloth]
            # The visual skin has finite thickness. Grade its nearest face separately
            # from the zero-thickness simulation mid-surface.
            triangles = renderer.scene.flexface.reshape(-1, 3, 3)[start:start + count]
            visual_reference = ray_triangles(triangles, frame)
            rgb = renderer.render()
            normal = ordinary_depth(renderer, near, far)
            flags = renderer.scene.flags.copy()
            segmented = flags.copy()
            segmented[[int(mj.mjtRndFlag.mjRND_SEGMENT), int(mj.mjtRndFlag.mjRND_IDCOLOR)]] = 1
            renderer.enable_depth_rendering()
            stock = renderer.render()
            renderer.enable_segmentation_rendering()
            seg = renderer.render()
            meta = dict(gl=[GL.glGetString(k).decode() for k in (GL.GL_VENDOR, GL.GL_RENDERER, GL.GL_VERSION)],
                        read_depth_map=int(renderer._mjr_context.readDepthMap),
                        flexfaceused=renderer.scene.flexfaceused.tolist(),
                        ordinary_flags=flags.tolist(), stock_and_seg_flags=segmented.tolist(),
                        flex_geoms=[[g.objtype, g.objid, g.segid, g.category, g.rgba.tolist()]
                                    for g in renderer.scene.geoms[:renderer.scene.ngeom]
                                    if g.objtype == mj.mjtObj.mjOBJ_FLEX])
            # A/B/A: skin buffers already contain this exact fixed state. Skip ONLY
            # their repeated upload on pass B; leave all visual geometries in the scene.
            # This intervention cannot be used on an advancing simulation.
            skins = renderer.scene.nskin
            try:
                renderer.scene.nskin = 0
                skipped_seg = renderer.render()
                renderer.enable_depth_rendering()
                skipped_stock = renderer.render()
            finally:
                renderer.scene.nskin = skins
            renderer.enable_segmentation_rendering()
            if not np.array_equal(renderer.render(), seg):
                raise ValueError("skin-upload intervention did not reverse")
            # Capture-only intervention: translate the rendered cloth vertices by 5 cm.
            # Refresh the visual scene from the same model/data; never integrate dynamics.
            first = model.flex_vertadr[cloth]
            vertices = data.flexvert_xpos[first:first + model.flex_vertnum[cloth]]
            original = vertices.copy()
            try:
                vertices[:, 2] += .05
                renderer.update_scene(data, camera=camera, scene_option=options)
                lifted_seg = renderer.render()
                renderer.enable_depth_rendering()
                lifted_stock = renderer.render()
                lifted_reference = ray_depth(model, data, cloth, frame)
            finally:
                vertices[:] = original
        if not np.array_equal(stock[frame.valid], frame.depth_m[frame.valid]):
            raise ValueError("stock depth differs from archived valid pixels")
        with np.load(capture / "oracle/worker_c_c1" / file, allow_pickle=False) as oracle:
            if not np.array_equal(seg, oracle["labels"]):
                raise ValueError("segmentation differs from frozen export")
        reference = ray_depth(model, data, cloth, frame)
        table = (seg[..., 1] == mj.mjtObj.mjOBJ_GEOM) & (seg[..., 0] == model.geom("tabletop").id)
        skipped_table = (skipped_seg[..., 1] == mj.mjtObj.mjOBJ_GEOM) & (skipped_seg[..., 0] == model.geom("tabletop").id)
        inside = cv2.erode(mask.astype("uint8"), np.ones((3, 3), np.uint8)).astype(bool)
        raw = out / file
        np.savez_compressed(raw, rgb=rgb, stock=stock, ordinary=normal, segmentation=seg,
                            ray_depth=reference, visual_ray=visual_reference, color_mask=mask, skipped_seg=skipped_seg, skipped_stock=skipped_stock, lifted_seg=lifted_seg, lifted_stock=lifted_stock, lifted_ray=lifted_reference)
        report["views"][camera] = dict(**meta, interior=stats(inside, reference, stock, normal, table),
            contour=stats(mask & ~inside, reference, stock, normal, table), raw_sha256=checksum(raw),
            observation_sha256=checksum(obs), key_sha256=key_sha,
            visual_interior=stats(inside, visual_reference, skipped_stock, normal, skipped_table),
            visual_contour=stats(mask & ~inside, visual_reference, skipped_stock, normal, skipped_table),
            nskin=skins, cloth_radius_m=float(model.flex_radius[cloth]),
            skip_upload_interior=stats(inside, reference, skipped_stock, normal,
                                       (skipped_seg[..., 1] == mj.mjtObj.mjOBJ_GEOM) &
                                       (skipped_seg[..., 0] == model.geom("tabletop").id)),
            skip_upload_contour=stats(mask & ~inside, reference, skipped_stock, normal,
                                      (skipped_seg[..., 1] == mj.mjtObj.mjOBJ_GEOM) &
                                      (skipped_seg[..., 0] == model.geom("tabletop").id)),
            skip_upload_interior_flex=int(np.count_nonzero(inside & (skipped_seg[..., 1] == mj.mjtObj.mjOBJ_FLEX)
                                                         & (skipped_seg[..., 0] == cloth))),
            skip_upload_contour_flex=int(np.count_nonzero((mask & ~inside) & (skipped_seg[..., 1] == mj.mjtObj.mjOBJ_FLEX)
                                                         & (skipped_seg[..., 0] == cloth))),
            lifted_ray_pixels=int(np.isfinite(lifted_reference).sum()),
            lifted_segment_flex_pixels=int(np.count_nonzero((lifted_seg[..., 1] == mj.mjtObj.mjOBJ_FLEX)
                                                             & (lifted_seg[..., 0] == cloth))),
            lifted_abs_mm_p50_p95=np.percentile(np.abs(lifted_stock - lifted_reference)[
                np.isfinite(lifted_reference)] * 1000, [50, 95]).tolist())
    (out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("scene", "capture", "keys", "out"):
        parser.add_argument(argument, type=Path)
    diagnose(**vars(parser.parse_args()))
