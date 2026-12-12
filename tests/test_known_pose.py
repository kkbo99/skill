import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from dexdemo.perception.known_pose import KnownShape, PosePolicy, fit, locate, pose_difference, transform
from dexdemo.perception.rgbd import RGBDFrame


def boxes(*items):
    vertices, faces = [], []
    quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    for centre, half in items:
        start = len(vertices)
        vertices += [np.array(centre) + np.array(half) * [x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]
        for a, b, c, d in quads:
            faces += [(start + a, start + b, start + c), (start + a, start + c, start + d)]
    return np.array(vertices), np.array(faces)


# A carton with a tall block at one end, so that every orientation is distinguishable.
MESH = boxes(([0, 0, .02], [.030, .022, .02]), ([-.018, 0, .052], [.012, .022, .012]))
SHAPE = KnownShape(*MESH)
DENSE = KnownShape(*MESH, samples=150_000)
WALL = KnownShape(*boxes(([0, 0, .05], [.12, .002, .05])), samples=150_000)


def look(eye, target):
    forward = np.subtract(target, eye) / np.linalg.norm(np.subtract(target, eye))
    right = np.cross(forward, [0, 1, 0] if abs(forward[2]) > .99 else [0, 0, 1])
    right /= np.linalg.norm(right)
    return transform(np.column_stack((right, np.cross(forward, right), forward)), eye)


def view(name, eye, things, scene="s"):
    """Depth image of sampled things standing on a table at z = 0, with one mask per thing."""
    pose, K = look(eye, [0, 0, .02]), np.array([[500., 0, 159.5], [0, 500., 119.5], [0, 0, 1]])
    v, u = np.mgrid[:240, :320]
    rays = np.stack(((u - 159.5) / 500, (v - 119.5) / 500, np.ones_like(u)), -1) @ pose[:3, :3].T
    depth, label = -eye[2] / rays[..., 2], np.zeros((240, 320), int)
    for number, (shape, at) in enumerate(things, 1):
        local = (shape.points @ at[:3, :3].T + at[:3, 3] - pose[:3, 3]) @ pose[:3, :3]
        pixel = np.round(local[:, :2] / local[:, 2:] * 500 + [159.5, 119.5]).astype(int)
        inside = ((pixel >= 0) & (pixel < [320, 240])).all(1)
        for (x, y), z in zip(pixel[inside], local[inside, 2]):
            if z < depth[y, x]:
                depth[y, x], label[y, x] = z, number
    frame = RGBDFrame(np.zeros((240, 320, 3), np.uint8), depth, np.ones_like(depth, bool), K, pose,
                      name, "world", "sim", 0, 0, 0, scene)
    return frame, [label == n for n in range(1, len(things) + 1)]


def pair(things):
    return [view("top", [0., -.02, .6], things), view("side", [.35, -.35, .4], things)]


def at(x, y, yaw):
    return transform(Rotation.from_euler("z", yaw, degrees=True).as_matrix(), [x, y, 0])


def test_recovers_full_pose_from_two_views():
    truth = at(.02, -.01, 130)
    result = locate(pair([(DENSE, truth)]), SHAPE)
    assert result["status"] == "estimated" and result["views"] == 2
    metres, degrees = pose_difference(np.array(result["pose"]), truth)
    assert metres < .003 and degrees < 4


def test_partial_mask_of_one_object_is_not_a_second_object():
    views = pair([(DENSE, at(0, 0, 20))])
    for frame, masks in views:
        half = masks[0].copy()
        half[:, : int(np.nonzero(half)[1].mean())] = False
        masks.append(half)
    assert locate(views, SHAPE)["status"] == "estimated"


def test_patch_of_a_wall_is_rejected():
    views = pair([(WALL, at(0, 0, 0))])
    for frame, masks in views:
        patch = np.zeros_like(masks[0])
        y, x = (int(np.median(v)) for v in np.nonzero(masks[0]))
        patch[y - 20 : y + 20, x - 25 : x + 25] = True
        masks[0] &= patch
    result = locate(views, SHAPE)
    assert result["status"] == "unknown" and "pose" not in result


def test_wall_like_support_fails_even_when_the_points_fit():
    """Points on one face of the shape, while the cameras see straight through the rest of it."""
    views = pair([])
    face = DENSE.points[DENSE.normals[:, 1] < -.9]
    assert fit(face, [f for f, _ in views], SHAPE, PosePolicy())["status"] == "unknown"


def test_two_objects_are_ambiguous():
    assert locate(pair([(DENSE, at(-.06, 0, 0)), (DENSE, at(.06, 0, 90))]), SHAPE)["reason"] == "ambiguous_instance"


def test_nothing_detected():
    assert locate(pair([]), SHAPE)["reason"] == "not_detected"


def test_undeclared_symmetry_is_ambiguous_and_declared_symmetry_is_not():
    mesh = boxes(([0, 0, .03], [.03, .018, .03]))
    things = [(KnownShape(*mesh, samples=150_000), at(0, 0, 25))]
    centre = transform(np.eye(3), [0, 0, .03])
    square = [centre @ transform(Rotation.from_euler("y", a, degrees=True).as_matrix() @ spin, [0, 0, 0]) @ np.linalg.inv(centre)
              for a in (0, 90, 180, 270) for spin in (np.eye(3), np.diag([-1., -1., 1.]))]
    assert locate(pair(things), KnownShape(*mesh))["reason"] == "ambiguous_pose"
    result = locate(pair(things), KnownShape(*mesh, symmetries=square))
    assert result["status"] == "estimated"
    assert pose_difference(np.array(result["pose"]), at(0, 0, 25), square)[0] < .003


def test_views_of_different_scenes_are_refused():
    views = pair([(DENSE, at(0, 0, 0))])
    views[1] = view("side", [.35, -.35, .4], [(DENSE, at(0, 0, 0))], scene="other")
    with pytest.raises(ValueError):
        locate(views, SHAPE)
