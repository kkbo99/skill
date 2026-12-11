import numpy as np
import pytest


def test_clipped_tetrahedron_including_cut_face_is_covered():
    pytest.importorskip("scipy")
    from dexdemo.planning.wa37_spheres import split_hull, enclosing_ball
    vertices = np.array([[0.,0,0], [2.,0,0], [0,1.,0], [0,0,1.]])
    parts = split_hull(vertices)
    balls = [enclosing_ball(p) for p in parts]
    for x in np.linspace(0, 1, 15):
        for y in np.linspace(0, 1-x, 15):
            for z in (0., 1-x-y):
                point = [2*x, y, z]
                assert any(np.linalg.norm(point-c) <= r for c, r in balls)


def test_bounded_cover_residuals_on_frozen_smoke_pose(tmp_path):
    mj = pytest.importorskip("mujoco")
    from dexdemo.simulation.arm_o6 import SDK_ARCHIVE, URDF, ROOT
    if not (URDF.is_file() and SDK_ARCHIVE.is_file() and (ROOT/"o6_right.xml").is_file()):
        pytest.skip("requires the offline arm and O6 assets")
    import json
    from dexdemo.planning.curobo_arm import export_arm
    from dexdemo.planning.wa37_spheres import cover_at_configurations
    from dexdemo.simulation.arm_grasp import P4_IK_SEED
    from scripts.v04_arm_gpu_benchmark import model
    from scripts.v04_b1_benchmark import STARTS

    rig = model()
    export_arm(rig, URDF, tmp_path)
    config = json.loads((tmp_path/"arm.json").read_text())["config"]["kinematics"]
    q = P4_IK_SEED + STARTS["start_1"]
    data = mj.MjData(rig.model)
    data.qpos[:7] = q
    mj.mj_forward(rig.model, data)

    def gap_mm(spheres, a, b):
        # Independent brute force over the exported balls in world coordinates.
        def world(name):
            rotation = data.body(name).xmat.reshape(3,3)
            return [(rotation @ item["center"] + data.body(name).xpos, item["radius"])
                    for item in spheres[name]]
        other = world(b)
        return 1000*min(np.linalg.norm(p-q)-r-s for p,r in world(a) for q,s in other)

    pairs = [("base_link","joint2_Link"), ("joint2_Link","joint4_Link"), ("joint5_Link","joint7_Link")]
    for (a,b), gap in zip(pairs, [2.3399, 69.9031, 3.2602], strict=True):
        geoms = [[g for g in rig.robot if rig.model.geom_bodyid[g] == rig.model.body(name).id]
                 for name in (a,b)]
        np.testing.assert_allclose(mesh_gap_bounds(rig.model, data, *geoms), gap, atol=.001)
    def measure(spheres):
        return np.array([gap_mm(spheres, a, b) for a,b in pairs])
    np.testing.assert_allclose(measure(config["collision_spheres"]), [-108.115,-8.792,-34.783], atol=.002)
    expected = {3: [-37.942,15.132,-4.426], 7: [-22.317,15.132,.310], 12: [-3.191,15.132,1.747]}
    for depth, target in expected.items():
        balls, _ = cover_at_configurations(rig, config["link_names"], config["self_collision_ignore"],
                                           [q, q+[.025,0,0,0,0,0,0]], depth=depth)
        np.testing.assert_allclose(measure(balls), target, atol=.002)

    refined, gaps = cover_at_configurations(rig, config["link_names"], config["self_collision_ignore"],
                                            [q, q+[.025,0,0,0,0,0,0]], depth=20, margin=.0004,
                                            reposition_centers=True, max_spheres=900)
    assert min(gaps.values()) >= .0004
    assert sum(map(len, refined.values())) <= 900
    assert np.min(measure(refined)) >= .4


def mesh_gap_bounds(model, data, geometry_a, geometry_b):
    """Closest-point upper estimate and separating-plane lower certificate."""
    from scipy.spatial import ConvexHull
    from scipy.optimize import LinearConstraint, minimize

    def vertices(geom):
        mesh = model.geom_dataid[geom]
        first = model.mesh_vertadr[mesh]
        local = model.mesh_vert[first:first+model.mesh_vertnum[mesh]].astype(float)
        return np.unique(local @ data.geom_xmat[geom].reshape(3, 3).T + data.geom_xpos[geom], axis=0)

    def distance(v, w):
        constraints = []
        for i, points in enumerate((v, w)):
            planes = ConvexHull(points).equations
            matrix = np.zeros((len(planes), 6))
            matrix[:, i*3:i*3+3] = planes[:, :3]
            constraints.append(LinearConstraint(matrix, -np.inf, -planes[:, 3]))

        def objective(x):
            delta = x[:3]-x[3:]
            return .5*np.dot(delta, delta), np.r_[delta, -delta]

        result = minimize(objective, np.r_[v.mean(0), w.mean(0)], jac=True,
                          constraints=constraints, method="SLSQP", options={"ftol": 1e-14})
        assert result.success
        delta = result.x[:3]-result.x[3:]
        upper = np.linalg.norm(delta)
        assert upper > 0
        direction = delta/upper
        return (v @ direction).min() - (w @ direction).max(), upper

    pairs = []
    for v in map(vertices, geometry_a):
        for w in map(vertices, geometry_b):
            separation = np.maximum(0, np.maximum(v.min(0)-w.max(0), w.min(0)-v.max(0)))
            pairs.append((np.linalg.norm(separation), v, w))
    lower, upper = np.inf, np.inf
    for box_gap, v, w in sorted(pairs, key=lambda row: row[0]):
        if box_gap >= upper:
            break
        lo, hi = distance(v, w)
        lower, upper = min(lower, lo), min(upper, hi)
    return 1000*np.array([lower, upper])


def test_reposition_preserves_convex_cell_and_clears_neighbor():
    pytest.importorskip("scipy")
    from dexdemo.planning.wa37_spheres import enclosing_ball, reposition

    # A flat base below a small sphere. Shifting down encloses the plate corners
    # and removes the false overlap above its center.
    plate = np.array([[x, y, z] for x in (-1., 1.) for y in (-1., 1.)
                      for z in (-.05, .05)])
    tip = np.array([[x, y, z + 1.] for x in (-.1, .1) for y in (-.1, .1)
                    for z in (-.1, .1)])
    cells = {"plate": [plate], "tip": [tip]}
    balls = {name: [enclosing_ball(points[0])] for name, points in cells.items()}
    transforms = [{name: (np.zeros(3), np.eye(3)) for name in cells}]
    reposition(cells, balls, transforms, [("plate", "tip")], .001)
    (a, r), (b, s) = balls["plate"][0], balls["tip"][0]
    assert np.linalg.norm(a-b) - r - s >= .001
    for name, parts in cells.items():
        center, radius = balls[name][0]
        assert np.all(np.linalg.norm(parts[0] - center, axis=1) <= radius)
