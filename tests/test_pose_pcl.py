"""Actual PCL fits on deterministic metric fixtures."""
import numpy as np
import pytest

from dexdemo.perception import pose_pcl


def _native():
    try:
        pose_pcl.library()
    except pose_pcl.PCLUnavailable as exc:
        pytest.skip(str(exc))


def test_invalid_inputs():
    for points, kind, tolerance in [
        ([[1, 2]], "line", 0.01),
        ([[0, np.inf, 1]], "line", 0.01),
        ([[0, 0, 1]], "plane", 0.01),
        ([[0, 0, 1]], "line", 0.0),
    ]:
        with pytest.raises(ValueError):
            pose_pcl.fit(points, kind, tolerance)


def test_line_excludes_outlier():
    _native()
    x = np.linspace(-0.05, 0.05, 41)
    points = np.c_[x, x, np.zeros_like(x)].tolist() + [[0, 0, 0.1]]
    result = pose_pcl.fit(points, "line", 0.0005)
    assert result["indices"] == list(range(len(x)))
    assert abs(np.dot(result["coefficients"][3:], [1, 1, 0])) == pytest.approx(np.sqrt(2))


def test_circle_cylinder_and_boundary():
    _native()
    angle = np.arange(64) * (2 * np.pi / 64)
    ring = np.c_[0.04 * np.cos(angle), 0.04 * np.sin(angle), np.zeros(64)]
    circle = pose_pcl.fit(ring, "circle", 0.001)
    assert len(circle["indices"]) == len(ring)
    np.testing.assert_allclose(circle["coefficients"][:4], [0, 0, 0, 0.04], atol=0.001)
    assert abs(circle["coefficients"][6]) > 0.99

    shell = np.vstack([ring + [0, 0, z] for z in np.linspace(-0.04, 0.04, 17)])
    cylinder = pose_pcl.fit(shell, "cylinder", 0.001)
    assert len(cylinder["indices"]) > 0.9 * len(shell)
    assert abs(cylinder["coefficients"][5]) > 0.99
    assert cylinder["coefficients"][6] == pytest.approx(0.04, abs=0.001)

    grid = np.indices((21, 21)).reshape(2, -1).T
    points = np.c_[grid * 0.001, np.zeros(len(grid))]
    boundary = pose_pcl.fit(points, "boundary", 0.0031)
    rim = np.any((grid == 0) | (grid == 20), axis=1)
    assert boundary["coefficients"] == []
    assert set(boundary["indices"]) == set(np.flatnonzero(rim))
