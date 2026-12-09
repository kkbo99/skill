"""Contract tests for the optional, compiled OctoMap adapter."""

import os

import numpy as np
import pytest


@pytest.fixture
def backend():
    from dexdemo.perception.octomap_backend import OctomapBackend, OctomapUnavailableError

    try:
        return OctomapBackend(.1)
    except OctomapUnavailableError as error:
        if os.environ.get("DEXDEMO_OCTOMAP_LIBRARY") or error.library.is_file():
            raise
        pytest.skip(str(error))


def test_missing_library_is_an_explicit_failure(tmp_path):
    from dexdemo.perception.octomap_backend import OctomapBackend, OctomapUnavailableError

    missing = tmp_path / "libdexdemo_octomap.invalid"
    with pytest.raises(OctomapUnavailableError, match="OctoMap"):
        OctomapBackend(.1, library=missing)


def test_standard_scan_deduplicates_and_prioritizes_occupied_endpoints(backend):
    origin = np.array([-.15, .05, .05])
    points = np.array([[.15, .05, .05], [.35, .05, .05], [.35, .05, .05]])
    free, occupied = backend.scan(origin, points)

    assert free == {(-2, 0, 0), (-1, 0, 0), (0, 0, 0), (2, 0, 0)}
    assert occupied == {(1, 0, 0), (3, 0, 0)}
    assert backend.occupied((3, 0, 0)) is None


def test_shortened_rays_leave_cutoff_and_in_between_cells_unknown(backend):
    origin = np.array([.05, .05, .05])
    points = np.array([[.55, .05, .05], [.05, .55, .05]])
    shortened = np.array([[.25, .05, .05]])
    free, occupied = backend.scan(origin, points, shortened)

    assert free == {(0, 0, 0), (1, 0, 0)}
    assert occupied == {(5, 0, 0), (0, 5, 0)}
    updated = backend.updated(free, occupied)
    assert updated.occupied((2, 0, 0)) is None
    assert updated.occupied((4, 0, 0)) is None
    assert updated.occupied((5, 0, 0)) is True


def test_truncated_free_rays_can_have_no_occupied_endpoints(backend):
    origin = np.array([.05, .05, .05])
    free, occupied = backend.scan(origin, np.empty((0, 3)), np.array([[.25, .05, .05]]))

    assert free == {(0, 0, 0), (1, 0, 0)}
    assert occupied == set()


def test_updates_copy_the_tree_prune_and_track_native_changes(backend):
    keys = {(0, 0, 0), (0, 0, 1), (0, 1, 0), (0, 1, 1),
            (1, 0, 0), (1, 0, 1), (1, 1, 0), (1, 1, 1)}
    updated = backend.updated({(1, 1, 1)}, keys)

    assert all(backend.occupied(key) is None for key in keys)
    assert all(updated.occupied(key) is True for key in keys)
    assert updated.occupied((2, 0, 0)) is None
    assert updated.stats()["changed_keys"] == 8
    assert updated.stats()["leaf_count"] == 1
    assert updated.stats()["node_count"] >= updated.stats()["leaf_count"]

    repeated = updated.updated(set(), keys)
    assert repeated.stats()["changed_keys"] == 0
    assert updated.stats()["changed_keys"] == 8


def test_native_search_sees_probability_crossing_after_successive_misses(backend):
    key = (1, 1, 1)
    occupied = backend.updated(set(), {key})
    one_miss = occupied.updated({key}, set())
    two_misses = one_miss.updated({key}, set())
    three_misses = two_misses.updated({key}, set())

    assert occupied.occupied(key) is True
    assert one_miss.occupied(key) is True
    assert two_misses.occupied(key) is True
    assert three_misses.occupied(key) is False
    assert three_misses.stats()["changed_keys"] == 1


def test_scan_keeps_voxel_indices_when_native_float32_rounds_across_a_boundary(backend):
    points = np.array([[np.nextafter(.1, 0.), -.1, .05], [-3276.8, .05, .05]])
    free, occupied = backend.scan(np.array([.05, .05, .05]), points, np.empty((0, 3)))

    assert free == set()
    assert occupied == {(0, -1, 0), (-32768, 0, 0)}


@pytest.mark.parametrize("coordinate", (3276.8, -3276.9, np.inf, np.nan, 1e100))
def test_out_of_bounds_and_nonfinite_coordinates_are_rejected(backend, coordinate):
    with pytest.raises(ValueError):
        backend.scan(np.array([.05, .05, .05]), np.array([[coordinate, .05, .05]]))


def test_native_ray_capacity_is_checked_before_traversal(backend):
    with pytest.raises(ValueError):
        backend.scan(np.full(3, -3000.05), np.full((1, 3), 3000.05))


def test_out_of_bounds_keys_cannot_alias_a_valid_native_key(backend):
    with pytest.raises(ValueError):
        backend.updated({(65536, 0, 0)}, set())
    with pytest.raises(ValueError):
        backend.occupied((0, -32769, 0))
    assert backend.occupied((0, 0, 0)) is None
