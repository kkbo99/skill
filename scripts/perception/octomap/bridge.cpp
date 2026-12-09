// CPU-only C ABI wrapper for the pinned upstream OctoMap library.
#include <octomap/OcTree.h>
#include <octomap/Pointcloud.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <vector>

#define EXPORT __attribute__((visibility("default")))

namespace {
constexpr int key_offset = 32768;
constexpr int invalid_input = -1;
constexpr int native_error = -2;

struct ScanResult {
    std::vector<std::int32_t> free_keys;
    std::vector<std::int32_t> occupied_keys;
};

bool prepare_point(const octomap::OcTree& tree, const double* xyz,
                   octomap::point3d& point, octomap::OcTreeKey& key) {
    const double resolution = tree.getResolution();
    const double reciprocal = 1.0 / resolution;
    for (unsigned int axis = 0; axis < 3; ++axis) {
        const double index = std::floor(xyz[axis] / resolution);
        if (!std::isfinite(index) || index < -key_offset || index >= key_offset) {
            return false;
        }

        // OctoMap stores points in float32. Nudge a rounded boundary value
        // back into its original voxel before running native ray traversal.
        const auto expected = static_cast<octomap::key_type>(index + key_offset);
        if (std::abs(xyz[axis]) > std::numeric_limits<float>::max()) {
            return false;
        }
        float coordinate = static_cast<float>(xyz[axis]);
        // Match OctoMap's reciprocal multiplication without narrowing an
        // out-of-bounds scaled coordinate to an integer.
        if (std::floor(reciprocal * coordinate) != index) {
            const double center = tree.keyToCoord(expected);
            const float infinity = std::numeric_limits<float>::infinity();
            const float toward = coordinate < center ? infinity : -infinity;
            coordinate = std::nextafter(coordinate, toward);
            if (std::floor(reciprocal * coordinate) != index) {
                return false;
            }
        }
        point(axis) = coordinate;
        key[axis] = expected;
    }
    return true;
}

bool ray_is_representable(const octomap::point3d& origin, const octomap::OcTreeKey& start,
                          const octomap::point3d& end, const octomap::OcTreeKey& stop,
                          const octomap::KeyRay& ray) {
    std::size_t steps = 0;
    for (unsigned int axis = 0; axis < 3; ++axis) {
        steps += std::abs(static_cast<int>(stop[axis]) - static_cast<int>(start[axis]));
    }
    if (steps == 0) {
        return true;
    }
    // KeyRay uses a fixed buffer. computeRayKeys also normalizes in float32.
    const double length = (end - origin).norm();
    return steps < ray.sizeMax() - 1 && std::isfinite(length) && length > 0;
}

bool to_native_key(const std::int32_t* world_key, octomap::OcTreeKey& key) {
    for (unsigned int axis = 0; axis < 3; ++axis) {
        if (world_key[axis] < -key_offset || world_key[axis] >= key_offset) {
            return false;
        }
        key[axis] = static_cast<octomap::key_type>(world_key[axis] + key_offset);
    }
    return true;
}

std::vector<std::int32_t> to_world_keys(const octomap::KeySet& keys) {
    std::vector<std::int32_t> result;
    result.reserve(3 * keys.size());
    for (const auto& key : keys) {
        for (unsigned int axis = 0; axis < 3; ++axis) {
            result.push_back(static_cast<int>(key[axis]) - key_offset);
        }
    }
    return result;
}
}  // namespace

extern "C" {

EXPORT unsigned int dex_octomap_abi() noexcept {
    return 1;
}

EXPORT octomap::OcTree* dex_octomap_create(double resolution) noexcept {
    try {
        auto tree = std::make_unique<octomap::OcTree>(resolution);
        tree->enableChangeDetection(true);
        return tree.release();
    } catch (...) {
        return nullptr;
    }
}

EXPORT void dex_octomap_delete(octomap::OcTree* tree) noexcept {
    delete tree;
}

EXPORT int dex_octomap_scan(octomap::OcTree* tree, const double* origin,
                           const double* points, std::size_t count,
                           const double* free_points, std::size_t free_count,
                           bool shortened, ScanResult** output) noexcept {
    try {
        if (count > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
            return invalid_input;
        }

        octomap::point3d start;
        octomap::OcTreeKey start_key;
        if (!prepare_point(*tree, origin, start, start_key)) {
            return invalid_input;
        }
        octomap::KeySet free_keys, occupied_keys;
        octomap::KeyRay ray;
        octomap::Pointcloud cloud;
        if (!shortened) {
            cloud.reserve(count);
        }
        for (std::size_t index = 0; index < count; ++index) {
            octomap::point3d point;
            octomap::OcTreeKey key;
            if (!prepare_point(*tree, points + 3 * index, point, key)) {
                return invalid_input;
            }
            if (shortened) {
                occupied_keys.insert(key);
            } else {
                if (!ray_is_representable(start, start_key, point, key, ray)) {
                    return invalid_input;
                }
                cloud.push_back(point);
            }
        }

        if (shortened) {
            for (std::size_t index = 0; index < free_count; ++index) {
                octomap::point3d point;
                octomap::OcTreeKey key;
                if (!prepare_point(*tree, free_points + 3 * index, point, key) ||
                    !ray_is_representable(start, start_key, point, key, ray) ||
                    !tree->computeRayKeys(start, point, ray)) {
                    return invalid_input;
                }
                free_keys.insert(ray.begin(), ray.end());
            }
            for (const auto& key : occupied_keys) {
                free_keys.erase(key);
            }
        } else {
            // The caller supplies only valid in-range observations.
            tree->computeUpdate(cloud, start, free_keys, occupied_keys, -1.0);
        }

        auto result = std::make_unique<ScanResult>();
        result->free_keys = to_world_keys(free_keys);
        result->occupied_keys = to_world_keys(occupied_keys);
        *output = result.release();
        return 0;
    } catch (...) {
        return native_error;
    }
}

EXPORT const std::int32_t* dex_octomap_scan_keys(const ScanResult* result, bool occupied,
                                               std::size_t* count) noexcept {
    const auto& keys = occupied ? result->occupied_keys : result->free_keys;
    *count = keys.size() / 3;
    return keys.data();
}

EXPORT void dex_octomap_delete_scan(ScanResult* result) noexcept {
    delete result;
}

EXPORT octomap::OcTree* dex_octomap_updated(
        const octomap::OcTree* original, const std::int32_t* free_keys, std::size_t free_count,
        const std::int32_t* occupied_keys, std::size_t occupied_count) noexcept {
    try {
        auto tree = std::make_unique<octomap::OcTree>(*original);
        tree->resetChangeDetection();
        for (std::size_t index = 0; index < free_count; ++index) {
            octomap::OcTreeKey key;
            if (!to_native_key(free_keys + 3 * index, key)) {
                return nullptr;
            }
            tree->updateNode(key, false, true);
        }
        for (std::size_t index = 0; index < occupied_count; ++index) {
            octomap::OcTreeKey key;
            if (!to_native_key(occupied_keys + 3 * index, key)) {
                return nullptr;
            }
            tree->updateNode(key, true, true);
        }
        tree->updateInnerOccupancy();
        tree->prune();
        return tree.release();
    } catch (...) {
        return nullptr;
    }
}

EXPORT int dex_octomap_occupied(const octomap::OcTree* tree,
                               const std::int32_t* world_key) noexcept {
    octomap::OcTreeKey key;
    if (!to_native_key(world_key, key)) {
        return invalid_input;
    }
    const auto* node = tree->search(key);
    if (!node) {
        return 0;
    }
    return tree->isNodeOccupied(node) ? 1 : 2;
}

EXPORT void dex_octomap_stats(const octomap::OcTree* tree, std::size_t* counts) noexcept {
    counts[0] = tree->size();
    counts[1] = tree->getNumLeafNodes();
    counts[2] = tree->numChangesDetected();
}

}  // extern "C"
