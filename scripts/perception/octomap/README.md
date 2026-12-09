# OctoMap CPU bridge

The bridge links the upstream OctoMap v1.10.0 occupancy and math sources into
one shared library for the offline perception adapter. It depends on Git, a
POSIX shell and a C++17 compiler with its standard library. It does not need
CMake, ROS, OpenMP or a GPU.

From the repository root, with the project's perception Python environment active:

```sh
scripts/perception/octomap/build.sh
python -m pytest -q tests/test_octomap_backend.py
```

The script checks out `v1.10.0` at
`007a0b5b6e4d3bb6c54f2c65a12234e03adcd72f` and validates the checkout before compiling.
Source, compiled output and the upstream BSD-3-Clause notice stay under the ignored
`logs/perception-v1/issue38/native/` directory. The pinned
[`octomap/LICENSE.txt`](https://github.com/OctoMap/octomap/blob/007a0b5b6e4d3bb6c54f2c65a12234e03adcd72f/octomap/LICENSE.txt)
has SHA-256 `8a9ce1eadc1dd0fc4ee57a6016cb40eddc7003d2da824c58d55463f2b9ceb4ca`.

The build was exercised on Apple Silicon with the Command Line Tools compiler.
The script selects `.dylib` on macOS and `.so` on Linux. Linux x86-64 was verified on Ubuntu 24.04.4 LTS with GCC 13.3 and Python 3.12.3. See [#38 remediation](../../../docs/3D-SPEC-03-Remediation.md).
Set `CXX` to use a specific compiler executable. The pinned upstream
`Vector3.h` emits a non-void return warning in its comparison operator on Apple
Clang. The bridge's operations do not use that operator.

Python loads the local bridge on first use. Set `DEXDEMO_OCTOMAP_LIBRARY` or
pass `library=` to use a specific build. A missing or incompatible bridge
raises `OctomapUnavailableError`. The native tests skip when the default
artifact is absent, and fail if a configured or existing artifact cannot load.

Standard scan keys come from native `computeUpdate`. Shortened rays use
`computeRayKeys` and keep their terminal cell outside the free set. Both forms
give occupied endpoints priority. The caller applies its valid depth and
range policy before the scan. Bridge coordinates are checked against OctoMap's
16-bit keys and float32 points, with world indices computed as
`floor(xyz_m / resolution_m)`. Rays exceeding the pinned native ray buffer's
capacity are rejected before traversal.

Updates clone the sparse `OcTree`, apply native lazy `updateNode` calls, recompute
the inner occupancy, and prune homogeneous subtrees. Native change detection
counts new leaves and occupancy threshold crossings per update. These counts
do not include every log-odds change and are not scene version or novelty
signals. Querying a cell uses native `search` and handles compressed subtrees.
