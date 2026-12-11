# Native PCL geometry adapter

The optional CPU bridge uses PCL 1.15.1 (BSD-3-Clause) through a small C ABI and Python ctypes. Build with a C++17 compiler and the headless PCL development libraries. The headless conda-forge package supplies PCL, Eigen, Boost and the other native libraries. No ROS installation is required.

From the repository root on macOS or Linux:

```sh
micromamba create -y -p /tmp/pose-pcl-env -c conda-forge 'pcl=1.15.1=*headless*' pkg-config
PATH=/tmp/pose-pcl-env/bin:$PATH scripts/perception/pcl/build.sh
python -c 'from dexdemo.perception.pose_pcl import library; library()'
python -m pytest -q tests/test_pose_pcl.py
```

Use the project's Python environment with NumPy and pytest for the last two commands. Passing an output directory to the build script overrides its default under `logs/perception-v1/issue46/native`. Set `DEXDEMO_PCL_LIBRARY` to the resulting absolute library path when using a custom location. The bridge embeds the PCL library directory in its runtime search path. Keep that dependency environment at its build location.

`dexdemo.perception.pose_pcl.fit(points, kind, tolerance_m)` takes finite XYZ coordinates in metres and returns model coefficients and zero-based indices into the original input. Circle, cylinder and line use deterministic PCL sample consensus with coefficient optimization and a cap of 400 iterations. Native PointXYZ coordinates are float32. Run the adapter on local workspace coordinates where float precision meets the error budget.

| Kind | PCL algorithm | Coefficients |
| --- | --- | --- |
| line | SACMODEL_LINE | point XYZ, unit direction XYZ |
| circle | SACMODEL_CIRCLE3D | center XYZ, radius, unit normal XYZ |
| cylinder | SACMODEL_CYLINDER | axis point XYZ, unit direction XYZ, radius |
| boundary | BoundaryEstimation | empty, indices identify boundary samples |

Cylinder and boundary normals use up to 16 nearest neighbors. Cylinder hypotheses use estimated normals, and its scoring sets normal-distance weight to zero. For sample consensus, tolerance is a metric inlier threshold. Boundary estimation instead uses it as the metric neighborhood radius with PCL's default angular gap threshold (π/2). Estimates may be empty or geometrically degenerate. The consumer independently validates metric residual, direction observability and support.

The optional OBJ-SPEC-01 diagnostic uses the same build and exports
`dex_pcl_organized_edges` for PCL 1.15.1 OrganizedEdgeBase. Rebuild the
bridge for this symbol. The Python adapter supplies an H×W optical-frame
XYZ cloud with NaN for invalid or out-of-range depth. Raw bit labels are
1 for NaN boundary, 2 for occluding, 4 for occluded, and 0 for no label.
The pinned implementation skips the outermost image ring, compares eight
neighbors, searches across missing samples, and scales the relative step
by absolute optical depth. These labels describe local image geometry.
