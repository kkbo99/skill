# Robotics review scope

See #18, #6 and #16. The public-base branch carries the functional task contract, generic seven-axis numerical IK and path search, O6 grasp proposal and contact screening, and the standalone wrist dynamics validator. The wrist benchmark and tests can run using locally authorized O6 simulation assets.

```sh
python -m pytest -q -p no:cacheprovider tests/test_arch_01.py tests/test_v04_grasp.py
```

The locally verified arm-specific assembly, vendor-derived calibration and limit inputs, third-party meshes, and raw research traces require separate publication review. The branch includes the project-authored assembly and B1 integration with inputs loaded locally. The vendor archives and their configuration values stay outside the repository. See [project status](../project/STATUS.md), [asset acquisition](../project/assets.md), and [evidence index](../project/reports.md).

The nominal case was probed with 24 and 96 points along fingertip closure at two arm initial states. At either resolution each state produced 3 plans and 1 accepted dynamic rollout from 13 attempted combinations. This sampling comparison gives no continuous collision certificate and shows no improvement from denser sampling alone. See the Issues for summarized results.
