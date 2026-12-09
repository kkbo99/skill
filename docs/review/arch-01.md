# ARCH-01 and PHY-01 review summary

Related Issues are #18 and #16. The portable review includes the versioned task contract and its tests. MuJoCo integration and dependencies are on the separate local robotics baseline. This branch uses the public main as its only starting history.

## ARCH-01

Three paired nominal box replays used matching candidate inputs and physical gates. All 11 outcomes agreed. Eight combinations stopped at planning, two failed physical acceptance, and one passed. The open-hand control failed. Selected dynamics arrays in all four rollouts matched exactly across all six runs. Median planning time changed from 0.777 s to 0.789 s. End-to-end medians were both 7.634 s. The sample does not establish tail timing performance.

Five combinations exhausted IK seeds at the first approach pose. For the three combinations of one other candidate, seeds that solved the approach reached a closure collision. Transit search was reached by all three combinations of the dynamically tested candidate and succeeded in each.

## PHY-01

One fixed wrist candidate was tested under a frozen matrix without changing acceptance gates. The effective default hand/object sliding friction was 4.0, whereas the static screen used 0.8. All 16 combinations at 0.24 or 0.8 hand friction failed. A separate default-friction control varied the hypothetical servo torque cap at two object masses. All ten capped combinations failed and two uncapped reference combinations passed. The open-hand control failed. These experiments do not establish physical hardware ratings.

## Verification

Run `python -m pytest -q tests/test_arch_01.py` on this branch. The raw physics traces and private deployment evidence are retained locally and excluded from this branch.
