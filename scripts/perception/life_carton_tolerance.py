"""How wrong may the believed carton pose be before the C1 pick fails?

Only the planner sees the error. The physics, contact checks and lift test keep the true state.
"""
import argparse
from copy import copy
import json
from multiprocessing import get_context
from pathlib import Path
import time

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from dexdemo.planning.wa37_grasp import wrist_inputs
from dexdemo.planning.wa37_pickplace import CompetitionRig, plan_grasp
from dexdemo.simulation.life_c1 import LifeC1
from dexdemo.simulation.wa37_arm_execution import trial

CARTON = "milk_carton_1"


def displaced(qpos, start, offset_m, rotation_deg):
    """Object pose with a world translation and a world rotation about its own origin."""
    result = np.array(qpos)
    result[start : start + 3] += offset_m
    turn = Rotation.from_euler("xyz", rotation_deg, degrees=True)
    pose = turn * Rotation.from_quat(np.roll(result[start + 3 : start + 7], -1))
    result[start + 3 : start + 7] = np.roll(pose.as_quat(), 1)
    return result


def cases(offsets_mm, angles_deg):
    yield "nominal", np.zeros(3), np.zeros(3)
    for axis, name in enumerate("xyz"):
        for value in offsets_mm:
            for sign in (-1, 1):
                yield f"{name}{sign * value:+g}mm", np.eye(3)[axis] * sign * value / 1000, np.zeros(3)
    for axis, name in ((0, "roll"), (1, "pitch"), (2, "yaw")):
        for value in angles_deg:
            for sign in (-1, 1):
                yield f"{name}{sign * value:+g}deg", np.zeros(3), np.eye(3)[axis] * sign * value


def believed(session, offset, rotation, decide):
    """Run a planning decision on the believed carton pose, then restore the true state."""
    m, d = session.model, session.data
    kind = mj.mjtState.mjSTATE_INTEGRATION
    state = np.empty(mj.mj_stateSize(m, kind))
    mj.mj_getState(m, d, state, kind)
    start = int(m.jnt_qposadr[m.body_jntadr[m.body(CARTON).id]])
    d.qpos[:] = displaced(d.qpos, start, offset, rotation)
    mj.mj_forward(m, d)
    try:
        return decide()
    finally:
        mj.mj_setState(m, d, state, kind)
        mj.mj_forward(m, d)


def attempt(job):
    name, offset, rotation, close, output, exact_base = job
    s, started = SESSION, time.monotonic()
    folder = Path(output) / f"{name}-{'close' if close else 'open'}"
    folder.mkdir(parents=True)
    row = dict(case=name, offset_m=offset.tolist(), rotation_deg=rotation.tolist(), close=close)

    def done(outcome, reason, phase=None):
        return dict(row, outcome=outcome, reason=reason, phase=phase,
                    seconds=round(time.monotonic() - started, 1))

    # The base is chosen and driven on the same belief, as it would be without simulator truth.
    reason, state = believed(s, offset, rotation, lambda: s.assess_reach(CARTON))
    if reason:
        return done("plan_rejected", reason, "reach")
    if state == "move" and exact_base:
        # Control experiment: no parking error, so only the pose error is left.
        pose = s.parking[CARTON][-1]
        s.data.qpos[s.base.q] = s.data.ctrl[s.base.ctrl] = pose
        mj.mj_forward(s.model, s.data)
    elif state == "move":
        s.reach[CARTON] = state
        moved = s.move_base(instance=CARTON)
        if not moved["ok"]:
            return done("failed", moved["reason_code"], "base")
    _, items = s.grasps(CARTON)
    chosen = s.selected[CARTON]
    entry = next(i["record"] for i in items if i["record"]["grasp_id"] == chosen)
    _, hand, _, closure, _ = wrist_inputs(entry)
    receiver = s.rules["receiver_by_instance"][CARTON]
    truth = copy(CompetitionRig(entry["asset_ref"], receiver, hand, live=(s.model, s.data)))
    truth.data = copy(s.data)
    belief = copy(truth)
    belief.data = copy(s.data)
    belief.data.qpos[:] = displaced(s.data.qpos, truth.object_start, offset, rotation)
    mj.mj_forward(belief.model, belief.data)
    diagnostic = dict(ik_seeds=0, pregrasp_ik=0)
    try:
        plan = plan_grasp(belief, entry, s.preshape(CARTON, closure), diagnostic, "cpu",
                          pickup_only=True, pace=s.pace)
    except ValueError as exc:
        return done("plan_rejected", diagnostic.get("rejections", [str(exc)]), "pick")
    result = trial(truth, plan, folder, "pickup", close, segment="pick", continuation={})
    return done("picked" if result["success"] else "failed", result["failure"], result["final_phase"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--offsets-mm", type=float, nargs="*", default=[2, 4, 6, 8, 10])
    parser.add_argument("--angles-deg", type=float, nargs="*", default=[2, 5, 10])
    parser.add_argument("--cases", type=Path, help="JSON rows of name, offset_m and rotation_deg to run instead")
    parser.add_argument("--exact-base", action="store_true", help="set the chosen base pose without driving")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    global SESSION
    SESSION = LifeC1(args.output)
    if args.cases:
        chosen = [(r["name"], np.array(r["offset_m"]), np.array(r["rotation_deg"]))
                  for r in json.loads(args.cases.read_text())]
    else:
        chosen = list(cases(args.offsets_mm, args.angles_deg))
    jobs = [(*case, True, str(args.output), args.exact_base) for case in chosen]
    jobs.append((*next(cases([], [])), False, str(args.output), args.exact_base))      # open hand must not pick
    rows = []
    with get_context("fork").Pool(args.workers, maxtasksperchild=1) as pool, (args.output / "rows.jsonl").open("w") as log:
        for row in pool.imap_unordered(attempt, jobs, chunksize=1):
            rows.append(row)
            log.write(json.dumps(row) + "\n")
            log.flush()
    (args.output / "summary.json").write_text(json.dumps(dict(rows=rows), indent=1))


if __name__ == "__main__":
    main()
