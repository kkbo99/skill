"""Run the frozen PHY-01 friction grid and independent candidate search."""
import argparse
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path
from time import perf_counter

import mujoco as mj
import numpy as np

from dexdemo.planning.arm_grasp import FingerClosure
from dexdemo.planning.dexterous_grasp import DexterousGraspPlanner
from dexdemo.simulation.contact_execution import support_margin
from dexdemo.simulation.grasp_scene import GraspModel
from dexdemo.simulation.o6_grasp import O6Grasp
from scripts.ctrl01_benchmark import digest, save, trial
from scripts.ctrl01_support_benchmark import get_candidate
from scripts.v04_grasp_benchmark import fixture
from scripts.v04_phy_v2_benchmark import staged_closure


def collect(output, scene, hand, candidate, row, trace):
    rig = GraspModel(scene, hand, candidate.position, candidate.xyzw,
                     approach_axis=candidate.approach_axis)
    model, data = rig.model, rig.data
    checkpoints = {149, 1400, 1500, len(trace["qpos"])-1}
    if row["lift"] is not None:
        checkpoints.update(row["lift"]+offset for offset in (0, 20, 60, 100, 650, 700))
    contacts, margins = [], {}
    family_counts = Counter()
    raw = trace["contacts"]
    for step, (position, velocity, control) in enumerate(zip(trace["qpos"], trace["qvel"], trace["ctrl"])):
        data.qpos[:], data.qvel[:], data.ctrl[:] = position, velocity, control
        mj.mj_forward(model, data)
        lo, hi = np.searchsorted(raw[:, 0], (step, step+1))
        for previous, contact in zip(raw[lo:hi], data.contact, strict=True):
            a, b = map(int, contact.geom)
            if (a, b) != tuple(previous[1:3]) or not np.allclose(contact.pos, previous[3:6], atol=1e-10):
                raise ValueError("archived contact geometry does not match replay")
            if (a in rig.object_geoms) == (b in rig.object_geoms):
                continue
            other = b if a in rig.object_geoms else a
            if other in rig.hand_geoms:
                family, expected = 0, scene.friction
            elif other in rig.support_geoms:
                family, expected = 1, scene.support_friction
            else:
                continue
            dim, mu = contact.dim, contact.friction.copy()
            if not np.allclose(mu[:2], expected, atol=1e-9, rtol=0.):
                raise ValueError(f"unexpected sliding coefficient in family {family}: {mu[:2]}")
            family_counts[f"{family}:{dim}"] += 1
            force = previous[9:15]
            normalized = np.full(5, np.nan)
            if force[0] > 1e-9:
                active = mu[:dim-1] > 0.
                normalized[:dim-1][active] = force[1:dim][active]/(force[0]*mu[:dim-1][active])
            ja, jb = np.zeros((3, model.nv)), np.zeros((3, model.nv))
            mj.mj_jac(model, data, ja, None, contact.pos, model.geom_bodyid[a])
            mj.mj_jac(model, data, jb, None, contact.pos, model.geom_bodyid[b])
            speed = contact.frame.reshape(3, 3) @ ((jb-ja) @ velocity)
            contacts.append(np.r_[step, family, a, b, contact.pos, contact.frame[:3],
                                  dim, mu, force, normalized, speed, contact.dist])
        if step in checkpoints:
            margins[step] = {key: support_margin(rig, data, normal_loads=raw[lo:hi, 9], **options)
                             for key, options in (("point", {}), ("spin", {"spin": True}),
                                                  ("drive_only", {"capacity": np.inf}),
                                                  ("drive_spin", {"capacity": np.inf, "spin": True}))}
    data_path = output / (Path(row["trace"]).stem + "-contact-audit.npz")
    np.savez_compressed(data_path, contacts=np.asarray(contacts).reshape(-1, 31))
    row.update(contact_counts=dict(family_counts), contact_audit=digest(data_path),
               margin_samples=margins, timestep_s=model.opt.timestep, solver=int(model.opt.solver),
               cone=int(model.opt.cone), iterations=model.opt.iterations, impratio=model.opt.impratio,
               pair_dim=model.pair_dim.tolist(), pair_solref=model.pair_solref.tolist(),
               pair_solimp=model.pair_solimp.tolist(), pair_friction=model.pair_friction.tolist())


def main(archive, history, output):
    start = perf_counter()
    output.mkdir()
    hand = O6Grasp()
    groups = json.loads((archive/"tabletop.json").read_text())
    group = next(g for g in groups if g["candidate"] == 22 and g["gain"] == 1.)
    seeds = json.loads((archive/"screen.json").read_text())
    candidate = next(get_candidate(s["candidate"]) for s in seeds if s["candidate"]["index"] == 22)
    closure = FingerClosure(**group["new"]["closure"])
    fixed, optimized = [], []
    save(output/"manifest.json", dict(mujoco=mj.__version__, model=digest(Path("assets/linker-sim-assets/hands/o6/o6_right.xml")),
         inputs={p.name: digest(p) for p in (archive/"tabletop.json", archive/"screen.json", history/"report.json")},
         gain=group["gain"], preload=group["preload"], seed=0, cap_nm=4., proposal_budget=24, rollout_budget=3))
    def run(population, mu, table, c, curve, close=True, explicit=True):
        scene = replace(fixture("box"), friction=mu, support_friction=table, independent_friction=explicit)
        tag = f"{population}-{mu}-{table}-{c.index}"
        row, trace = trial(output, scene, hand, c, curve, group, "C", tag, close)
        row.update(mu=mu, table=table)
        collect(output, scene, hand, c, row, trace)
        print(tag, row["lift"], row["success"], row["failures"], row["contact_counts"], flush=True)
        return row, trace

    row, legacy = run("legacy", .8, 1., candidate, closure, explicit=False)
    old = next(r for r in json.loads((history/"report.json").read_text())
               if (r["candidate"], r["gain"], r["arm"]) == (22, 1., "C"))
    with np.load(history/old["trace"]) as expected:
        row["archive_differences"] = [key for key in expected.files if not np.array_equal(expected[key], legacy[key])]
    fixed.append(row)
    for mu, tables in ((.4, (.3,.6,1.)), (.8, (.3,.6,1.)), (1.2, (.3,.6,1.)), (1.6, (.3,.6,1.)), (4., (1.,))):
        for table in tables:
            row, trace = run("fixed", mu, table, candidate, closure)
            if (mu, table) == (.8, 1.):
                numeric = ("qpos", "qvel", "ctrl", "object_z_m", "hand_N", "support_N")
                row["baseline_max_abs"] = {k: float(np.max(abs(trace[k]-legacy[k])))
                                           if trace[k].shape == legacy[k].shape else None for k in numeric}
            fixed.append(row)
            save(output/"fixed.json", fixed)
    row, _ = run("open", .8, 1., candidate, closure, close=False)
    save(output/"open.json", row)
    planner = DexterousGraspPlanner()
    for mu in (.4, .8, 1.2, 1.6):
        scene = replace(fixture("box"), friction=mu, support_friction=1., independent_friction=True)
        proposals = [c for c, _, _ in planner.proposals(scene, 24, 0, orientation_search="vertical")]
        swept, runs = [], []
        for c in sorted((c for c in proposals if not c.failures), key=lambda c: (c.score,c.index)):
            curve, _ = staged_closure(scene, hand, c, group["preload"])
            if curve is not None:
                swept.append((c, curve))
        optimized.append(dict(mu=mu, proposed=len(proposals), geometry=sum(not c.failures for c in proposals),
                              sweeps=len(swept), runs=runs))
        save(output/"optimized.json", optimized)
        for c, curve in swept[:3]:
            row, _ = run("optimized", mu, 1., c, curve)
            runs.append(row)
            save(output/"optimized.json", optimized)
    save(output/"elapsed.json", dict(seconds=perf_counter()-start))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "history", "output"):
        parser.add_argument(name, type=Path)
    main(**vars(parser.parse_args()))
