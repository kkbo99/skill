"""Offline O6 tools. All file locations are selected by the operator's environment."""
from dataclasses import asdict, replace
from hashlib import sha256
import json
import os
import re
from pathlib import Path
import tempfile
from uuid import uuid4

BASE = Path(__file__).resolve().parents[2]
PROFILE = "v04_a_nominal"
SCENE = PROFILE + "/box"
GRASP = "v04_a/box/021"
ARCHIVE_SHA = "242653c889fb1a690e2eeb1e12363ee94f24a07564c1eaf37f02bf58f729bc7b"


def rejected(reason, **details):
    return {"ok": False, "reason_code": reason, **details}


def archive():
    return Path(os.environ.get("WA37_V04_ARCHIVE", BASE / "docs/evidence/v04_a"))


def storage():
    return Path(os.environ.get("WA37_GRASP_RUNS", BASE / "logs/wa37_grasp"))


def physics_version(profile=PROFILE, *, legacy=False):
    import mujoco
    import numpy
    sources = ("simulation/grasp_scene.py", "simulation/grasp_validation.py", "simulation/wa37_release.py",
               "simulation/o6_grasp.py")
    if not legacy:
        sources += ("planning/arm_grasp.py", "planning/wa37_grasp.py")
        if profile == DISH_PROFILE:
            from . import wa37_assets
            dish_digest = file_hash(Path(wa37_assets.__file__))
    result = dict(mujoco=mujoco.__version__, numpy=numpy.__version__, profile=profile,
                sources={name: file_hash(BASE / "dexdemo" / name) for name in sources})
    if not legacy and profile == DISH_PROFILE:
        result["sources"]["planning/wa37_assets.py"] = dish_digest
        for name in ("planning/wa37_contact.py", "simulation/wa37_supported_release.py"):
            result["sources"][name] = file_hash(BASE / "dexdemo" / name)
    return result


PHY_PROFILE = "phy01_mu08_table10_4nm"
DISH_PROFILE = "worker_c_dish_wrist"
WRIST = "vertical_wrist_only"
ERRORS = (ValueError, OSError, KeyError, TypeError, IndexError, ImportError, RuntimeError)


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()).hexdigest()


def file_hash(path):
    return sha256(path.read_bytes()).hexdigest()


def archive_case(asset):
    from dexdemo.simulation.o6 import ROOT
    from scripts.v04_grasp_benchmark import fixture

    data = (archive() / "report.json").read_bytes()
    if sha256(data).hexdigest() != ARCHIVE_SHA:
        raise ValueError("ArchiveHashMismatch")
    report = json.loads(data)
    for name, expected in report["model_sha256"].items():
        if file_hash(ROOT / name) != expected:
            raise ValueError("RobotModelMismatch")
    case = next((row for row in report["cases"] if row["name"] == asset), None)
    if case is None or fixture(asset).fixture_xml != case["fixture_xml"]:
        raise ValueError("AssetMismatch")
    return report, case


def parse_candidate(raw):
    from dexdemo.planning.dexterous_grasp import GraspCandidate, Contact
    return GraspCandidate(**{**raw, "contacts": [Contact(**c) for c in raw["contacts"]]})


def read_source():
    """Frozen box replay used solely to seed the historical upstream experiment."""
    from dexdemo.simulation.o6_grasp import O6Grasp
    from scripts.v04_grasp_benchmark import fixture
    report, case = archive_case("box")
    c = next(c for c in case["candidates"] if c["index"] == 21)
    return report, case, parse_candidate(c), fixture("box"), O6Grasp()


def fixture_for(asset, profile, region, object_pose):
    if isinstance(asset, dict):
        from .wa37_assets import dish_fixture
        if profile != DISH_PROFILE or asset["region"] != region or object_pose is None:
            raise ValueError("ModelOrRegionMismatch")
        return dish_fixture(asset, object_pose)
    from scripts.v04_grasp_benchmark import CASES, fixture
    if asset not in CASES or object_pose is not None:
        raise ValueError("UnknownWristFixture")
    scene = fixture(asset)
    if region not in scene.allowed_regions:
        raise ValueError("ModelOrRegionMismatch")
    if profile == PHY_PROFILE and asset == "box":
        return replace(scene, friction=.8, support_friction=1., independent_friction=True)
    if profile != PROFILE:
        raise ValueError("ModelOrProfileMismatch")
    return scene


def pose_matrix(position, xyzw):
    import numpy as np
    from scipy.spatial.transform import Rotation
    p, q = np.asarray(position, dtype=float), np.asarray(xyzw, dtype=float)
    if p.shape != (3,) or q.shape != (4,) or not np.isfinite(p).all() or not np.isclose(q @ q, 1.):
        raise ValueError("InvalidPose")
    matrix = np.eye(4)
    matrix[:3, :3] = Rotation.from_quat(q).as_matrix()
    matrix[:3, 3] = p
    return matrix


def object_transform(scene):
    import numpy as np
    from xml.etree import ElementTree as ET
    body = ET.fromstring(scene.fixture_xml).find(".//worldbody/body[@name='tool']")
    if body is None:
        raise ValueError("MissingToolBody")
    return pose_matrix(np.fromstring(body.get("pos", "0 0 0"), sep=" "),
                       np.roll(np.fromstring(body.get("quat", "1 0 0 0"), sep=" "), -1))


def source_record(c, *, grasp_id, scene, hand, asset, region, revision, profile, object_pose,
                  backend, version, seed, evidence, preload=.004, closure=None):
    import numpy as np
    from dexdemo.simulation.o6 import ROOT
    if not np.allclose(hand.expand(c.controls), c.joints, atol=1e-10, rtol=0):
        raise ValueError("InvalidLinkage")
    hand.expand(c.opening)
    def named(values):
        return dict(zip(hand.names, map(float, values), strict=True))
    target = np.asarray(c.controls)
    goal = (np.asarray(closure.positions[-1]) if preload is None else
            np.clip(target + preload*np.sign(target - c.opening), *hand.bounds.T))
    obj = object_transform(scene)
    transform = np.linalg.solve(obj, pose_matrix(c.position, c.xyzw))
    axis = np.asarray(c.approach_axis if c.approach_axis is not None else (0., 0., 1.))
    return dict(grasp_id=grasp_id, asset_id=asset["instance"] if isinstance(asset, dict) else asset,
                asset_ref=asset, asset_hash=asset["version"] if isinstance(asset, dict) else sha256(scene.fixture_xml.encode()).hexdigest(),
                region_ref=region, contact_regions=list(scene.allowed_regions), object_pose=object_pose,
                robot_model="o6_right", robot_hash=file_hash(ROOT / "o6_right.xml"),
                backend=backend, backend_version=version, grasp_type="template" if "archive" in backend else "candidate",
                T_object_palm=transform.tolist(), frame="object",
                source_palm_pose_world={"position": list(c.position), "xyzw": list(c.xyzw)},
                geometric_failures=list(c.failures), u_pregrasp=named(c.opening),
                u_grasp=named(target), u_squeeze=named(goal), preload_rad=preload,
                closure_keyframes=[named(row) for row in (closure.positions if closure else (c.opening, goal))],
                closure_times_s=[.85 + .55*t for t in (closure.times if closure else (0., 1.))],
                closure_interpolation="smoothstep", approach_world=(-axis).tolist(), retreat_world=axis.tolist(),
                retreat_object=(obj[:3, :3].T @ axis).tolist(), physics_profile=profile,
                scene_revision=revision, task_scope="lift_hold", seed=seed, score=float(c.score),
                observation_source="oracle", validation_scope=WRIST, validation_level="generated", evidence_hashes=evidence)


def wrist_inputs(entry):
    import numpy as np
    from scipy.spatial.transform import Rotation
    from dexdemo.planning.arm_grasp import FingerClosure
    from dexdemo.planning.dexterous_grasp import GraspCandidate
    from dexdemo.simulation.grasp_validation import WristDrive
    from dexdemo.simulation.o6 import ROOT
    from dexdemo.simulation.o6_grasp import O6Grasp
    scene = fixture_for(entry["asset_ref"], entry["physics_profile"], entry["region_ref"], entry["object_pose"])
    obj = object_transform(scene)
    relative = np.asarray(entry["T_object_palm"], dtype=float)
    if (relative.shape != (4, 4) or not np.isfinite(relative).all()
            or not np.allclose(relative[3], [0, 0, 0, 1])
            or not np.allclose(relative[:3,:3].T @ relative[:3,:3], np.eye(3), atol=1e-8)
            or not np.isclose(np.linalg.det(relative[:3,:3]), 1.)):
        raise ValueError("InvalidObjectRelativePose")
    pose = obj @ relative
    position, xyzw = pose[:3,3], Rotation.from_matrix(pose[:3,:3]).as_quat()
    # Keep exact source quaternion coefficients on the original fixture. A matrix
    # round trip can change the convex-distance contact branch at the initial pose.
    if "source_palm_pose_world" in entry:
        exact = entry["source_palm_pose_world"]
        if not np.allclose(pose, pose_matrix(exact["position"], exact["xyzw"]), atol=1e-12, rtol=0.):
            raise ValueError("InconsistentSourcePose")
        position, xyzw = exact["position"], exact["xyzw"]
    axis = obj[:3,:3] @ np.asarray(entry["retreat_object"])
    if axis.shape != (3,) or not np.isclose(axis @ axis, 1.) or axis[2] <= 0.:
        raise ValueError("InvalidWristApproach")
    hand = O6Grasp()
    if entry["robot_hash"] != file_hash(ROOT / "o6_right.xml") or entry["robot_model"] != "o6_right":
        raise ValueError("RobotModelMismatch")
    def controls(named):
        if set(named) != set(hand.names):
            raise ValueError("ChannelMismatch")
        values = np.asarray([named[k] for k in hand.names], dtype=float)
        hand.expand(values)
        return values
    u, opening, goal = (controls(entry[k]) for k in ("u_grasp", "u_pregrasp", "u_squeeze"))
    expected_asset = entry["asset_ref"]["version"] if isinstance(entry["asset_ref"], dict) else sha256(scene.fixture_xml.encode()).hexdigest()
    if (entry["contact_regions"] != list(scene.allowed_regions) or entry["asset_hash"] != expected_asset
            or entry["frame"] != "object" or entry["closure_interpolation"] != "smoothstep"):
        raise ValueError("FixtureBindingMismatch")
    times = np.asarray(entry["closure_times_s"], dtype=float)
    if not np.allclose(times[[0,-1]], [.85, 1.4]):
        raise ValueError("UnsupportedClosureTiming")
    normalized = (times-times[0])/(times[-1]-times[0])
    frames = [controls(row) for row in entry["closure_keyframes"]]
    closure = FingerClosure(normalized, frames, channels=hand.names)
    closure.validate(opening, goal, hand.bounds, hand.names)
    if entry["preload_rad"] is not None and not np.allclose(goal, np.clip(u+entry["preload_rad"]*np.sign(u-opening), *hand.bounds.T), atol=1e-12, rtol=0):
        raise ValueError("SqueezeMismatch")
    c = GraspCandidate(0, tuple(position), tuple(xyzw),
                       tuple(u), tuple(hand.expand(u)), tuple(opening), (), None, 0., entry["score"], tuple(), tuple(axis))
    drive = WristDrive(1., 4., 550) if entry["physics_profile"] in (PHY_PROFILE,DISH_PROFILE) else None
    return scene, hand, c, closure, drive


def template_records(context, budget):
    import numpy as np
    from dexdemo.simulation.grasp_validation import evaluate_trace
    asset = context["asset"]
    report, case = archive_case(asset)
    wins = {a["candidate"] for a in case["attempts"] if a["closing"] and a["success"]}
    raw = sorted(case["candidates"], key=lambda c: (c["index"] not in wins, c["score"], c["index"]))
    context = dict(context, seed=report["seed"])
    for row in raw[:budget]:
        hashes = {"source_report": ARCHIVE_SHA}
        for a in case["attempts"]:
            if a["candidate"] != row["index"]:
                continue
            path = archive()/a["trace"]
            if file_hash(path) != a["sha256"]:
                raise ValueError("EvidenceHashMismatch")
            with np.load(path, allow_pickle=False) as trace:
                result = evaluate_trace(trace, float(trace["initial_gap_m"]))
                if result.success != a["success"] or (not a["closing"] and "ObjectSlip" not in result.failures):
                    raise ValueError("TraceGateMismatch")
            hashes[a["trace"]] = a["sha256"]
        grasp_id = f"v04_a/{asset}/{row['index']:03d}"
        if context["revision"] != f"{PROFILE}/{asset}":
            grasp_id += "/" + digest(context["revision"])[:16]
        yield source_record(parse_candidate(row), grasp_id=grasp_id,
                            backend="v04_a_geometric_archive", version=ARCHIVE_SHA, evidence=hashes, **context)


def record(*, verify):
    # Retained for pre-R1 evidence and the reproducible, pinned nominal source.
    _, _, _, scene, hand = read_source()
    return next(template_records(dict(scene=scene, hand=hand, asset="box", region="surface",
                                      revision=SCENE, profile=PROFILE, object_pose=None, seed=0), 1))


def index_data():
    path = storage()/"index.json"
    if not path.exists():
        return {"schema_version": 2, "entries": {}}
    data = json.loads(path.read_bytes())
    if data["schema_version"] == 1 and data["grasp_id"] == GRASP:
        pointer = {key:data[key] for key in ("run_id", "report_sha256")}
        return {"schema_version": 2, "entries": {GRASP: {"record":record(verify=True), "validation":pointer}}}
    if data["schema_version"] != 2 or not isinstance(data["entries"], dict):
        raise ValueError("IncompatibleIndex")
    if "run_id" in data and data["entries"][data["grasp_id"]]["validation"]["run_id"] != data["run_id"]:
        raise ValueError("IncompatibleIndex")
    return data


def store_records(records, pointer=None):
    import fcntl
    storage().mkdir(parents=True, exist_ok=True)
    with (storage()/".index.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        catalog = index_data()
        for row in records:
            for existing in catalog["entries"].values():
                old = existing["record"]
                if (old["scene_revision"] == row["scene_revision"] and old["asset_id"] == row["asset_id"]
                        and (row["object_pose"] != old["object_pose"] or row["asset_hash"] != old["asset_hash"])):
                    raise ValueError("SceneRevisionConflict")
            key = row["grasp_id"]
            existing = catalog["entries"].setdefault(key, {"record":row})
            if digest(existing["record"]) != digest(row):
                raise ValueError("CandidateIdConflict")
            if pointer is not None:
                existing["validation"] = pointer
                catalog.update(run_id=pointer["run_id"], grasp_id=key)
        with tempfile.NamedTemporaryFile(mode="w", dir=storage(), delete=False) as tmp:
            json.dump(catalog, tmp, allow_nan=False)
        os.replace(tmp.name, storage()/"index.json")


def verify_provenance(entry):
    hashes = entry["evidence_hashes"]
    if entry["backend"] == "v04_a_geometric_archive":
        _, case = archive_case(entry["asset_id"])
        known = {a["trace"]:a["sha256"] for a in case["attempts"]}
        if hashes.get("source_report") != ARCHIVE_SHA:
            raise ValueError("ArchiveHashMismatch")
        for name, expected in hashes.items():
            if name != "source_report" and (known.get(name) != expected or file_hash(archive()/name) != expected):
                raise ValueError("EvidenceHashMismatch")
    if entry["backend"] == "phy01_regenerated":
        directory = Path(os.environ["WA37_PHY01_ARCHIVE"])
        for name, expected in hashes.items():
            if Path(name).name != name or file_hash(directory/name) != expected:
                raise ValueError("EvidenceHashMismatch")


def checked_entry(item):
    import numpy as np
    from dexdemo.simulation.grasp_validation import evaluate_trace
    from dexdemo.simulation.wa37_release import evaluate_release
    entry, pointer = item["record"].copy(), item["validation"]
    if not re.fullmatch(r"validate-[a-z0-9_]{8}", pointer["run_id"]):
        raise ValueError("IncompatibleIndex")
    root = storage()/pointer["run_id"]
    if file_hash(root/"report.json") != pointer["report_sha256"]:
        raise ValueError("ReportHashMismatch")
    report = json.loads((root/"report.json").read_bytes())
    version = physics_version(entry["physics_profile"], legacy="record_sha256" not in report)
    if (not report["ok"] or report["grasp_id"] != entry["grasp_id"] or report["scene_ref"] != entry["scene_revision"]
            or report["physics_version"] != version or report["source_hashes"] != entry["evidence_hashes"]
            or report.get("record_sha256", "") != digest(entry) and not (
                "record_sha256" not in report and entry == record(verify=True))):
        raise ValueError("StaleValidation")
    verify_provenance(entry)
    wrist_inputs(entry)
    if entry.get("release_profile"):
        from dexdemo.simulation.wa37_supported_release import PROFILE as release_profile, check as evaluate_release
        if entry["release_profile"] != release_profile or entry["asset_id"] != "milk_carton_1":
            raise ValueError("UnsupportedReleaseProfile")
    for phase in ("nominal", "perturbed", "open"):
        name = phase + ".npz"
        path = root/name
        if file_hash(path) != report["evidence_hashes"][name]:
            raise ValueError("EvidenceHashMismatch")
        with np.load(path, allow_pickle=False) as trace:
            gate = evaluate_trace(trace, float(trace["initial_gap_m"]))
            if phase != "open" and (not gate.success or not evaluate_release(trace["release_samples"], trace["qpos"][0, -7:-4])["success"]):
                raise ValueError("PhysicalGateFailed")
            if phase == "open" and "ObjectSlip" not in gate.failures:
                raise ValueError("NegativeControlFailed")
    entry.update(validation_level="sim_verified", validation_run_id=pointer["run_id"],
                 evidence_hashes={**entry["evidence_hashes"], **report["evidence_hashes"]},
                 verified_phases=["lift", "hold", "release"],
                 validation_protocol="open_loop_vertical_lift_hold_release",
                 perturbation_world_m=report["perturbation_world_m"])
    return entry


def retrieve_grasps(*, object_id, scene_revision, region="surface", action="lift_hold", min_level="sim_verified",
                    top_k=1, robot_version="o6_right", physical_profile=None, allow_prior=False, asset_ref=None,
                    validation_scope=WRIST, object_pose=None):
    if type(top_k) is not int or top_k <= 0:
        return rejected("InvalidBudget", candidates=[])
    levels = ("generated", "kinematic_pass", "sim_verified")
    if min_level not in levels:
        return rejected("NoMatchingLevel", candidates=[])
    try:
        items = index_data()["entries"]
        if not items:
            return rejected("EmptyLibrary", candidates=[])
        found = []
        for key, item in items.items():
            row = item["record"]
            profile = physical_profile or (DISH_PROFILE if isinstance(row["asset_ref"], dict) else PROFILE)
            if (row["grasp_id"] != key or row["asset_id"] != object_id or row["robot_model"] != robot_version
                    or row["physics_profile"] != profile or row["region_ref"] != region
                    or (asset_ref is not None and asset_ref != row["asset_ref"])):
                continue
            exact = ((scene_revision, action, validation_scope) ==
                     (row["scene_revision"], row["task_scope"], row["validation_scope"])
                     and (object_pose is None or object_pose == row["object_pose"]))
            if not exact and (not allow_prior or min_level != "generated"):
                continue
            if "validation" in item:
                row = checked_entry(item)
            else:
                wrist_inputs(row)
                row = dict(row, validation_level="generated")
            if not exact:
                row = dict(row, source_validation_level=row["validation_level"], validation_level="generated",
                           prior_only=True, requested_scene_revision=scene_revision, requested_action=action,
                           requested_validation_scope=validation_scope)
                row.pop("verified_phases", None)
            if levels.index(row["validation_level"]) >= levels.index(min_level):
                found.append(row)
        found.sort(key=lambda r: (-levels.index(r.get("source_validation_level", r["validation_level"])), r["score"], r["grasp_id"]))
        return {"ok": True, "candidates":found[:top_k]} if found else rejected("NoMatchingScope", candidates=[])
    except ERRORS as exc:
        return rejected("EvidenceUnavailable", detail=str(exc), candidates=[])


def searched_records(context, budget, phy, orientation="vertical", first_prior=0):
    from dexdemo.planning.dexterous_grasp import DexterousGraspPlanner
    from scripts.v04_phy_v2_benchmark import staged_closure
    planner = DexterousGraspPlanner()
    scene, seed = context["scene"], context["seed"]
    evidence = {}
    if phy:
        # This archive saved trial indices/trace hashes; regenerate their original seeded proposals.
        directory = Path(os.environ["WA37_PHY01_ARCHIVE"])
        manifest = json.loads((directory/"manifest.json").read_bytes())
        report = json.loads((directory/"optimized.json").read_bytes())
        import mujoco
        if (mujoco.__version__ != manifest["mujoco"] or seed != manifest["seed"] or manifest["model"] != file_hash_robot()
                or manifest["proposal_budget"] != 24 or manifest["preload"] != .012
                or manifest["gain"] != 1. or manifest["cap_nm"] != 4.):
            raise ValueError("PhyArchiveMismatch")
        runs = next(group["runs"] for group in report if group["mu"] == .8)
        selected = {row["candidate"]:row for row in runs[:budget]}
        count = manifest["proposal_budget"]
        evidence = {name:file_hash(directory/name) for name in ("manifest.json", "optimized.json")}
    else:
        count = budget
    options = dict(orientation_search=orientation)
    from itertools import islice
    proposals = islice(planner.proposals(scene, count+first_prior, seed, **options),first_prior,None)
    for c, _, _ in proposals:
        hashes = evidence.copy()
        closure, preload = None, .004
        backend = "o6_geometric"
        if phy:
            if c.index not in selected:
                continue
            trial = selected[c.index]
            trace = directory/trial["trace"]
            if (trace.parent != directory or file_hash(trace) != trial["sha256"] or trial["table"] != 1.
                    or trial["mu"] != .8 or c.failures):
                raise ValueError("PhyTraceMismatch")
            hashes[trace.name] = trial["sha256"]
            backend, preload = "phy01_regenerated", manifest["preload"]
            closure, _ = staged_closure(scene, planner.hand, c, preload)
            if closure is None:
                raise ValueError("PhyClosureMismatch")
        version = file_hash(Path(__file__).with_name("dexterous_grasp.py"))
        identity = digest([context["asset"], context["region"], context["object_pose"], context["revision"], seed, version])
        if orientation != "vertical":
            identity = digest([identity,orientation])
        yield source_record(c, grasp_id=f"{backend}/{identity[:20]}/{c.index}", backend=backend,
                            version=version, evidence=hashes, closure=closure, preload=preload, **context)


def file_hash_robot():
    from dexdemo.simulation.o6 import ROOT
    return file_hash(ROOT/"o6_right.xml")


def import_record(row, context):
    # Accept executable candidate fields only. All authority and validation fields are reconstructed.
    key = row["grasp_id"]
    if not isinstance(key, str) or not key.strip() or len(key) > 512:
        raise ValueError("InvalidGraspId")
    if (row["asset_ref"] != context["asset"] or row["region_ref"] != context["region"]
            or row["physics_profile"] != context["profile"] or row["robot_model"] != "o6_right"):
        raise ValueError("ImportBindingMismatch")
    checked = dict(row, object_pose=context["object_pose"])
    if checked["object_pose"] != row["object_pose"]:
        checked.pop("source_palm_pose_world", None)
    _, _, c, closure, _ = wrist_inputs(checked)
    version = row["backend_version"]
    if not isinstance(version, str) or not version:
        raise ValueError("MissingBackendVersion")
    return source_record(c, grasp_id=key, backend="import/" + row["backend"], version=version,
                         evidence={"import_record":digest(row)}, preload=row["preload_rad"], closure=closure, **context)


def upstream_record(raw, context, backend):
    import numpy as np
    from dexdemo.planning.dexterous_grasp import GraspCandidate
    from .wa37_upstream import FILES
    hand = context["hand"]
    poses = raw["hand_poses"]
    def channel_vector(key):
        return tuple(poses[key][0][name] for name in hand.names)
    pose = raw["grasp_pose_world_wxyz"]
    u, opening = channel_vector("grasp_qpos"), channel_vector("pregrasp_qpos")
    candidate = GraspCandidate(0, pose[:3], np.roll(pose[3:], -1), u, tuple(hand.expand(u)), opening, (),
                               None, 0., 0., ())
    row = source_record(candidate, grasp_id=raw["grasp_id"], backend=backend, version=digest(FILES),
                        evidence={"upstream_candidate":raw["evidence_sha256"]}, preload=0., **context)
    # The upstream operator returns an independent six-channel squeeze command.
    row["u_squeeze"] = dict(zip(hand.names, channel_vector("squeeze_qpos")))
    row["closure_keyframes"][-1] = row["u_squeeze"]
    row["preload_rad"] = None
    return row


def generate_grasps(*, asset_ref, region_ref, robot_version, templates, budget, seed, scene_revision=None,
                    physical_profile=None, object_pose=None, candidates=None):
    if robot_version != "o6_right":
        return rejected("ModelOrRegionMismatch")
    if (type(budget) is not int or not 1 <= budget <= 256 or type(seed) is not int or not 0 <= seed < 2**32):
        return rejected("InvalidBudgetOrSeed")
    if not isinstance(templates, list) or len(templates) != 1:
        return rejected("UnknownTemplate")
    backend = templates[0]
    asset_id = asset_ref.get("instance") if isinstance(asset_ref, dict) else asset_ref
    profile = physical_profile or (DISH_PROFILE if isinstance(asset_ref, dict) else PHY_PROFILE if backend == "phy01" else PROFILE)
    revision = scene_revision or f"{profile}/{asset_id}"
    run_id = uuid4().hex
    try:
        from dexdemo.simulation.o6_grasp import O6Grasp
        if not isinstance(revision, str) or not revision:
            raise ValueError("InvalidSceneRevision")
        scene = fixture_for(asset_ref, profile, region_ref, object_pose)
        context = dict(scene=scene, hand=O6Grasp(), asset=asset_ref, region=region_ref, revision=revision,
                       profile=profile, object_pose=object_pose, seed=seed)
        response = {}
        if backend in ("v04_a", "v04_a_box"):
            if profile != PROFILE or (backend == "v04_a_box" and asset_ref != "box"):
                raise ValueError("ModelOrProfileMismatch")
            rows = list(template_records(context, budget))
        elif backend in ("phy01", "geometric", "geometric_side", "geometric_power"):
            if backend == "phy01" and profile != PHY_PROFILE:
                raise ValueError("ModelOrProfileMismatch")
            rows = list(searched_records(context, budget, backend == "phy01", "side_access" if backend=="geometric_side" else "vertical", 16 if backend=="geometric_power" else 0))
        elif backend == "task_conditioned":
            if profile != DISH_PROFILE or budget > 72:
                raise ValueError("UnsupportedTaskConditionedBudgetOrAsset")
            from .wa37_contact import task_records
            rows = list(task_records(context, budget))
        elif backend == "import":
            if not isinstance(candidates, list) or not candidates or len(candidates) > budget:
                raise ValueError("InvalidImportBudget")
            rows = [import_record(row, context) for row in candidates]
        elif backend in ("dexonomy", "grasp_admm"):
            dish = (asset_ref, object_pose) if isinstance(asset_ref,dict) and profile == DISH_PROFILE else None
            if budget != 1 or (dish is None and (asset_ref != "box" or profile != PROFILE)):
                raise ValueError("UnsupportedUpstreamFixture")
            from .wa37_upstream import run
            response = run(backend, seed, run_id, dish) if dish else run(backend, seed, run_id)
            if not response["ok"]:
                return response
            rows = [upstream_record(raw, context, backend) for raw in response["candidates"]]
        else:
            return rejected("UnknownTemplate")
        if not rows:
            return rejected("NoGeneratedCandidate", run_id=run_id, candidates=[])
        for row in rows:
            wrist_inputs(row)
        if profile == DISH_PROFILE:
            from .wa37_contact import contact_screen
            screened = [dict(row, contact_precheck=contact_screen(row)) for row in rows]
            rows = [row for row in screened if row["contact_precheck"]["ok"]]
            response["diagnostic_candidates"] = [row for row in screened if not row["contact_precheck"]["ok"]]
            if not rows:
                return {**response, **rejected("ContactPrecheckFailed", run_id=run_id, candidates=[])}
        store_records(rows)
        return {**response, "ok": True, "run_id": run_id, "method":backend, "candidates":rows}
    except ERRORS as exc:
        return rejected("GenerationUnavailable", detail=str(exc), run_id=run_id, candidates=[])


def validate_grasp(*, grasp_id, scene_ref, physical_profile, seed):
    if type(seed) is not int or seed != 0:
        return rejected("UnsupportedDeterministicSeed")
    try:
        import numpy as np
        from dexdemo.simulation.grasp_validation import validate_grasp as integrate
        from dexdemo.simulation.wa37_release import release
        item = index_data()["entries"].get(grasp_id)
        if item is None and (grasp_id, scene_ref, physical_profile) == (GRASP, SCENE, PROFILE):
            source = record(verify=True)
        elif item is None:
            return rejected("UnknownGrasp")
        else:
            source = item["record"]
        if (source["grasp_id"], source["scene_revision"], source["physics_profile"]) != (grasp_id, scene_ref, physical_profile):
            return rejected("NoMatchingScope")
        verify_provenance(source)
        scene, hand, candidate, closure, drive = wrist_inputs(source)
        if source["preload_rad"] is None:
            squeeze = tuple(source["u_squeeze"][name] for name in hand.names)
            candidate = replace(candidate, controls=squeeze, joints=tuple(hand.expand(squeeze)))
        storage().mkdir(parents=True, exist_ok=True)
        directory = Path(tempfile.mkdtemp(prefix="validate-", dir=storage()))
        if source.get("release_profile"):
            from dexdemo.simulation.wa37_supported_release import PROFILE as release_profile, release
            if source["release_profile"] != release_profile or source["asset_id"] != "milk_carton_1":
                raise ValueError("UnsupportedReleaseProfile")
        results, hashes = {}, {}
        for phase, close in (("nominal", True), ("open", False), ("perturbed", True)):
            trial = candidate
            if phase == "perturbed":
                trial = replace(candidate, position=tuple(np.asarray(candidate.position) + [.0002, 0., 0.]))
            release_data = {}
            def continue_after_hold(rig):
                release_data.update(release(rig, trial))
            gate, trace = integrate(scene, hand, trial, close=close, preload=source["preload_rad"] or 0.,
                                    drive=drive, closure=closure,
                                    after_hold=continue_after_hold if close else None)
            path = directory / (phase + ".npz")
            np.savez_compressed(path, **trace, **release_data.get("trace", {}))
            hashes[path.name] = file_hash(path)
            results[phase] = asdict(gate)
            if close:
                results[phase + "_release"] = release_data["result"]
        ok = bool(all(results[key]["success"] for key in
                      ("nominal", "nominal_release", "perturbed", "perturbed_release"))
                  and "ObjectSlip" in results["open"]["failures"])
        version = physics_version(physical_profile)
        result = dict(ok=ok, reason_code="Validated" if ok else "PhysicalGateFailed",
                      validation_scope=WRIST, validation_protocol="open_loop_vertical_lift_hold_release",
                      observation_source="oracle", robot_motion_authorized=False,
                      scene_ref=scene_ref, grasp_id=grasp_id, record_sha256=digest(source),
                      seed=seed, physics_version=version, perturbation_world_m=[.0002, 0., 0.],
                      source_hashes=source["evidence_hashes"], evidence_hashes=hashes,
                      run_id=directory.name, results=results)
        path = directory / "report.json"
        path.write_text(json.dumps(result, allow_nan=False, indent=2))
        if ok:
            store_records([source], {"run_id":directory.name, "report_sha256":file_hash(path)})
        return result
    except ERRORS as exc:
        return rejected("ValidationUnavailable", detail=str(exc))


TOOLS = {f.__name__: f for f in (generate_grasps, retrieve_grasps, validate_grasp)}
