"""Gesture view of the wrist-validated grasp library, and the gate on what an Agent may ask for.

Evidence level: Oracle wrist-rig MuJoCo. Grasps are looked up the way ``wa37_pickplace.pick_place`` does
(``index_data`` entry, wrist validation present, ``checked_entry``), then joined to the gesture key that the
gesture search recorded (loaded digits, where the thumb opposes them, palm tilt bin). Grip ranges come only
from ``scripts/grip_range_verify.py``, which reruns the unchanged ``hand_grasp_verify`` gates at each grip
offset. A gesture with no measured range can be listed but not commanded.
"""
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

DIGITS = ("thumb", "index", "middle", "ring", "pinky")
LEVELS = ("light", "normal", "firm")


def turned(raw, degrees):
    """The same grasp turned about the upright axis, as ``hand_grasp_publish`` stores it."""
    r = Rotation.from_euler("z", degrees, degrees=True)
    return dict(raw, position=r.apply(raw["position"]).tolist(), axis=r.apply(raw["axis"]).tolist(),
                rotvec=(r * Rotation.from_rotvec(raw["rotvec"])).as_rotvec().tolist())


def published_id(instance, raw):
    from .wa37_grasp import digest
    return f"o6_physics_search/{instance}/{digest(raw)[:16]}"


def search_grasps(instance, reports, turns=8):
    """Grasp id -> (verified raw grasp, turn in degrees) for every published copy of a passed grasp."""
    out = {}
    for path in reports:
        report = json.loads(Path(path).read_text())
        for row in report["candidates"]:
            if not row["ok"] or row["instance"].split("-s")[0] != instance:
                continue
            for k in range(turns):
                degrees = 360 * k / turns
                raw = turned(row["grasp"], degrees) if k else row["grasp"]
                out[published_id(instance, raw)] = (raw, degrees)
    return out


def palm_tilt_deg(entry):
    """Angle between the palm normal and straight down, in the upright object frame."""
    r = np.asarray(entry["T_object_palm"], dtype=float)[:3, :3]
    return float(np.degrees(np.arccos(np.clip(-r[2, 2], -1, 1))))


def gesture_id(instance, key):
    digits, thumb, tilt_bin = key
    return f"{instance}/{'+'.join(DIGITS[k] for k in digits)}/{thumb}/tilt{30 * tilt_bin}-{30 * tilt_bin + 30}"


def library_entries(instance):
    """Wrist-validated library records of one object, checked the way pick_place checks one."""
    from .wa37_grasp import checked_entry, index_data
    rows, rejected = [], {}
    for key, item in sorted(index_data()["entries"].items()):
        entry = item["record"]
        if entry["asset_id"] != instance:
            continue
        if not item.get("validation") or entry["grasp_id"] != key or entry["geometric_failures"]:
            rejected[key] = "WristValidationRequired"
            continue
        try:
            rows.append(checked_entry(item))
        except (ValueError, KeyError, OSError) as exc:
            rejected[key] = str(exc)
    return rows, rejected


def grip_range(ranges, grasp_ids):
    """The offsets at which every listed grasp passed every gate: the intersection of their ranges."""
    good = sorted(g for g in grasp_ids if g in ranges and ranges[g]["range_nm"] is not None)
    if not good:
        return None
    lo = max(ranges[g]["range_nm"][0] for g in good)
    hi = min(ranges[g]["range_nm"][1] for g in good)
    if lo > 0 or hi < 0:
        return None
    return dict(lo_nm=lo, hi_nm=hi, measured_on=good,
                failed_at_library_grip=sorted(g for g in grasp_ids if g in ranges and g not in good),
                unmeasured=sorted(g for g in grasp_ids if g not in ranges))


def gestures(instance, *, reports, ranges=None, entries=None):
    """Every gesture in the library for one object, with its grasps and its measured grip range."""
    ranges = ranges or {}
    if entries is None:
        entries, rejected = library_entries(instance)
    else:
        rejected = {}
    known = search_grasps(instance, reports)
    groups, unmatched = {}, []
    for entry in entries:
        found = known.get(entry["grasp_id"])
        if found is None or not found[0].get("gesture"):
            unmatched.append(entry["grasp_id"])
            continue
        raw, degrees = found
        digits, thumb, tilt_bin = raw["gesture"]
        key = (tuple(digits), thumb, int(tilt_bin))
        groups.setdefault(key, []).append((entry, raw, degrees))
    out = []
    for key, rows in sorted(groups.items(), key=lambda kv: gesture_id(instance, kv[0])):
        ids = [e["grasp_id"] for e, _, _ in rows]
        tilts = [palm_tilt_deg(e) for e, _, _ in rows]
        out.append(dict(
            gesture_id=gesture_id(instance, key), object_id=instance,
            loaded_digits=[DIGITS[k] for k in key[0]], thumb=key[1],
            palm_tilt_deg=dict(bin=[30 * key[2], 30 * key[2] + 30], min=min(tilts), max=max(tilts)),
            grasp_ids=ids, turns_deg=[d for _, _, d in rows],
            grip_range_nm=grip_range(ranges, ids),
            evidence_level="oracle_wrist_mujoco"))
    return dict(ok=bool(out), object_id=instance, gestures=out, unmatched=unmatched, rejected=rejected,
                reason_code=None if out else "NoValidatedGesture")


def load_ranges(path):
    """Grip ranges written by scripts/grip_range_verify.py, keyed by grasp id."""
    data = json.loads(Path(path).read_text())
    if data.get("gates") != "hand_grasp_verify" or data.get("drive_cap_nm") != 4.0:
        raise ValueError("RangeGatesMismatch")
    return {row["grasp_id"]: row for row in data["grasps"]}


def check_request(library, gesture, grip):
    """Control-side gate on an Agent grip request. Returns the static grip offset in N·m, or a refusal.

    ``grip`` is one of ``light`` (lower edge of the measured range), ``normal`` (the validated library
    grip, offset 0) or ``firm`` (upper edge), or an explicit offset in N·m inside the measured range.
    """
    found = [g for g in library["gestures"] if g["gesture_id"] == gesture]
    if not found:
        return dict(ok=False, reason_code="UnknownGesture")
    g = found[0]
    span = g["grip_range_nm"]
    if span is None:
        return dict(ok=False, reason_code="GripRangeUnmeasured", gesture_id=gesture)
    if isinstance(grip, str):
        if grip not in LEVELS:
            return dict(ok=False, reason_code="InvalidGrip")
        offset = {"light": span["lo_nm"], "normal": 0.0, "firm": span["hi_nm"]}[grip]
    elif isinstance(grip, (int, float)) and not isinstance(grip, bool) and np.isfinite(grip):
        offset = float(grip)
    else:
        return dict(ok=False, reason_code="InvalidGrip")
    if not span["lo_nm"] <= offset <= span["hi_nm"]:
        return dict(ok=False, reason_code="GripOutsideValidatedRange", requested_nm=offset,
                    range_nm=[span["lo_nm"], span["hi_nm"]])
    return dict(ok=True, gesture_id=gesture, offset_nm=offset, range_nm=[span["lo_nm"], span["hi_nm"]],
                grasp_ids=span["measured_on"])
