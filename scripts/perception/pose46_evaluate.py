"""Independent metric scoring of frozen outputs in the simulated world frame.

An unoriented line/axis has no axial location, and a local plane has no unique
in-plane origin. Score their observable offset separately from raw displacement.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

BASELINES = tuple(f"B{i}" for i in range(5))
VIEW_CONDITIONS = ("fixed", "fixed+wrist")
NEGATIVES = {"short_arc", "isotropic_axis", "same_class_conflict", "thin_layers"}


def angle(u, v):
    return float(np.degrees(np.arccos(np.clip(abs(np.dot(u, v)), -1, 1))))


def metrics(pred, case, ref, points):
    task = case["task"]
    challenge = case["challenge"]
    origin = np.array(ref["origin_m"])
    direction = np.array(ref["direction"])
    rotation = np.array(ref["rotation"])
    if challenge == "visible_corner":
        origin = origin + rotation @ (np.array(ref["dimensions_m"]) / 2)
    if challenge in {"edge_tangent", "thin_layers"}:
        direction = rotation[:, 2]
    delta = np.array(pred["origin_m"]) - origin
    out = {
        "raw_reference_displacement_m": float(np.linalg.norm(delta)),
        "inlier_rms_m": pred["residual_m"],
    }
    measured_direction = np.asarray(pred["direction"])
    if task == "box":
        # Select the closest *surface* of the known cuboid, independently of
        # the predicted normal. The object's centre is not the target.
        dims = np.array(ref["dimensions_m"])
        local = delta @ rotation
        surface_errors = np.abs(abs(local) - dims / 2)
        axis = 2 if challenge == "single_face" else int(surface_errors.argmin())
        direction = rotation[:, axis]
        out["origin_error_m"] = float(surface_errors[axis])
        if challenge == "single_face" and pred.get("visible_extents_m") is not None:
            measured = np.sort(pred["visible_extents_m"])
            expected = np.sort(np.ptp((points - origin) @ rotation[:, :2], axis=0))
            if len(measured) == 2:
                out["visible_plane_span_error_m"] = float(
                    np.max(abs(measured - expected))
                )
                out["visible_plane_spans_m"] = expected.tolist()
    elif task == "corner":
        out["origin_error_m"] = out["raw_reference_displacement_m"]
        # A cuboid vertex has three admissible local face normals.
        direction = rotation[:, int(np.argmax(abs(rotation.T @ measured_direction)))]
    elif task in {"line", "cylinder", "edge"}:
        out["origin_error_m"] = float(np.linalg.norm(np.cross(delta, direction)))
    elif task == "plane":
        out["origin_error_m"] = float(abs(delta @ direction))
    else:
        out["origin_error_m"] = out["raw_reference_displacement_m"]
    out["direction_error_deg"] = angle(measured_direction, direction)
    if task in {"plane", "circle", "corner", "box"}:
        out["normal_error_deg"] = out["direction_error_deg"]
    if task == "edge" and pred.get("normal") is not None:
        out["normal_error_deg"] = angle(pred["normal"], rotation[:, 2])
    if pred["radius_m"] is not None and ref["radius_m"] is not None:
        out["radius_error_m"] = float(abs(pred["radius_m"] - ref["radius_m"]))
    return out


def validation_distances(pred, task, points):
    """Evaluate on reserved depth pixels; no PCL normal score or fitter helper."""
    q = points - pred["origin_m"]
    n = np.array(pred["direction"])
    height = q @ n
    radial = np.linalg.norm(q - height[:, None] * n, axis=1)
    if task == "circle":
        return np.hypot(height, radial - pred["radius_m"])
    if task == "cylinder":
        return abs(radial - pred["radius_m"])
    if task == "line":
        return radial
    if task == "box" and pred.get("visible_planes"):
        return np.min(
            [
                abs((points - face["origin_m"]) @ face["normal"])
                for face in pred["visible_planes"]
            ],
            axis=0,
        )
    if task == "edge":
        if "boundary_points_m" not in pred:
            return radial  # PCA supplies an unbounded line hypothesis.
        a, b = np.asarray(pred["boundary_points_m"])
        span = b - a
        t = np.clip(((points - a) @ span) / (span @ span), 0, 1)
        return np.linalg.norm(points - a - t[:, None] * span, axis=1)
    if task == "corner":
        # The support ROI is a set of surfaces, not a cloud of vertex samples.
        # The independent benchmark scores the actual vertex offset separately.
        return abs(height)
    return abs(height)


def summarize(rows):
    accepted = [r for r in rows if r["emitted"]]
    negatives = [r for r in rows if r["must_reject"]]
    return {
        "rows": len(rows),
        "emitted": len(accepted),
        "correct": sum(r["correct_output"] for r in rows),
        "output_rate": len(accepted) / len(rows),
        "incorrect_accepted": sum(not r["correct_output"] for r in accepted),
        "must_reject": len(negatives),
        "false_accepted": sum(r["emitted"] for r in negatives),
        "false_accept_rate": sum(r["emitted"] for r in negatives) / len(negatives)
        if negatives
        else None,
        "rejection_reasons": dict(
            Counter(r["reason"] for r in rows if not r["emitted"])
        ),
    }


def finite_geometry(data, field, *shapes):
    """Read a JSON number or array without coercing numeric strings."""
    try:
        value = np.asarray(data.get(field))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid {field}: malformed array") from exc
    if (
        value.shape not in shapes
        or value.dtype.kind not in "ifu"
        or not np.isfinite(value).all()
    ):
        raise ValueError(f"invalid {field}: expected finite numeric shape in {shapes}")
    return value.astype(float)


def unit_vector(data, field):
    vector = finite_geometry(data, field, (3,))
    if abs(np.linalg.norm(vector) - 1.0) > 1e-6:
        raise ValueError(f"invalid {field}: expected a unit vector")


def validate_prediction(pred, task):
    if not isinstance(pred, dict):
        raise TypeError("invalid prediction object")
    status = pred.get("status")
    if status == "unknown":
        return
    radial = task in ("circle", "cylinder")
    if status != ("symmetric" if radial else "partial"):
        raise ValueError(f"invalid prediction status {status!r} for {task}")
    finite_geometry(pred, "origin_m", (3,))
    unit_vector(pred, "direction")
    if finite_geometry(pred, "residual_m", ()) < 0:
        raise ValueError("negative residual_m")
    if radial and finite_geometry(pred, "radius_m", ()) <= 0:
        raise ValueError(f"invalid radius_m for {task}")
    if not radial and pred.get("radius_m") is not None:
        raise ValueError(f"unexpected radius_m for {task}")
    if pred.get("normal") is not None:
        unit_vector(pred, "normal")
    if (
        "visible_extents_m" in pred
        and (finite_geometry(pred, "visible_extents_m", (2,), (3,)) < 0).any()
    ):
        raise ValueError("negative visible_extents_m")
    if "visible_planes" in pred:
        planes = pred["visible_planes"]
        if not isinstance(planes, list) or not planes:
            raise ValueError("invalid visible_planes")
        for face in planes:
            if not isinstance(face, dict):
                raise TypeError("invalid visible_planes face")
            finite_geometry(face, "origin_m", (3,))
            unit_vector(face, "normal")
    if "boundary_points_m" in pred:
        a, b = finite_geometry(pred, "boundary_points_m", (2, 3))
        if np.linalg.norm(a - b) == 0:
            raise ValueError("invalid boundary_points_m: coincident endpoints")
    if "visible_obb_origin_m" in pred:
        finite_geometry(pred, "visible_obb_origin_m", (3,))
    if "visible_obb_axes" in pred:
        axes = finite_geometry(pred, "visible_obb_axes", (3, 3))
        if not np.allclose(axes.T @ axes, np.eye(3), atol=1e-6, rtol=0):
            raise ValueError("invalid visible_obb_axes: expected orthonormal axes")


def load_matrix(directory):
    """Validate all identities before reading geometry or writing any scores."""
    cases = json.loads((directory / "fixture/manifest.json").read_text())
    if not isinstance(cases, list) or not cases:
        raise ValueError("missing fixture manifest cases")
    manifest = {}
    for case in cases:
        key = case.get("key")
        if not isinstance(key, str) or not key:
            raise ValueError("missing fixture manifest key")
        if key in manifest:
            raise ValueError(f"duplicate fixture manifest key: {key!r}")
        manifest[key] = case
    expected = {(key, view) for key in manifest for view in VIEW_CONDITIONS}
    for path in directory.glob("B*.json"):
        if path.stem[1:].isdigit() and path.stem not in BASELINES:
            raise ValueError(f"unexpected baseline prediction file: {path.name}")
    payloads = {}
    for baseline in BASELINES:
        path = directory / f"{baseline}.json"
        if not path.is_file():
            raise ValueError(f"missing baseline prediction file: {path.name}")
        payload = json.loads(path.read_text())
        if payload.get("baseline") != baseline:
            raise ValueError(
                f"{path.name}: expected baseline {baseline}, got {payload.get('baseline')!r}"
            )
        if not isinstance(payload.get("rows"), list):
            raise TypeError(f"{baseline}: expected a list of prediction rows")
        seen = set()
        for row in payload["rows"]:
            if row.get("baseline", baseline) != baseline:
                raise ValueError(
                    f"{baseline}: conflicting row baseline {row['baseline']!r}"
                )
            key, view = row.get("key"), row.get("views")
            if not isinstance(key, str) or not isinstance(view, str):
                raise TypeError(
                    f"{baseline}: invalid prediction identity {(key, view)!r}"
                )
            pair = (key, view)
            if pair not in expected:
                raise ValueError(f"{baseline}: unexpected prediction {pair!r}")
            if pair in seen:
                raise ValueError(f"{baseline}: duplicate prediction {pair!r}")
            try:
                validate_prediction(row.get("prediction"), manifest[key]["task"])
            except (ValueError, TypeError) as exc:
                raise ValueError(f"{baseline} {pair!r}: {exc}") from exc
            seen.add(pair)
        missing = expected - seen
        if missing:
            raise ValueError(f"{baseline}: missing predictions: {sorted(missing)!r}")
        payloads[baseline] = payload
    return manifest, payloads


def evaluate(directory, config):
    manifest, payloads = load_matrix(directory)
    limits = json.loads(config.read_text())
    all_rows = []
    summary = {}
    for baseline, payload in payloads.items():
        rows = []
        for sample in payload["rows"]:
            case = manifest[sample["key"]]
            ref = json.loads(
                (directory / case["condition"] / "oracle/truth.json").read_text()
            )[case["instance"]]
            pred = sample["prediction"]
            emitted = pred["status"] != "unknown"
            negative = case["challenge"] in NEGATIVES
            m = {}
            if emitted:
                clouds = [
                    np.load(directory / f"fixture/{case['key']}-{view}.npy")
                    for view in sample["views"].split("+")
                ]
                held = np.vstack(
                    [
                        np.load(directory / f"validation/{case['key']}-{view}.npy")
                        for view in sample["views"].split("+")
                    ]
                )
                m = metrics(pred, case, ref, np.vstack([*clouds, held]))
                distances = validation_distances(pred, case["task"], held)
                m["reserved_depth_points"] = len(held)
                if len(held):
                    m["reserved_rms_m"] = float(np.sqrt(np.mean(distances**2)))
                    m["reserved_within_tolerance_fraction"] = float(
                        np.mean(distances <= limits["tolerance_m"])
                    )
            good = (
                emitted
                and not negative
                and all(
                    m.get(k, 0) <= limits[threshold]
                    for k, threshold in (
                        ("origin_error_m", "max_origin_error_m"),
                        ("direction_error_deg", "max_direction_error_deg"),
                        ("normal_error_deg", "max_direction_error_deg"),
                        ("radius_error_m", "max_radius_error_m"),
                        (
                            "visible_plane_span_error_m",
                            "max_visible_plane_span_error_m",
                        ),
                    )
                )
            )
            if case["task"] in {"circle", "cylinder"} and (
                "radius_error_m" not in m or pred["status"] != "symmetric"
            ):
                good = False
            if case["task"] == "edge" and "normal_error_deg" not in m:
                good = False
            if case["challenge"] == "single_face" and (
                pred["status"] != "partial" or "visible_plane_span_error_m" not in m
            ):
                good = False
            rows.append(
                dict(
                    baseline=baseline,
                    views=sample["views"],
                    key=case["key"],
                    task=case["task"],
                    must_reject=negative,
                    emitted=emitted,
                    correct_output=good,
                    reason=pred["reason"],
                    **m,
                )
            )
        all_rows.extend(rows)
        summary[baseline] = dict(
            **summarize(rows),
            by_view={
                view: summarize([r for r in rows if r["views"] == view])
                for view in VIEW_CONDITIONS
            },
            cold_first_estimate_ms=payload["cold_first_estimate_ms"],
            peak_rss_mib=payload["peak_rss_mib"],
        )
        for metric in ("cpu_ms", "elapsed_ms"):
            values = [row[metric] for row in payload["rows"]]
            summary[baseline][metric] = dict(
                zip(("p50", "p95"), np.percentile(values, [50, 95]).tolist())
            )
    (directory / "metrics.json").write_text(
        json.dumps(all_rows, indent=2, allow_nan=False)
    )
    (directory / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument(
        "--config", type=Path, default=Path("config/perception/pose46-matrix.json")
    )
    args = parser.parse_args()
    evaluate(args.directory, args.config)
