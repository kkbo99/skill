"""Re-score five original or eight reviewed Issue #46 matrices from frozen inputs."""

import argparse
import json
import math
import shutil
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.perception.pose46_evaluate import BASELINES, evaluate

# SHA256SUMS in the verified c1b42ee delivery.
PACKAGE_MANIFEST = "5cb05a6410a67e4e89fa2f212a047ea2b22cbb5abce222f5bd9a9dbf63d6053d"
REVIEW_MANIFEST = "eed49c0ab8ec30bb094627b04966d0176eb1ecdc4b34ab6beffc029bfe5e400c"
CORNER = ("clean-milk_carton-visible_corner", "fixed")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def verify_package(package, expected_manifest=PACKAGE_MANIFEST):
    sums = package / "SHA256SUMS"
    if digest(sums) != expected_manifest:
        raise ValueError("unknown package digest manifest")
    entries = sums.read_text().splitlines()
    for line in entries:
        expected, name = line.split("  ", 1)
        if digest(package / name) != expected:
            raise ValueError(f"archive checksum mismatch: {name}")
    return len(entries)


def compare_values(actual, archived, path=()):
    """Yield accepted roundoff, raising on structural, categorical or numeric drift."""
    location = ".".join(map(str, path))
    if type(actual) is not type(archived):
        raise ValueError(f"archived type mismatch: {location}")
    if isinstance(actual, dict):
        if actual.keys() != archived.keys():
            raise ValueError(f"archived fields differ: {location}")
        for key, value in actual.items():
            yield from compare_values(value, archived[key], (*path, key))
    elif isinstance(actual, list):
        if len(actual) != len(archived):
            raise ValueError(f"archived list length mismatch: {location}")
        for index, (a, b) in enumerate(zip(actual, archived)):
            yield from compare_values(a, b, (*path, index))
    elif isinstance(actual, float):
        if not (math.isfinite(actual) and math.isfinite(archived)):
            raise ValueError(f"nonfinite metric: {location}")
        if actual == archived:
            return
        delta = abs(actual - archived)
        # Absolute units cover metre-scale reductions and timing percentiles.
        close = delta <= 1e-12
        if path and path[-1] in ("direction_error_deg", "normal_error_deg"):
            # acos magnifies a few ulps of a 3-D dot product near alignment.
            # Bound the drift in both dot-product units and reported degrees.
            dot_delta = abs(
                math.cos(math.radians(actual)) - math.cos(math.radians(archived))
            )
            close = (
                0 <= min(actual, archived) <= max(actual, archived) <= 90
                and (close or (dot_delta <= 4 * math.ulp(1.0) and delta <= 2.5e-6))
            )
        if not close:
            raise ValueError(
                f"archived metric mismatch: {location}: {archived} vs {actual}"
            )
        yield {"field": location, "archived": archived, "rescored": actual}
    elif actual != archived:
        raise ValueError(f"archived value mismatch: {location}")


def compare_metrics(actual, archived):
    if len(actual) != len(archived):
        raise ValueError("archived metric row count mismatch")
    differences = []
    for measured, previous in zip(actual, archived):
        identity = {key: measured[key] for key in ("baseline", "key", "views")}
        differences.extend(
            {**identity, **diff} for diff in compare_values(measured, previous)
        )
    return differences


def check_corruptions(directory, config):
    path = directory / "B4.json"
    original = path.read_bytes()
    errors = {}
    for fault in (
        "missing_failure",
        "duplicate",
        "duplicate_replaces_failure",
        "unknown_key",
        "unknown_view",
        "wrong_baseline",
    ):
        payload = json.loads(original)
        rows = payload["rows"]
        i = next(i for i, r in enumerate(rows) if (r["key"], r["views"]) == CORNER)
        if fault == "missing_failure":
            rows.pop(i)
        elif fault == "duplicate":
            rows.append(rows[0])
        elif fault == "duplicate_replaces_failure":
            rows[i] = rows[0]
        elif fault == "unknown_key":
            rows[i]["key"] = "unlisted-case"
        elif fault == "unknown_view":
            rows[i]["views"] = "wrist"
        else:
            payload["baseline"] = "B3"
        write(path, payload)
        prior = [digest(directory / f) for f in ("metrics.json", "summary.json")]
        try:
            evaluate(directory, config)
        except ValueError as exc:
            errors[fault] = {"error": str(exc), "corrupted_b4_sha256": digest(path)}
        else:
            raise RuntimeError(f"corruption escaped validation: {fault}")
        if prior != [digest(directory / f) for f in ("metrics.json", "summary.json")]:
            raise RuntimeError("invalid matrix replaced previous scores")
    return errors


def rescore(package, output):
    package = package.resolve()
    if output.resolve().is_relative_to(package):
        raise ValueError("output must be outside the original archive")
    manifest = digest(package / "SHA256SUMS")
    review = manifest == REVIEW_MANIFEST
    checks = verify_package(package, REVIEW_MANIFEST if review else PACKAGE_MANIFEST)
    original = package / "baseline-c1b42ee" if review else package
    config = package / "source/config/perception/pose46-matrix.json"
    source = original / "source/logs/perception-v1/issue46"
    output.mkdir(parents=True, exist_ok=False)
    report = {
        "package_manifest_sha256": manifest,
        "verified_files": checks,
        "config_sha256": digest(config),
        "evaluator_sha256": digest(Path(__file__).with_name("pose46_evaluate.py")),
        "matrices": {},
    }
    inputs = [
        (f"{series}-{split}", source / series / split, source / series / split)
        for series in ("frozen-matrix", "b2-attribution")
        for split in ("development", "holdout")
    ]
    inputs.append(
        ("linux-holdout", source / "frozen-matrix/holdout", original / "linux")
    )
    if review:
        evidence = package / "evidence"
        for split in ("development", "holdout"):
            revised = evidence / f"revised-{split}"
            inputs.append((f"revised-{split}", revised, revised))
        inputs.append(
            ("linux-revised", evidence / "revised-holdout", evidence / "linux-revised")
        )
    for label, fixture, predictions in inputs:
        with TemporaryDirectory() as temp:
            work = Path(temp) / "split"
            shutil.copytree(fixture, work)
            # The review archived only the revised Linux B4. Its B0–B3
            # predictions and timings come from the revised holdout fixture.
            prediction_files = {
                b: (fixture if label == "linux-revised" and b != "B4" else predictions)
                / f"{b}.json"
                for b in BASELINES
            }
            for path in prediction_files.values():
                shutil.copy2(path, work)
            evaluate(work, config)
            metrics = read(work / "metrics.json")
            expected_count = 200 if label.endswith("-development") else 210
            if len(metrics) != expected_count:
                raise ValueError(f"{label}: expected {expected_count} scored rows")
            differences = compare_metrics(metrics, read(predictions / "metrics.json"))
            summary = read(work / "summary.json")
            summary_differences = list(
                compare_values(summary, read(predictions / "summary.json"))
            )
            saved = output / label
            saved.mkdir()
            for name in ("summary.json", "metrics.json"):
                shutil.copy2(work / name, saved)
            report["matrices"][label] = {
                "rows": len(metrics),
                "fixture": str(fixture.relative_to(package)),
                "predictions": str(predictions.relative_to(package)),
                "manifest_sha256": digest(fixture / "fixture/manifest.json"),
                "prediction_files": {
                    b: str(path.relative_to(package)) for b, path in prediction_files.items()
                },
                "prediction_sha256": {
                    b: digest(path) for b, path in prediction_files.items()
                },
                "archived_metrics_sha256": digest(predictions / "metrics.json"),
                "rescored_metrics_sha256": digest(saved / "metrics.json"),
                "archived_summary_sha256": digest(predictions / "summary.json"),
                "rescored_summary_sha256": digest(saved / "summary.json"),
                "floating_roundoff": differences,
                "summary_roundoff": summary_differences,
            }
            if label == "frozen-matrix-holdout":
                failure = next(
                    r
                    for r in metrics
                    if r["baseline"] == "B4" and (r["key"], r["views"]) == CORNER
                )
                if not failure["emitted"] or failure["correct_output"]:
                    raise ValueError("expected archived accepted corner failure")
                report["corruptions"] = {
                    "failure": failure,
                    "rejections": check_corruptions(work, config),
                }
    report["total_records"] = sum(m["rows"] for m in report["matrices"].values())
    write(output / "rescore.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "package", type=Path, help="extracted original or remediation review package"
    )
    parser.add_argument("output", type=Path, help="new evidence directory")
    args = parser.parse_args()
    rescore(args.package, args.output)
