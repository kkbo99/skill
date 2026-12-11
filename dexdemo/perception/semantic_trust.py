"""Trust checks for the reviewed SEM-SPEC-01 offline replay profile.

The deployment operator supplies the receipt from trusted review storage.
Inference outputs are evidence and supply no trust roots.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
from types import MappingProxyType

from .semantic_observation import ModelProvenance, SemanticQuery, load_semantic_observation


RECEIPT_SCHEMA = "sem42-trust-receipt-1"
MODEL_SOURCE = "Meta SAM 3.1 Multiplex"
# The predictor, model loader and serialization inputs from the reviewed 00c24fe run.
APPROVED_PREDICTION_SOURCES = {
    "scripts/perception/sem42_predict.py": "a4dd7a12d0afb82d854c4533a538901927ac2e708407f653626e01616c7cab14",
    "scripts/perception/sam31_experiment.py": "aa7f0f853bed0df7cdef96a48b8dda4255562e8a5c125ed2f013dcd7223a5777",
    "dexdemo/perception/semantic_observation.py": "447da6b81de0dbd1a560d1168f4ddfa58b8626715e84b40623202120384ab480",
    "dexdemo/perception/rgbd.py": "fb873c0e1a8e890f688cc948f6e70c1bde9485f3426009a6af58ce25dfe81f5c",
}


def _digest(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _unique_fields(fields):
    result = dict(fields)
    if len(result) != len(fields):
        raise ValueError("repeated field in semantic replay evidence")
    return result


def _json_object(data, name):
    try:
        parsed = json.loads(data, object_pairs_hook=_unique_fields)
    except (ValueError, UnicodeError) as error:
        raise ValueError(f"invalid semantic replay {name}") from error
    if not isinstance(parsed, dict):
        raise ValueError(f"invalid semantic replay {name}")
    return parsed


def _same_json(actual, expected):
    return json.dumps(actual, sort_keys=True) == json.dumps(expected, sort_keys=True)


@dataclass(frozen=True)
class AuthorizedSemanticImage:
    case: str
    artifact_sha256: str
    semantic_digest: str
    observation_digest: str
    queries: tuple[SemanticQuery, ...]


@dataclass(frozen=True)
class TrustedSemanticRun:
    provenance: ModelProvenance
    images: Mapping[tuple[str, str], AuthorizedSemanticImage]

    def load_artifact(self, path, *, scene, image):
        record = self.images.get((scene, image))
        if record is None:
            raise ValueError("semantic observation is outside the trusted image index")
        try:
            data = path.read_bytes()
        except OSError as error:
            raise ValueError("semantic observation artifact is unavailable") from error
        if sha256(data).hexdigest() != record.artifact_sha256:
            raise ValueError("semantic observation artifact changed after inference")
        evidence = load_semantic_observation(BytesIO(data))
        if evidence.provenance != self.provenance:
            raise ValueError("semantic replay artifact provenance differs from the trusted policy")
        if (evidence.digest != record.semantic_digest
                or evidence.binding.observation_digest != record.observation_digest):
            raise ValueError("semantic artifact does not match the trusted report image")
        if evidence.queries != record.queries:
            raise ValueError("semantic artifact queries do not match the frozen manifest")
        return evidence


def load_trusted_semantic_run(predictions, manifest_path, frozen_policy_path, receipt_path):
    """Verify the report and policy against a separately supplied, operator-trusted receipt."""
    from scripts.perception.sem42_predict import CHECKPOINT_SHA256, META_ENTRY_POINTS, META_REVISION, POLICY, parse_cases

    predictions = Path(predictions)
    receipt_path = Path(receipt_path)
    if receipt_path.resolve().is_relative_to(predictions.resolve()):
        raise ValueError("semantic trust receipt must come from outside the prediction directory")
    receipt = _json_object(receipt_path.read_bytes(), "trust receipt")
    if receipt.get("schema") == "sem45-offline-operator-1":
        return _load_astra_capture(predictions, manifest_path, frozen_policy_path, receipt)
    if (set(receipt) != {"schema", "report_sha256", "frozen_policy_sha256", "device"}
            or receipt["schema"] != RECEIPT_SCHEMA
            or not all(_digest(receipt[name]) for name in ("report_sha256", "frozen_policy_sha256"))
            or not isinstance(receipt["device"], str) or not receipt["device"].strip()):
        raise ValueError("invalid semantic trust receipt")

    report_data = (predictions / "report.json").read_bytes()
    if sha256(report_data).hexdigest() != receipt["report_sha256"]:
        raise ValueError("semantic replay report digest differs from the trusted receipt")
    report = _json_object(report_data, "report")
    frozen_data = Path(frozen_policy_path).read_bytes()
    if sha256(frozen_data).hexdigest() != receipt["frozen_policy_sha256"]:
        raise ValueError("semantic replay frozen policy digest differs from the trusted receipt")
    frozen = _json_object(frozen_data, "frozen policy")

    manifest = Path(manifest_path).read_bytes()
    if frozen.get("manifest_sha256") != sha256(manifest).hexdigest():
        raise ValueError("semantic replay manifest mismatch")
    sources = frozen.get("source_files")
    if (frozen.get("schema") != "sem42-policy-1" or frozen.get("model_revision") != META_REVISION
            or frozen.get("checkpoint_sha256") != CHECKPOINT_SHA256
            or frozen.get("meta_entry_points") != META_ENTRY_POINTS or not _same_json(frozen.get("policy"), POLICY)
            or not isinstance(sources, dict) or any(not _digest(value) for value in sources.values())
            or any(sources.get(name) != digest for name, digest in APPROVED_PREDICTION_SOURCES.items())):
        raise ValueError("semantic replay frozen policy is outside the approved official SAM profile")
    if (report.get("schema") != "sem42-run-1"
            or report.get("frozen_policy_sha256") != receipt["frozen_policy_sha256"]
            or any(not _same_json(report.get(name), expected)
                   for name, expected in frozen.items() if name != "schema")):
        raise ValueError("semantic replay report does not match the trusted frozen policy")
    cuda = report.get("cuda")
    if (report.get("device") != receipt["device"]
            or not isinstance(cuda, str) or not re.fullmatch(r"\d+\.\d+", cuda)):
        raise ValueError("semantic replay device or CUDA runtime differs from the approved deployment")

    images = _index_images(parse_cases(_json_object(manifest, "manifest")), report.get("images"))
    return TrustedSemanticRun(ModelProvenance(MODEL_SOURCE, META_REVISION, CHECKPOINT_SHA256, POLICY),
                              MappingProxyType(images))


def _index_images(cases, report_images):
    expected = {}
    for case in cases:
        queries = tuple(SemanticQuery(q["role"], q["text"], q["label"], q.get("parent")) for q in case["prompts"])
        for image in case["images"]:
            key = (case["scene"], image)
            if key in expected:
                raise ValueError("multiple semantic entries for one capture")
            expected[key] = (case["id"], queries)
    if not isinstance(report_images, list):
        raise ValueError("invalid trusted report images")
    images = {}
    for row in report_images:
        if not isinstance(row, dict) or any(not isinstance(row.get(name), str) for name in ("scene", "image", "case")):
            raise ValueError("invalid image entry in the trusted semantic report")
        key = (row["scene"], row["image"])
        if key not in expected or key in images or row["case"] != expected[key][0]:
            raise ValueError("semantic replay observation index mismatch")
        digests = tuple(row.get(name) for name in ("semantic_sha256", "semantic_digest", "observation_digest"))
        if not all(map(_digest, digests)):
            raise ValueError("invalid image digest in the trusted semantic report")
        images[key] = AuthorizedSemanticImage(row["case"], *digests, expected[key][1])
    if images.keys() != expected.keys():
        raise ValueError("semantic replay observation index mismatch")
    return images

def _load_astra_capture(predictions, manifest_path, policy_path, receipt):
    """The operator-controlled receipt pins this exact offline release and its two views."""
    from scripts.perception.sem42_predict import CHECKPOINT_SHA256, META_REVISION
    from scripts.perception.sem45_publish import CONTEXT, POLICY, SAM_REPORT, SCOPE
    from scripts.perception.sem53_astra import MODEL, PLAN_HASH

    if (set(receipt) != {"schema", "scope", "report_sha256", "approval_reference"}
            or receipt["scope"] != SCOPE or not _digest(receipt["report_sha256"])
            or not isinstance(receipt["approval_reference"], str) or not receipt["approval_reference"].strip()):
        raise ValueError("invalid operator approval")
    def checked(path, expected):
        data = Path(path).read_bytes()
        if sha256(data).hexdigest() != expected:
            raise ValueError("approved semantic evidence mismatch")
        return _json_object(data, "Astra replay")

    report = checked(predictions / "report.json", receipt["report_sha256"])
    if report["schema"] != "sem45-candidate-1" or report["scope"] != SCOPE:
        raise ValueError("outside approved offline scope")
    manifest = checked(manifest_path, report["manifest_sha256"])
    recipe = checked(policy_path, report["recipe_sha256"])
    expected = dict(schema="sem45-astra-box-1", scope=SCOPE, astra_model=MODEL, cloud_weights=None,
                    association_policy_sha256=POLICY, capture_index_sha256=CONTEXT, sam_report_sha256=SAM_REPORT,
                    plan_sha256=PLAN_HASH, revision=META_REVISION, checkpoint_sha256=CHECKPOINT_SHA256)
    if manifest["schema"] != "sem45-index-1" or any(recipe.get(k) != v for k,v in expected.items()):
        raise ValueError("unrecognized Astra replay profile")
    images = {}
    for row in manifest["rows"]:
        if row["case"] not in ("r0161", "r0172"):
            continue
        query = SemanticQuery(**row["query"])
        key = (row["scene"], row["image"])
        expected_view = "00-fixed" if row["case"] == "r0161" else "00-wrist"
        if (key != ("worker_c_c1", expected_view) or key in images
                or query != SemanticQuery("object", "plate", "plate")):
            raise ValueError("outside approved object and capture")
        checked(predictions / (row["case"] + ".json"), row["lineage_sha256"])
        images[key] = AuthorizedSemanticImage(row["case"], row["semantic_sha256"], row["semantic_digest"],
                                              row["observation_digest"], (query,))
    if len(images) != 2:
        raise ValueError("incomplete approved capture pair")
    provenance = ModelProvenance("Astra locator / Meta SAM 3.1 Multiplex", META_REVISION, CHECKPOINT_SHA256, recipe)
    return TrustedSemanticRun(provenance, MappingProxyType(images))
