"""Content-addressed, offline review evidence for experimental VLM proposals."""
from dataclasses import dataclass
from hashlib import file_digest
from pathlib import Path

import numpy as np

from .semantic_trust import _digest, _json_object


@dataclass(frozen=True)
class ImageView:
    """Axis-aligned crop in original edge pixels, resized to the supplied dimensions."""
    image_index: int
    original_size: tuple[int, int]
    crop: tuple[int, int, int, int]
    size: tuple[int, int]

    def __post_init__(self):
        if type(self.image_index) is not int or self.image_index < 0:
            raise ValueError("invalid image index")
        for field, length in ((self.original_size, 2), (self.crop, 4), (self.size, 2)):
            if len(field) != length or any(type(n) is not int for n in field):
                raise ValueError("image transform requires integer dimensions")
        w, h = self.original_size
        l, t, r, b = self.crop
        if not (0 <= l < r <= w and 0 <= t < b <= h and min(self.size) > 0):
            raise ValueError("invalid image crop or resolution")

    def to_original(self, image_index, coordinates):
        """Map a point or half-open box, refusing swapped frames and out-of-view predictions."""
        if type(image_index) is not int or image_index != self.image_index:
            raise ValueError("proposal belongs to a different image")
        coords = np.asarray(coordinates)
        if coords.dtype.kind not in "uif" or coords.shape not in {(2,), (4,)} or not np.isfinite(coords).all():
            raise ValueError("invalid proposal coordinates")
        pairs = coords.reshape(-1, 2)
        if np.any(pairs < 0) or np.any(pairs[0] >= self.size):
            raise ValueError("point or box origin outside crop")
        if len(pairs) == 2 and (np.any(pairs[1] > self.size) or np.any(pairs[1] <= pairs[0])):
            raise ValueError("invalid box in crop")
        bounds = np.asarray(self.crop).reshape(2, 2)
        return tuple((bounds[0] + pairs * (bounds[1] - bounds[0]) / self.size).ravel())


def verify_review_bundle(directory, receipt_path):
    """Verify exact report, frozen policy and referenced content against external review receipt.

    Returns diagnostic evidence only. Acceptance for robot use requires the existing
    semantic ingress and independent downstream checks.
    """
    root = Path(directory).resolve()
    receipt_path = Path(receipt_path).resolve()
    if receipt_path.is_relative_to(root):
        raise ValueError("review receipt must be supplied separately")
    receipt = _json_object(receipt_path.read_bytes(), "grounding receipt")
    if set(receipt) != {"schema", "report_sha256", "policy_sha256"} or receipt["schema"] != "sem44-receipt-1":
        raise ValueError("invalid grounding receipt")

    def checked(name, expected):
        path = (root / name).resolve()
        if not path.is_relative_to(root) or not _digest(expected):
            raise ValueError("invalid evidence reference")
        with path.open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError("grounding evidence digest mismatch")
        return path

    report = _json_object(checked("report.json", receipt["report_sha256"]).read_bytes(), "grounding report")
    policy = _json_object(checked("policy.json", receipt["policy_sha256"]).read_bytes(), "grounding policy")
    if (report.get("schema") != "sem44-review-1" or policy.get("schema") != "sem44-policy-1"
            or report.get("policy_sha256") != receipt["policy_sha256"]):
        raise ValueError("unbound grounding policy")
    evidence = report.get("files")
    if not isinstance(evidence, dict) or not evidence:
        raise ValueError("missing grounding evidence")
    for name, digest in evidence.items():
        checked(name, digest)
    for role in ("requests", "model_manifest", "prompt_source", "inference", "predictions"):
        name = policy.get(role)
        if name not in evidence:
            raise ValueError(f"missing bound {role}")
    return report
