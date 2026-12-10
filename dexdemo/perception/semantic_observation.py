"""Versioned, frame-bound instance predictions for isolated SAM inference."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from hashlib import sha256
import json
from math import isfinite
from numbers import Real
import re
from sys import float_info
from types import MappingProxyType
from typing import TYPE_CHECKING
from zipfile import BadZipFile

import numpy as np

from .rgbd import RGBDFrame, array_digest, observation_digest

if TYPE_CHECKING:
    from .scene_geometry import InstanceMask


SCHEMA_VERSION = "semantic-observation-1"


def _require_text(value, name):
    if type(value) is not str or not value.strip():
        raise ValueError(f"{name} requires nonempty text")


def _require_hex(value, length, name):
    if type(value) is not str or not re.fullmatch(f"[a-f0-9]{{{length}}}", value):
        raise ValueError(f"invalid {name}")


def _canonical_json(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=True, allow_nan=False, separators=(",", ":"))


def _freeze_config(value):
    if isinstance(value, Mapping) and all(type(key) is str for key in value):
        return MappingProxyType({key: _freeze_config(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_config(item) for item in value)
    if value is None or type(value) in (str, int, bool) or (type(value) is float and isfinite(value)):
        return value
    raise ValueError("configuration must contain only finite JSON data")


def _config_json_value(value):
    if isinstance(value, Mapping):
        return {key: _config_json_value(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_config_json_value(item) for item in value]
    return value


def _finite_number(value):
    return (isinstance(value, Real) and not isinstance(value, (bool, np.bool_))
            and -float_info.max <= value <= float_info.max)


@dataclass(frozen=True)
class FrameBinding:
    observation_digest: str
    camera: str
    base: str
    clock: str
    scene_version: str
    times_ns: tuple[int, int, int]
    image_shape: tuple[int, int]
    calibration: str
    intrinsics_digest: str
    extrinsics_digest: str

    def __post_init__(self):
        for name in ("observation_digest", "intrinsics_digest", "extrinsics_digest"):
            _require_hex(getattr(self, name), 64, name)
        for name in ("camera", "base", "clock", "scene_version", "calibration"):
            _require_text(getattr(self, name), name)
        for name, length, minimum in (("times_ns", 3, 0), ("image_shape", 2, 1)):
            values = getattr(self, name)
            if (not isinstance(values, (tuple, list)) or len(values) != length
                    or any(type(value) is not int or value < minimum for value in values)):
                raise ValueError(f"invalid frame binding {name}")
            object.__setattr__(self, name, tuple(values))

    @classmethod
    def from_frame(cls, frame: RGBDFrame, calibration: str) -> FrameBinding:
        """Capture the full observation binding before invoking the predictor."""
        if not isinstance(frame, RGBDFrame):
            raise ValueError("frame binding requires an RGBDFrame")
        return cls(observation_digest(frame), frame.camera, frame.base, frame.clock,
                   frame.scene_version, frame.times_ns, frame.depth_m.shape, calibration,
                   array_digest(frame.K), array_digest(frame.T_base_optical))


@dataclass(frozen=True)
class ModelProvenance:
    model_source: str
    source_revision: str
    weights_sha256: str
    config: Mapping

    def __post_init__(self):
        _require_text(self.model_source, "model source")
        _require_hex(self.source_revision, 40, "model source revision")
        _require_hex(self.weights_sha256, 64, "model weights digest")
        if not isinstance(self.config, Mapping):
            raise ValueError("model configuration must be a JSON object")
        object.__setattr__(self, "config", _freeze_config(self.config))


@dataclass(frozen=True)
class SemanticQuery:
    role: str
    prompt: str
    label: str
    parent: str | None = None

    def __post_init__(self):
        if type(self.role) is not str or self.role not in ("object", "part", "negative"):
            raise ValueError("invalid semantic query role")
        _require_text(self.prompt, "query prompt")
        _require_text(self.label, "query label")
        if self.role == "part":
            _require_text(self.parent, "part parent label")
        elif self.parent is not None:
            raise ValueError("parent labels are valid only for part queries")


@dataclass(frozen=True, eq=False)
class SemanticDetection:
    """One prediction, with XYXY coordinates in original image-edge pixels."""

    local_id: str
    query_index: int
    mask: np.ndarray
    box_xyxy: tuple[float, float, float, float]
    score: float

    def __post_init__(self):
        _require_text(self.local_id, "local instance ID")
        if type(self.query_index) is not int or self.query_index < 0:
            raise ValueError("invalid detection query index")
        if not isinstance(self.mask, np.ndarray) or self.mask.dtype != bool:
            raise ValueError("detection mask must be a Boolean array")
        if self.mask.ndim != 2:
            raise ValueError("detection mask must have a two-dimensional shape")
        if (not isinstance(self.box_xyxy, (tuple, list, np.ndarray))
                or np.shape(self.box_xyxy) != (4,) or not all(map(_finite_number, self.box_xyxy))):
            raise ValueError("detection box requires four finite XYXY coordinates")
        if not _finite_number(self.score) or not 0 <= self.score <= 1:
            raise ValueError("detection score must be within [0, 1]")
        # bytes ownership prevents callers from making pixel data writable again.
        mask = np.frombuffer(self.mask.tobytes(), dtype=bool).reshape(self.mask.shape)
        object.__setattr__(self, "mask", mask)
        object.__setattr__(self, "box_xyxy", tuple(map(float, self.box_xyxy)))
        object.__setattr__(self, "score", float(self.score))

    @property
    def mask_digest(self) -> str:
        return array_digest(self.mask)


@dataclass(frozen=True, eq=False)
class SemanticObservation:
    binding: FrameBinding
    provenance: ModelProvenance
    queries: tuple[SemanticQuery, ...]
    detections: tuple[SemanticDetection, ...]
    digest: str = field(init=False)

    def __post_init__(self):
        if not isinstance(self.binding, FrameBinding) or not isinstance(self.provenance, ModelProvenance):
            raise ValueError("semantic observation requires frame binding and model provenance")
        if (not isinstance(self.queries, (tuple, list)) or not self.queries
                or any(not isinstance(query, SemanticQuery) for query in self.queries)):
            raise ValueError("semantic observation requires at least one valid query")
        if (not isinstance(self.detections, (tuple, list))
                or any(not isinstance(detection, SemanticDetection) for detection in self.detections)):
            raise ValueError("semantic observation requires a sequence of detections")
        object.__setattr__(self, "queries", tuple(self.queries))
        object.__setattr__(self, "detections", tuple(self.detections))
        if len({detection.local_id for detection in self.detections}) != len(self.detections):
            raise ValueError("duplicate local instance ID")
        height, width = self.binding.image_shape
        for detection in self.detections:
            if detection.query_index >= len(self.queries):
                raise ValueError("detection query index is out of range")
            if detection.mask.dtype != bool:
                raise ValueError("detection mask must be a Boolean array")
            if detection.mask.shape != (height, width):
                raise ValueError("detection mask shape differs from the original RGB-D resolution")
            x1, y1, x2, y2 = detection.box_xyxy
            if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
                raise ValueError("detection box lies outside the original RGB-D image edges or has no area")
        object.__setattr__(self, "digest", _manifest_digest(self._manifest()))

    def _manifest(self):
        provenance = self.provenance
        return {
            "schema_version": SCHEMA_VERSION,
            "binding": asdict(self.binding),
            "provenance": {
                "model_source": provenance.model_source,
                "source_revision": provenance.source_revision,
                "weights_sha256": provenance.weights_sha256,
                "config": _config_json_value(provenance.config),
            },
            "queries": [asdict(query) for query in self.queries],
            "detections": [
                {"local_id": detection.local_id, "query_index": detection.query_index,
                 "box_xyxy": detection.box_xyxy, "score": detection.score, "mask_digest": detection.mask_digest}
                for detection in self.detections
            ],
        }

    def _verified_manifest(self):
        manifest = self._manifest()
        if _manifest_digest(manifest) != self.digest:
            raise ValueError("semantic observation content digest mismatch")
        return manifest

    def to_instance_masks(self, frame: RGBDFrame, calibration: str) -> tuple[InstanceMask, ...]:
        """Revalidate binding and content before exposing object masks to SceneGeometry."""
        if self.binding != FrameBinding.from_frame(frame, calibration):
            raise ValueError("semantic observation frame binding mismatch")
        self._verified_manifest()
        from .scene_geometry import InstanceMask

        return tuple(InstanceMask(self.queries[item.query_index].label, item.local_id, item.mask.view())
                     for item in self.detections if self.queries[item.query_index].role == "object")


def _manifest_digest(manifest):
    return sha256(_canonical_json(manifest).encode("ascii")).hexdigest()


def save_semantic_observation(path, observation: SemanticObservation):
    """Store a verified manifest and Boolean masks in a NumPy-only artifact."""
    manifest = observation._verified_manifest()
    masks = (np.stack([item.mask for item in observation.detections]) if observation.detections
             else np.empty((0, *observation.binding.image_shape), dtype=bool))
    np.savez_compressed(path, manifest=_canonical_json({**manifest, "digest": observation.digest}), masks=masks)


def _unique_fields(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate semantic observation manifest field")
    return result


def load_semantic_observation(path) -> SemanticObservation:
    """Validate the version, fields, indices, shape and content before returning evidence."""
    try:
        with np.load(path, allow_pickle=False) as data:
            if len(data.files) != 2 or set(data.files) != {"manifest", "masks"}:
                raise ValueError("unexpected semantic observation archive fields")
            manifest = json.loads(data["manifest"].item(), object_pairs_hook=_unique_fields)
            masks = data["masks"]
        expected_fields = {"schema_version", "binding", "provenance", "queries", "detections", "digest"}
        if (not isinstance(manifest, dict) or set(manifest) != expected_fields
                or manifest["schema_version"] != SCHEMA_VERSION):
            raise ValueError("unexpected semantic observation schema or fields")
        binding = FrameBinding(**manifest["binding"])
        entries = manifest["detections"]
        if not isinstance(entries, list) or not isinstance(manifest["queries"], list):
            raise ValueError("semantic observation queries and detections must be arrays")
        if masks.dtype != bool:
            raise ValueError("stored detection masks must be Boolean")
        if masks.shape != (len(entries), *binding.image_shape):
            raise ValueError("stored detection mask shape or instance count does not match the manifest")
        detections = []
        for entry, mask in zip(entries, masks):
            fields = dict(entry)
            mask_digest = fields.pop("mask_digest")
            detection = SemanticDetection(mask=mask, **fields)
            if detection.mask_digest != mask_digest:
                raise ValueError("semantic detection mask digest mismatch")
            detections.append(detection)
        observation = SemanticObservation(binding, ModelProvenance(**manifest["provenance"]),
                                          tuple(SemanticQuery(**query) for query in manifest["queries"]),
                                          tuple(detections))
        digest = manifest.pop("digest")
        if observation.digest != digest or _manifest_digest(manifest) != digest:
            raise ValueError("semantic observation content digest mismatch")
        return observation
    except (KeyError, TypeError, BadZipFile, EOFError) as exc:
        raise ValueError("malformed semantic observation archive") from exc
