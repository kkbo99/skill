import json
from hashlib import sha256

import numpy as np
from PIL import Image
import pytest

from scripts.perception.sem44_qwen import PROMPTS, digest
from scripts.perception.sem49_qwen_review import parse_answer, prepare
from scripts.perception.sem49_review import render
from scripts.perception.evaluate_sem49_review import match, schema_diagnostic


def test_candidate_identity_and_views_are_bound(tmp_path):
    scene = Image.new("RGB", (40, 30), (110, 70, 40))
    mask = np.zeros((30, 40), bool)
    mask[12:16, 17:20] = True
    mask[13, 18] = False
    candidate = dict(
        id="candidate",
        width=40,
        height=30,
        bbox_xyxy=[17, 12, 20, 16],
        query="cup",
        views=[],
    )
    for i, (image, extent) in enumerate(render(scene, mask)):
        path = tmp_path / f"candidate-{i}.png"
        image.save(path)
        candidate["views"].append(
            dict(
                index=i,
                file=path.name,
                size=list(image.size),
                sha256=digest(path),
                rgb_sha256=sha256(image.tobytes()).hexdigest(),
                original_box_xyxy=extent,
            )
        )
    assert candidate["views"][1]["original_box_xyxy"] == [9, 4, 28, 24]
    original, a = prepare(candidate, tmp_path, "s3a")
    decomposed, b = prepare(candidate, tmp_path, "s3b")
    assert a == PROMPTS["review"].format(query="cup") and b != a
    for left, right in zip(original[0]["content"][:2], decomposed[0]["content"][:2]):
        assert left["image"].tobytes() == right["image"].tobytes()
    im = original[0]["content"][0]["image"]
    assert im.getpixel((0, 0)) == scene.getpixel((0, 0))
    assert im.getpixel((17, 12)) != scene.getpixel((17, 12))
    candidate["views"].reverse()
    with pytest.raises(ValueError):
        prepare(candidate, tmp_path, "s3a")


def test_decomposed_unknown_and_required_contradiction():
    value = dict(
        referent="region",
        visible_attributes="gray",
        part_parent="unclear",
        unseen_function="none required",
        contradiction="none",
        uncertainty="occlusion",
        decision="unknown",
    )
    assert parse_answer(json.dumps(value), "s3b")["decision"] == "unknown"
    with pytest.raises(ValueError):
        parse_answer(json.dumps(dict(value, decision="no")), "s3b")
    with pytest.raises(ValueError):
        parse_answer("truncated{", "s3b")


def test_independent_rematching_after_filter():
    overlap = np.array([[0.75, 0.0], [0.60, 0.59]])
    assert {i: x["target"] for i, x in match(overlap, [0, 1], [10, 20]).items()} == {
        0: 10,
        1: 20,
    }
    assert match(overlap, [1], [10, 20])[1]["target"] == 10


def test_posthoc_attribute_list_preserves_strict_decision_and_contradiction_requirement():
    obj = dict(
        referent="cup",
        visible_attributes=["handle"],
        part_parent="not applicable",
        unseen_function="none required",
        contradiction="none",
        uncertainty="none",
        decision="yes",
    )
    record = dict(status="invalid_output", decision="unknown", raw_text=json.dumps(obj))
    with pytest.raises(ValueError):
        parse_answer(record["raw_text"], "s3b")
    assert schema_diagnostic(record) == "yes"
    assert record["decision"] == "unknown"
    record["raw_text"] = json.dumps(dict(obj, decision="no"))
    assert schema_diagnostic(record) == "unknown"
