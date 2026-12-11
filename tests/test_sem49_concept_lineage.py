import hashlib
import json

import numpy as np
import pytest

from dexdemo.perception.rgbd import array_digest
from dexdemo.perception.semantic_lineage import deduplicate, resolve_concept_mask, resolve_legacy_mask, spatial_relation
from scripts.perception.sem49_concept import requests_for_arm, run_arm


def test_dedup_keeps_distinct_call_sources_and_checks_native_digest():
    m = np.ones((2, 3), bool)
    records = [dict(mask_id=f"c{i}/0", score=s, mask_digest=array_digest(m))
               for i, s in enumerate([.81, .95, .4])]
    ds = deduplicate(records, [m]*3, .5, .8)
    assert ds["c1/0"]["sources"] == ["c1/0", "c0/0"]
    assert ds["c0/0"]["representative"] == "c1/0"
    assert ds["c2/0"]["reason"] == "below_threshold"
    with pytest.raises(ValueError, match="digest"):
        deduplicate(records, [~m, m, m], .5, .8)


def test_half_open_box_does_not_promote_outside_instance_or_point():
    mask = np.zeros((3, 4), bool)
    mask[:, 2:] = True
    assert spatial_relation(mask, [0, 0, 2, 3], [2, 2]) == dict(
        mask_area=6, mask_fraction_in_box=0, point_in_mask=True)
    with pytest.raises(ValueError, match="point"):
        spatial_relation(mask, point=[4, 0])
    assert requests_for_arm("box", []) == []
    assert requests_for_arm("text", []) == [None]


def test_three_prompt_arms_and_pinned_resolution(tmp_path, monkeypatch):
    calls = []

    class Processor:
        def set_text_prompt(self, text, state):
            state["backbone_out"]["text"] = text
            calls.append("text")
            return state

        def add_geometric_prompt(self, box, label, state):
            calls.append(("box", state["backbone_out"].get("text")))
            return state

    def arrays(state, shape):
        return np.ones((1,*shape), bool), np.array([[0,0,3,2]]), np.array([.9])

    monkeypatch.setattr("scripts.perception.sem49_concept._native_arrays", arrays)
    monkeypatch.setattr("scripts.perception.sem49_concept.timed", lambda f, dev: (f(), .1))
    base = {"backbone_out":{}}
    req = dict(id="r", query="cups", width=3, height=2)
    proposals = [dict(proposal_id=j, bbox_xyxy=[0,0,1,1]) for j in ("p0", "p1")]
    arms = [run_arm(Processor(), base, req, arm, proposals, tmp_path, "cpu")
            for arm in ("text_box","box","text")]
    assert calls == ["text", ("box","cups"), "text", ("box","cups"), ("box",None), ("box",None), "text"]
    assert base == {"backbone_out":{}}

    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()
    row = dict(request_id="r", image_index=0, size_wh=[3,2], image_sha256="im", query="cups",
               query_scope="concept_discovery", arms=arms)
    rp = tmp_path/"rows.jsonl"
    rp.write_text(json.dumps(row)+"\n")
    manifest = tmp_path/"report.json"
    manifest.write_text(json.dumps(dict(schema="sem49-concept-lineage-1",rows_sha256=digest(rp))))
    def resolve(q="cups"):
        return resolve_concept_mask(tmp_path, digest(manifest), "r", "text_box", "r-text_box-0-1-m0", "im", q)
    mask, sources = resolve()
    assert mask.all() and [s["proposal_id"] for s in sources] == ["p0","p1"]
    with pytest.raises(ValueError, match="binding"):
        resolve("spoon")
    (tmp_path/sources[1]["file"]).write_bytes(b"wrong second source")
    with pytest.raises(ValueError, match="digest"):
        resolve()


def test_model_failure_is_an_explicit_incomplete_arm(tmp_path, monkeypatch):
    monkeypatch.setattr("scripts.perception.sem49_concept.timed",lambda f, d: (f(), 0))
    result = run_arm(object(), {"backbone_out":{}}, dict(id="r",query="q",height=1,width=1),
                     "text", [], tmp_path, "cpu")
    assert result["status"] == "error"
    assert result["calls"][0]["status"] == "model_or_artifact_error"


def test_legacy_kept_index_has_no_reverse_proposal_mapping(tmp_path):
    raw = tmp_path/"native.npz"
    np.savez(raw, masks=np.ones((2, 2, 3), bool))
    def sha(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()
    row = dict(id="q", image_sha256="im", query="cup", kept=[1], file=raw.name, sha256=sha(raw))
    path = tmp_path/"rows.jsonl"
    path.write_text(json.dumps(row)+"\n")
    manifest = tmp_path/"report.json"
    manifest.write_text(json.dumps(dict(schema="sem44-sam-1", proposals_sha256="f"*64, rows_sha256=sha(path))))
    args = tmp_path, sha(manifest), "q"
    mask, evidence = resolve_legacy_mask(*args, 1, "im", "cup")
    assert mask.all() and evidence["mapping"] == "legacy_mapping_unavailable"
    with pytest.raises(ValueError, match="binding"):
        resolve_legacy_mask(*args, 0, "im", "cup")
