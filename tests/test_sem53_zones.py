import json

from scripts.perception import sem53_astra as astra


def test_zone_variant_changes_only_locator_text(monkeypatch, tmp_path):
    plan=tmp_path/"plan.json"
    row=dict(id="r0163",query="trash can",width=800,height=500,image_sha256="a"*64)
    plan.write_text(json.dumps(dict(queries=[row],review_ids=[])))
    (tmp_path/"requests.jsonl").touch()
    monkeypatch.setattr(astra,"PLAN_HASH",astra.sha256(plan.read_bytes()).hexdigest())
    monkeypatch.setattr(astra,"REVIEW_HASH",astra.sha256(b"").hexdigest())
    monkeypatch.setattr(astra,"image_block",lambda *args: {"type":"input_image","fixture":"same"})
    baseline=list(astra.jobs(plan,tmp_path,tmp_path))
    variant=list(astra.jobs(plan,tmp_path,tmp_path,zones=True))
    for a,b in zip(baseline,variant,strict=True):
        assert a[:3]==b[:3]
        assert b[3]==astra.ZONE_CONTEXT+a[3]
    assert [a[0] for a in variant]==["point","box"]
