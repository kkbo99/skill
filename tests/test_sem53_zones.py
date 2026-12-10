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


def test_historical_zone_and_review_prompt_bytes():
    assert astra.sha256(astra.ZONE_CONTEXT.encode()).hexdigest() == (
        "91b711412e483d2c9b627bddbe11c4e1f09b60c482221e98d754a43f15a2c37c"
    )
    assert astra.sha256(astra.REVIEW_PROMPT.encode()).hexdigest() == (
        "f8f82c4a9ee13200edaa7ba6f9e5ef029489231b22155f9a35ca2e9cebdcdbe9"
    )


def test_locator_context_uses_bound_observation_scope(monkeypatch, tmp_path):
    row = dict(id="r0163", query="trash can", width=8, height=5, image_sha256="a"*64)
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps(dict(queries=[row], review_ids=["unused"])))
    monkeypatch.setattr(astra, "PLAN_HASH", astra.sha256(plan.read_bytes()).hexdigest())
    monkeypatch.setattr(astra, "image_block", lambda *args: {"type": "input_image"})

    def locator(mode, **view):
        views = {row["image_sha256"]: view}
        tasks = list(astra.jobs(plan, tmp_path, None, context_mode=mode, views=views))
        assert [task[0] for task in tasks] == ["point", "box"]
        return tasks[0][3]

    general = locator("general")
    fixed = dict(layout="worker_c_c1", camera="fixed")
    assert "rear left" in locator("competition", **fixed)
    wrist = locator("competition", layout="worker_c_c1", camera="wrist")
    assert "wrist" in wrist and "rear left" not in wrist
    for scope in ({}, dict(layout="worker_c_c1", camera="other"),
                  dict(layout="new-layout", camera="fixed")):
        assert locator("competition", **scope) == general
    assert locator("general", **fixed) == general


def test_out_of_task_query_has_no_prior():
    config = json.loads(astra.CONTEXT_PATH.read_bytes())
    view = dict(layout=config["layout"], camera="fixed")
    assert astra.context_prefix(config, "unconfigured target", view) == ""
