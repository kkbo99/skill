import json

from dexdemo.simulation.competition_wrist import CartonWristSession, GRASP_ID, run_fixture


def test_fixed_carton_fixture_rejects_caller_parameters(tmp_path):
    session = CartonWristSession(tmp_path)
    try:
        assert set(session.registry.plugins) == {"verify_carton_wrist"}
        assert session.registry.valid("verify_carton_wrist", {})
        assert not session.registry.valid("verify_carton_wrist", {"mode": "hardware"})
    finally:
        session.close()


def test_carton_fixture_requires_pinned_candidate(tmp_path, monkeypatch):
    monkeypatch.delenv("SYS_INT_CARTON_INDEX", raising=False)
    monkeypatch.setenv("WA37_GRASP_RUNS", "unused")
    assert run_fixture(tmp_path)["reason"] == "CartonCandidateIndexRequired"
    path = tmp_path / "source.json"
    path.write_text(json.dumps({"entries": {GRASP_ID: {"record": {"asset_id": "box"}}}}))
    monkeypatch.setenv("SYS_INT_CARTON_INDEX", str(path))
    assert run_fixture(tmp_path)["reason"] == "CartonCandidateHashMismatch"
