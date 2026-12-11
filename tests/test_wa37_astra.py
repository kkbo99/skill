"""Astra can only choose bounded geometric seeds for independent validation."""
import pytest

from scripts.wa37_astra_compare import fixed
from scripts.wa37_astra_grounding import OBJECTS, schema, validate


@pytest.mark.parametrize("obj", OBJECTS)
def test_fixed_and_model_share_proposal_space(obj):
    a, b = fixed(obj)
    pair = {"second": b, "first": a}
    assert list(validate(pair, [obj])) == ["first", "second"]
    assert schema([obj])["properties"]["first"]["additionalProperties"] is False


@pytest.mark.parametrize("patch", [
    {"actuator": [1.]}, {"motion_authorized": True}, {"region": "other_asset"},
    {"family": "unmapped"}, {"approach_tilt_deg": True}, {"palm_yaw_deg": 181},
    {"correction": ""}, {"correction": "x" * 1401},
])
def test_proposal_boundary(patch):
    first, second = fixed("cup_1")
    with pytest.raises(ValueError, match="InvalidGeometricHypothesis"):
        validate({"first": {**first, **patch}, "second": second}, [])


def test_two_proposal_budget():
    a, b = fixed("milk_carton_1")
    with pytest.raises(ValueError, match="ExpectedTwoHypotheses"):
        validate({"first": a, "second": b, "third": b}, [])
