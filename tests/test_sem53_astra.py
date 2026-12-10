import pytest

from scripts.perception.sem53_astra import validate, verify
from scripts.perception.sem53_usage import tokens


def candidate(coordinates):
    return dict(local_id="local-1", coordinates=coordinates, evidence="visible", parent_ambiguity="unclear")


def test_box_edges_and_point_domain():
    v=dict(status="found",instances=[candidate([0,0,800,500])])
    assert validate(v,"box",800,500) is v
    for coords in ([800,499],[-1,0],[0,500],[True,0]):
        with pytest.raises(ValueError):
            validate(dict(status="found", instances=[candidate(coords)]),"point",800,500)


def test_duplicate_local_identity_and_unknown():
    with pytest.raises(ValueError):
        validate(dict(status="found",instances=[candidate([1,1]),candidate([3,4])]),"point",800,500)
    with pytest.raises(ValueError):
        validate(dict(status="unknown",instances=[candidate([2,2])]),"point",800,500)
    assert validate(dict(status="unknown",instances=[]),"point",800,500)["status"] == "unknown"
    with pytest.raises(ValueError):
        verify(b"swapped-image","0"*64)


def test_price_includes_reasoning_once_and_cache_tiers():
    usage=dict(input_tokens=100,output_tokens=12,output_tokens_details={"reasoning_tokens":8},
               input_tokens_details=dict(cached_tokens=10,cache_write_tokens=6,
                   cache_write_tokens_details=dict(ttl_12h_tokens=2,ttl_30m_tokens=4)))
    assert tokens(usage)["estimated_usd"] == pytest.approx((84*8+10*.4+4*10+2*20+12*40)/1e6)
