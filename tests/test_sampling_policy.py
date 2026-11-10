"""Issue #29: sampling normalisation (pure, no vLLM import needed)."""
import pytest

from app.sampling_policy import is_deterministic, normalize_sampling


def test_empty_and_none():
    assert normalize_sampling(None) == {}
    assert normalize_sampling({}) == {}
    assert normalize_sampling({"temperature": None}) == {}


def test_full_normalisation():
    out = normalize_sampling({
        "temperature": 0.7, "top_p": 0.9, "stop": ".",
        "seed": 42, "guided_json": {"type": "object"},
    })
    assert out == {
        "temperature": 0.7, "top_p": 0.9, "stop": ["."],
        "seed": 42, "guided_json": {"type": "object"},
    }


def test_guided_json_string_is_parsed():
    out = normalize_sampling({"guided_json": '{"type": "object"}'})
    assert out["guided_json"] == {"type": "object"}
    with pytest.raises(ValueError):
        normalize_sampling({"guided_json": "not json"})
    with pytest.raises(ValueError):
        normalize_sampling({"guided_json": [1, 2]})


def test_ranges_enforced():
    for bad in ({"temperature": -0.1}, {"temperature": 2.1},
                {"temperature": "hot"}, {"top_p": 0}, {"top_p": 1.5},
                {"seed": 1.5}, {"seed": True}, {"stop": []},
                {"stop": [""]}, {"stop": ["x"] * 9}, {"stop": [1]}):
        with pytest.raises(ValueError):
            normalize_sampling(bad)
    with pytest.raises(ValueError):
        normalize_sampling("not-a-dict")


def test_boundaries_accepted():
    assert normalize_sampling({"temperature": 0}) == {"temperature": 0.0}
    assert normalize_sampling({"temperature": 2}) == {"temperature": 2.0}
    assert normalize_sampling({"top_p": 1}) == {"top_p": 1.0}


def test_determinism_rule():
    assert is_deterministic(None)
    assert is_deterministic({})
    assert is_deterministic({"temperature": 0})
    assert is_deterministic({"seed": 7})  # no temperature -> greedy
    assert not is_deterministic({"temperature": 0.7})
    assert not is_deterministic({"temperature": 0.7, "seed": 7})
