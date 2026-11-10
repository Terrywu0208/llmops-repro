"""Issue #28: response cache keys + LRU/TTL store (pure)."""
from app.cache_policy import ResponseCache, build_key


def test_key_depends_on_every_input():
    base = build_key("model-a", "hello", 128, {})
    assert base == build_key("model-a", "hello", 128, {})
    assert base == build_key("model-a", "hello", 128, None)
    assert base != build_key("model-b", "hello", 128, {})   # promotion
    assert base != build_key("model-a", "hello!", 128, {})
    assert base != build_key("model-a", "hello", 64, {})
    assert base != build_key("model-a", "hello", 128, {"stop": ["."]})
    # Sampling dict key order must not matter.
    assert (build_key("m", "p", 1, {"a": 1, "b": 2})
            == build_key("m", "p", 1, {"b": 2, "a": 1}))


def test_lru_eviction_and_recency():
    cache = ResponseCache(max_entries=2, ttl_s=0)
    cache.put("a", "A")
    cache.put("b", "B")
    assert cache.get("a") == "A"  # a is now most-recent
    cache.put("c", "C")           # evicts b, not a
    assert cache.get("b") is None
    assert cache.get("a") == "A"
    assert cache.get("c") == "C"
    assert len(cache) == 2


def test_ttl_expiry_with_injected_clock():
    now = [1000.0]
    cache = ResponseCache(max_entries=4, ttl_s=60, clock=lambda: now[0])
    cache.put("k", "V")
    now[0] += 59
    assert cache.get("k") == "V"
    now[0] += 2  # 61s after store
    assert cache.get("k") is None
    assert len(cache) == 0  # expired entries are dropped, not kept


def test_disabled_cache_stores_nothing():
    cache = ResponseCache(max_entries=0, ttl_s=60)
    assert not cache.enabled
    cache.put("k", "V")
    assert cache.get("k") is None
    assert len(cache) == 0
