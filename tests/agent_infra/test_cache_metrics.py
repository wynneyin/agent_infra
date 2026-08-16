from agent_infra import CacheMetrics


def test_cache_metrics_snapshot_has_stable_fields() -> None:
    metrics = CacheMetrics()
    metrics.record_query(query_tokens=10, hit_tokens=6, cross_agent_hit_tokens=2)
    metrics.record_insert(4)
    metrics.record_evict(3)
    metrics.add_lookup_seconds(0.25)
    metrics.add_policy_seconds(0.05)

    assert metrics.snapshot() == {
        "prefix_cache_cross_agent_hit_tokens": 2,
        "prefix_cache_evict_tokens": 3,
        "prefix_cache_hit_tokens": 6,
        "prefix_cache_insert_tokens": 4,
        "prefix_cache_lookup_seconds": 0.25,
        "prefix_cache_miss_tokens": 4,
        "prefix_cache_policy_seconds": 0.05,
        "prefix_cache_query_tokens": 10,
    }
