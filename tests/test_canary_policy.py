"""Unit tests for the issue #16 canary policy (pure stdlib)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.canary_policy import (  # noqa: E402
    CanaryConfig,
    CohortStats,
    cohort_for,
    evaluate_canary,
)

CFG = CanaryConfig(percent=10, min_samples=10, max_error_delta=0.10,
                   max_p95_ratio=2.0, min_p95_delta_s=0.25)


def _stats(total, errors, latency):
    s = CohortStats()
    for i in range(total):
        s.record(ok=i >= errors, latency_s=latency)
    return s


def test_cohort_assignment_is_stable_and_bounded():
    assert cohort_for("req-1", 0) == "stable"
    assert cohort_for("req-1", 100) == "canary"
    for rid in ("a", "b", "c", "req-xyz"):
        assert cohort_for(rid, 50) == cohort_for(rid, 50)


def test_cohort_split_roughly_matches_percent():
    n = 2000
    hits = sum(1 for i in range(n)
               if cohort_for(f"request-{i}", 10) == "canary")
    assert 0.05 < hits / n < 0.15


def test_waits_for_min_samples():
    decision, _ = evaluate_canary(_stats(9, 0, 1.0), _stats(50, 0, 1.0), CFG)
    assert decision == "wait"


def test_promotes_healthy_candidate():
    decision, reason = evaluate_canary(
        _stats(20, 0, 1.0), _stats(40, 1, 1.1), CFG)
    assert decision == "promote" and reason == "healthy"


def test_rolls_back_on_error_rate():
    decision, reason = evaluate_canary(
        _stats(20, 6, 1.0), _stats(40, 1, 1.0), CFG)
    assert decision == "rollback" and "error_rate" in reason


def test_error_delta_within_tolerance_promotes():
    # canary 15% errors vs stable 10%: delta 0.05 <= 0.10 tolerance.
    decision, _ = evaluate_canary(
        _stats(20, 3, 1.0), _stats(40, 4, 1.0), CFG)
    assert decision == "promote"


def test_rolls_back_on_p95_latency():
    decision, reason = evaluate_canary(
        _stats(20, 0, 3.0), _stats(40, 0, 1.0), CFG)
    assert decision == "rollback" and "p95_latency" in reason


def test_p95_absolute_floor_prevents_noise_rollbacks():
    # 3x ratio but only 2 ms absolute on a tiny model: not a rollback.
    decision, _ = evaluate_canary(
        _stats(20, 0, 0.003), _stats(40, 0, 0.001), CFG)
    assert decision == "promote"


def test_p95_needs_stable_baseline():
    # Too few stable samples to compare against: no latency rollback.
    decision, _ = evaluate_canary(
        _stats(20, 0, 5.0), _stats(3, 0, 0.1), CFG)
    assert decision == "promote"
