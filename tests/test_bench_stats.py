"""Unit tests for the benchmark contention-outlier rule (issue #11).

Includes the recorded Phase 4 final benchmark: concurrency 4 round 1
ran at 0.297 req/s against siblings at 0.951 / 0.981 — the canonical
shared-host contention round from issue #3.
"""

import json
from pathlib import Path

from bench_stats import flag_contention_outliers

EVIDENCE = Path(__file__).resolve().parent.parent / "evidence"


def _flagged(rounds):
    rs = [dict(r) for r in rounds]
    flag_contention_outliers(rs)
    return [r["round"] for r in rs if r["suspected_contention"]]


def test_recorded_phase4_data():
    data = json.loads((EVIDENCE / "benchmark_results_phase4.json").read_text())
    for level in data:
        rounds = [
            {"round": r["round"], "req_per_s": r["req_per_s"]}
            for r in level["rounds"]
        ]
        want = [1] if level["concurrency"] == 4 else []
        assert _flagged(rounds) == want, f"conc {level['concurrency']}"


def test_uniform_rounds_flag_nothing():
    rounds = [
        {"round": 1, "req_per_s": 1.00},
        {"round": 2, "req_per_s": 0.97},
        {"round": 3, "req_per_s": 1.03},
    ]
    assert _flagged(rounds) == []


def test_one_slow_round_of_five():
    rounds = [
        {"round": 1, "req_per_s": 1.00},
        {"round": 2, "req_per_s": 0.20},
        {"round": 3, "req_per_s": 1.02},
        {"round": 4, "req_per_s": 0.99},
        {"round": 5, "req_per_s": 1.01},
    ]
    assert _flagged(rounds) == [2]


def test_fewer_than_three_rounds_never_flag():
    rounds = [
        {"round": 1, "req_per_s": 0.10},
        {"round": 2, "req_per_s": 1.00},
    ]
    flag_contention_outliers(rounds)
    assert all(r["suspected_contention"] is False for r in rounds)


def test_mild_dip_does_not_flag():
    rounds = [
        {"round": 1, "req_per_s": 1.00},
        {"round": 2, "req_per_s": 0.62},
        {"round": 3, "req_per_s": 1.00},
    ]
    assert _flagged(rounds) == []


def test_zero_median_is_safe():
    rounds = [
        {"round": 1, "req_per_s": 0.0},
        {"round": 2, "req_per_s": 0.0},
        {"round": 3, "req_per_s": 0.0},
    ]
    assert _flagged(rounds) == []
