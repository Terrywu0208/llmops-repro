"""Benchmark round statistics (pure, stdlib only).

Extracted from scripts/benchmark.py for issue #11 so the contention
outlier rule from issue #3 is unit-testable without a running stack.
benchmark.py re-exports flag_contention_outliers from here; behavior
is unchanged.
"""

from __future__ import annotations

import statistics

CONTENTION_RATIO = 0.5  # round req/s below this fraction of the level
# median is flagged as suspected shared-host contention (issue #3).


def flag_contention_outliers(rounds: list[dict]) -> list[dict]:
    """Flag rounds that look like shared-host contention outliers.

    Every phase of this project observed the same pattern: exactly
    one round in a level runs 3-5x slower than its siblings because
    a neighbour on the shared host grabbed the CPU. The flag is
    diagnostic only - headline medians are unchanged, and the level
    summary additionally reports `*_median_clean` over unflagged
    rounds so a reader can confirm the headline does not depend on
    how the outlier is handled. Needs >= 3 rounds: with fewer, the
    median is not a stable reference. Mutates and returns `rounds`.
    """
    if len(rounds) < 3:
        for r in rounds:
            r["suspected_contention"] = False
        return rounds
    med = statistics.median(r["req_per_s"] for r in rounds)
    for r in rounds:
        r["suspected_contention"] = bool(
            med > 0 and r["req_per_s"] < CONTENTION_RATIO * med
        )
    return rounds
