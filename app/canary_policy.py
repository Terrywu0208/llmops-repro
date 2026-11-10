"""Issue #16: canary promotion policy — pure stdlib, unit-tested.

Kept separate from app/consumer.py (same pattern as app/gate_policy.py
for issue #1) so the decision math can be tested without Ray/Kafka.

A canary rollout serves a candidate model to a small, stable slice of
traffic while the incumbent keeps the rest. The cohort of a request is
a pure function of its request_id, so retries of the same request stay
in the same cohort and every request is counted exactly once, at its
terminal outcome.

Decision rules (evaluated once the canary cohort has at least
``min_samples`` terminal outcomes):

- canary error rate exceeds the stable cohort's by more than
  ``max_error_delta``            -> roll back ("error_rate")
- canary p95 latency is worse than stable p95 by more than
  ``max_p95_ratio`` AND by more than ``min_p95_delta_s`` seconds
  (the absolute floor keeps millisecond-scale noise on tiny models
  from triggering a rollback)   -> roll back ("p95_latency")
- otherwise                       -> promote ("healthy")

Warmup failure and manual abort are decided by the caller, not here:
a candidate whose engine cannot even build never reaches this policy.
"""
from __future__ import annotations

import math
import zlib
from dataclasses import dataclass, field


def cohort_for(request_id: str, canary_percent: int) -> str:
    """Stable cohort assignment: crc32(request_id) % 100 < percent."""
    if canary_percent <= 0:
        return "stable"
    if canary_percent >= 100:
        return "canary"
    return "canary" if zlib.crc32(request_id.encode("utf-8")) % 100 \
        < canary_percent else "stable"


@dataclass
class CohortStats:
    """Terminal-outcome statistics for one cohort."""

    total: int = 0
    errors: int = 0
    latencies_s: list = field(default_factory=list)

    def record(self, ok: bool, latency_s: float) -> None:
        self.total += 1
        if not ok:
            self.errors += 1
        if latency_s > 0:
            self.latencies_s.append(float(latency_s))

    @property
    def error_rate(self) -> float:
        return self.errors / self.total if self.total else 0.0

    def p95(self) -> float:
        if not self.latencies_s:
            return 0.0
        ordered = sorted(self.latencies_s)
        idx = max(0, math.ceil(0.95 * len(ordered)) - 1)
        return ordered[idx]

    def snapshot(self) -> dict:
        return {
            "total": self.total,
            "errors": self.errors,
            "error_rate": round(self.error_rate, 4),
            "p95_latency_s": round(self.p95(), 4),
        }


@dataclass
class CanaryConfig:
    percent: int = 10
    min_samples: int = 20
    max_error_delta: float = 0.10
    max_p95_ratio: float = 2.0
    min_p95_delta_s: float = 0.25


def evaluate_canary(canary: CohortStats, stable: CohortStats,
                    cfg: CanaryConfig) -> tuple[str, str]:
    """Return (decision, reason): decision is "promote", "rollback"
    or "wait" (not enough canary samples yet)."""
    if canary.total < cfg.min_samples:
        return "wait", f"samples {canary.total}/{cfg.min_samples}"
    if canary.error_rate - stable.error_rate > cfg.max_error_delta:
        return "rollback", (
            f"error_rate canary={canary.error_rate:.3f} "
            f"stable={stable.error_rate:.3f} "
            f"delta>{cfg.max_error_delta}")
    canary_p95 = canary.p95()
    stable_p95 = stable.p95()
    if stable.total >= 5 and stable_p95 > 0 \
            and canary_p95 > stable_p95 * cfg.max_p95_ratio \
            and canary_p95 - stable_p95 > cfg.min_p95_delta_s:
        return "rollback", (
            f"p95_latency canary={canary_p95:.3f}s "
            f"stable={stable_p95:.3f}s ratio>{cfg.max_p95_ratio}")
    return "promote", "healthy"
