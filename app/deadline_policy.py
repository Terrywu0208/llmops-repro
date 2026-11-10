"""Issue #25: request deadline policy (pure helpers, unit-testable).

A client may attach `deadline_seconds` to a request. The gateway
converts it ONCE, at ingestion, into an absolute epoch timestamp
(`deadline_ts`) that travels with the request (Kafka message field /
stream payload field). Every later stage then compares against the
same absolute instant, so queueing time, Kafka transit and retries
all consume the same budget — a relative "seconds from now" would
silently reset at every hop.

Outcomes:
- Expired at dispatcher admission: the request never runs. Terminal
  result row with status "expired"; the Kafka offset is committed
  (the request HAS been fully processed — by being dropped on
  purpose). Never retried, never DLQ'd: expiry is the client's own
  contract expiring, not a system failure.
- Expired in flight: the engine request is aborted and the request
  finishes as "error:DeadlineExceeded". Also never retried (the
  budget is gone; a retry could only expire again) and never DLQ'd.
"""
from __future__ import annotations

from typing import Any, Optional


def deadline_ts_of(item: dict) -> Optional[float]:
    """The request's absolute deadline (epoch seconds), or None.

    Malformed values (non-numeric, NaN) are treated as "no deadline"
    rather than crashing the dispatcher — a bad client field must not
    take down the serving loop.
    """
    raw: Any = item.get("deadline_ts")
    if raw is None:
        return None
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return None
    if value != value:  # NaN
        return None
    return value


def is_expired(item: dict, now: float) -> bool:
    """True when the request carries a deadline that has passed."""
    deadline = deadline_ts_of(item)
    return deadline is not None and now >= deadline


def remaining_s(item: dict, now: float) -> Optional[float]:
    """Seconds of budget left, or None when there is no deadline.

    Negative when already expired. Callers use this to tighten waits
    (e.g. the stream relay bounds each token wait by the remaining
    budget in addition to its stall timeout).
    """
    deadline = deadline_ts_of(item)
    if deadline is None:
        return None
    return deadline - now


def make_deadline_ts(now: float, deadline_seconds: Optional[float]) -> Optional[float]:
    """Gateway-side conversion: relative budget -> absolute instant.

    Returns None for a missing/non-positive budget (no deadline).
    Validation of the client-facing range (0 < d <= 3600) happens in
    the gateway's request model; this helper stays permissive so the
    conversion rule itself is trivially testable.
    """
    if deadline_seconds is None:
        return None
    try:
        seconds = float(deadline_seconds)
    except (TypeError, ValueError):
        return None
    if seconds <= 0:
        return None
    return now + seconds
