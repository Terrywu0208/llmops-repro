"""Issue #26: least-loaded actor routing (pure bookkeeping).

Round-robin dispatch has a structural flaw for LLM serving: request
costs differ by orders of magnitude (a 10-token answer vs a 512-token
one), so "next actor in turn" routinely piles a second long
generation onto an actor that is already busy while another actor
idles. The dispatcher therefore tracks how many generations each
actor is currently running (its load) and routes to the least-loaded
candidate.

This module is only the accounting: callers pass the candidate list
(the canary cohort decision happens BEFORE this — cohort first, then
least-loaded within the cohort) plus a round-robin hint used to
spread ties, so equal-load actors still rotate instead of the first
list entry absorbing every tie.

`acquire` is called exactly once per dispatch; `release` exactly
once when that generation reaches its terminal handling. A missed or
extra release only skews a heuristic (release floors at zero), never
correctness — but `forget` keeps dead actors from lingering in the
table after replacement/rebuild/scale-down.
"""
from __future__ import annotations

from typing import Hashable, Optional, Sequence


class LoadTable:
    """Per-actor in-flight generation counts."""

    def __init__(self) -> None:
        self._counts: dict = {}

    def acquire(
        self, candidates: Sequence[Hashable], rr_hint: int = 0
    ) -> tuple[Optional[Hashable], int]:
        """Pick the least-loaded candidate and count this dispatch.

        Returns (actor, new_rr_hint); (None, rr_hint) when there are
        no candidates. Ties break by scanning from the round-robin
        hint, and a zero-load candidate wins immediately, so idle
        actors are preferred in rotation order.
        """
        if not candidates:
            return None, rr_hint
        best: Optional[Hashable] = None
        best_load: Optional[int] = None
        n = len(candidates)
        for k in range(n):
            actor = candidates[(rr_hint + k) % n]
            load = self._counts.get(actor, 0)
            if best is None or load < best_load:  # type: ignore[operator]
                best, best_load = actor, load
                if load == 0:
                    break
        self._counts[best] = self._counts.get(best, 0) + 1
        return best, rr_hint + 1

    def release(self, actor: Hashable) -> None:
        """Count one finished generation; floors at zero (and drops
        the entry, so idle actors carry no bookkeeping)."""
        count = self._counts.get(actor, 0)
        if count <= 1:
            self._counts.pop(actor, None)
        else:
            self._counts[actor] = count - 1

    def forget(self, actor: Hashable) -> None:
        """Drop all bookkeeping for an actor (it died / was removed)."""
        self._counts.pop(actor, None)

    def load(self, actor: Hashable) -> int:
        return self._counts.get(actor, 0)

    def snapshot(self) -> dict:
        return dict(self._counts)
