"""Issue #28: exact-match response cache keys + LRU/TTL store (pure).

Deterministic inference requests are pure functions of
(model_version, prompt, max_tokens, sampling): the same inputs on the
same model produce the same output. Repeat traffic (health probes,
retries after client timeouts, eval harnesses re-running a fixed
suite, users double-submitting) therefore need not pay full
generation cost again.

Key design: the key embeds the SERVING MODEL VERSION (the basename
of the active-model pointer). A promotion changes the version, so
stale entries become unreachable automatically — no invalidation
protocol needed, old entries just age out via TTL/LRU.

Only deterministic requests are cacheable (see
sampling_policy.is_deterministic): temperature unset or 0. A seeded
temperature>0 request is reproducible on THIS engine build, but
greedy decoding is the only mode whose reproducibility is a
construction property rather than an implementation detail, so it is
the only one cached.

The store is a plain in-memory LRU with a per-entry TTL, sized by
entry COUNT (outputs here are short). Process-local on purpose: the
gateway is a single process, and a shared cache would add a network
dependency to save CPU work that is already local.
"""
from __future__ import annotations

import hashlib
import json
import time
from collections import OrderedDict
from typing import Callable, Optional


def build_key(model_version: str, prompt: str, max_tokens: int,
              sampling: Optional[dict]) -> str:
    """Stable cache key for one deterministic request shape."""
    canonical = json.dumps(
        {
            "model": model_version,
            "prompt": prompt,
            "max_tokens": int(max_tokens),
            "sampling": sampling or {},
        },
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        default=str,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class ResponseCache:
    """Bounded LRU cache with per-entry TTL (monotonic clock)."""

    def __init__(self, max_entries: int, ttl_s: float,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self._max = max(0, int(max_entries))
        self._ttl = float(ttl_s)
        self._clock = clock
        self._entries: OrderedDict[str, tuple[str, float]] = OrderedDict()

    @property
    def enabled(self) -> bool:
        return self._max > 0

    def __len__(self) -> int:
        return len(self._entries)

    def get(self, key: str) -> Optional[str]:
        entry = self._entries.get(key)
        if entry is None:
            return None
        value, stored_at = entry
        if self._ttl > 0 and self._clock() - stored_at > self._ttl:
            del self._entries[key]
            return None
        self._entries.move_to_end(key)
        return value

    def put(self, key: str, value: str) -> None:
        if not self.enabled:
            return
        self._entries[key] = (value, self._clock())
        self._entries.move_to_end(key)
        while len(self._entries) > self._max:
            self._entries.popitem(last=False)
