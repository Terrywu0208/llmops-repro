"""Issue #27: token-budget admission (pure helpers, unit-testable).

The dispatcher historically bounded in-flight work by request COUNT
(LLMOPS_MAX_INFLIGHT). But requests are not interchangeable units:
one slot can mean 20 tokens of work or 2,500 (a 2,048-token prompt
plus 512 generated). Count-based admission therefore admits wildly
different amounts of real work — and the engine's actual constraint
is tokens: KV cache capacity is denominated in tokens, so
sum(prompt + expected generation) over in-flight requests is the
quantity that predicts preemption and memory pressure.

Admission rule: a queued request is admitted only while
``inflight_tokens + estimate(request) <= LLMOPS_TOKEN_BUDGET``,
with the request-count cap kept as a second, independent bound.
Estimates are deliberately simple and documented: prompt tokens are
approximated as ceil(chars / 4) (the same chars-as-token-proxy the
dispatch policy already uses), plus the request's max_tokens
(mirroring the consumer's own default of 128 when unset).

Progress guarantee: when NOTHING is in flight, a request is always
admitted, even if its estimate alone exceeds the budget — otherwise
one oversized request would deadlock the service. It runs alone;
the budget binds concurrency, not individual requests.

A budget of 0 disables the token bound (count-only, the pre-#27
behaviour) while still tracking usage for the gauge.
"""
from __future__ import annotations

import math

CHARS_PER_TOKEN = 4
DEFAULT_MAX_TOKENS = 128


def estimate_request_tokens(item: dict) -> int:
    """Estimated total tokens (prompt + max generation) for a work item."""
    prompt = str(item.get("prompt") or "")
    prompt_tokens = math.ceil(len(prompt) / CHARS_PER_TOKEN)
    try:
        max_tokens = int(item.get("max_tokens") or DEFAULT_MAX_TOKENS)
    except (TypeError, ValueError):
        max_tokens = DEFAULT_MAX_TOKENS
    return prompt_tokens + max(1, max_tokens)


class TokenBudget:
    """Running sum of admitted estimates against a token budget."""

    def __init__(self, budget: int) -> None:
        self._budget = max(0, int(budget))
        self._used = 0

    @property
    def budget(self) -> int:
        return self._budget

    @property
    def used(self) -> int:
        return self._used

    def try_admit(self, cost: int) -> bool:
        """Reserve `cost` tokens if the budget allows; report success.

        Always admits when the budget is disabled (0) or when nothing
        is in flight (progress guarantee, see module docstring)."""
        if self._budget and self._used > 0 and self._used + cost > self._budget:
            return False
        self._used += cost
        return True

    def release(self, cost: int) -> None:
        """Return a finished request's tokens; floors at zero."""
        self._used = max(0, self._used - max(0, int(cost)))
