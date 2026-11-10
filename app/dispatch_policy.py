"""Dispatch ordering policy for the consumer's work queue.

Issue C (serving bottleneck): the consumer admitted work strictly FIFO,
so under a burst a 20-token request waited behind every 512-token
generation queued ahead of it — tail latency for short interactive
requests was set by the longest jobs in line. Production serving
stacks treat scheduling as a first-class lever; this module implements
the two policies the consumer can choose between:

- ``fifo``: exact arrival order (the pre-issue-C behaviour; kept for
  A/B measurement and as an escape hatch).
- ``priority``: shortest-prompt-first by prompt character count (a
  ~4 chars/token proxy for prefill+expected work), with wait-time
  AGING so a long request cannot starve: every second a request waits,
  its effective cost shrinks by ``aging_chars_per_sec`` characters.
  Ties break by arrival order (stable).

Pure stdlib and thread-safe: the Kafka pump (async task) and the
dispatcher share the queue, and the previous implementation was a
``queue.Queue`` — this class mirrors the subset of that interface the
consumer uses (put with timeout, put_nowait, get_nowait, qsize,
task_done). ``task_done`` never raises: the dispatcher calls it once
per admission sweep rather than strictly per item, so the strict
``queue.Queue`` accounting would spuriously fail.
"""

from __future__ import annotations

import queue
import threading
import time

__all__ = ["PriorityWorkQueue", "prompt_cost"]


def prompt_cost(item: dict) -> int:
    """Scheduling cost of a work item: prompt length in characters."""
    prompt = item.get("prompt") or ""
    return len(str(prompt))


class PriorityWorkQueue:
    def __init__(
        self,
        maxsize: int = 0,
        policy: str = "priority",
        aging_chars_per_sec: float = 100.0,
        clock=time.monotonic,
    ) -> None:
        if policy not in ("fifo", "priority"):
            raise ValueError(f"unknown dispatch policy: {policy!r}")
        self._maxsize = maxsize
        self._policy = policy
        self._aging = float(aging_chars_per_sec)
        self._clock = clock
        self._lock = threading.Lock()
        self._items: list[tuple[int, float, dict]] = []  # (seq, enqueued_at, item)
        self._seq = 0
        self._unfinished = 0

    # -- producers ----------------------------------------------------
    def put_nowait(self, item: dict) -> None:
        with self._lock:
            if self._maxsize and len(self._items) >= self._maxsize:
                raise queue.Full
            self._append(item)

    def put(self, item: dict, timeout: float | None = None) -> None:
        # The pump is the only blocking-put caller and the queue is
        # 256 deep; a simple spin with the caller's timeout preserves
        # the queue.Full-on-timeout contract without condition plumbing.
        deadline = None if timeout is None else self._clock() + timeout
        while True:
            try:
                self.put_nowait(item)
                return
            except queue.Full:
                if deadline is not None and self._clock() >= deadline:
                    raise
                time.sleep(0.05)

    def _append(self, item: dict) -> None:
        self._seq += 1
        self._items.append((self._seq, self._clock(), item))
        self._unfinished += 1

    # -- consumer -----------------------------------------------------
    def get_nowait(self) -> dict:
        with self._lock:
            if not self._items:
                raise queue.Empty
            idx = self._pick_index()
            _, _, item = self._items.pop(idx)
            return item

    def peek_nowait(self) -> dict:
        """The item get_nowait() would return, without removing it.

        Issue #27: token-budget admission must price the head item
        BEFORE committing to the pop — if it does not fit the budget,
        it stays queued (head-of-line, deliberately: with the
        priority policy the head is the cheapest effective item, and
        scanning past it would break the ordering's fairness). Only
        the dispatcher thread consumes, so peek-then-get is race-free.
        """
        with self._lock:
            if not self._items:
                raise queue.Empty
            return self._items[self._pick_index()][2]

    def _pick_index(self) -> int:
        if self._policy == "fifo" or len(self._items) == 1:
            # Items are appended in arrival order; index 0 is oldest.
            return 0
        now = self._clock()
        best_idx, best_key = 0, None
        for idx, (seq, enqueued_at, item) in enumerate(self._items):
            waited = max(0.0, now - enqueued_at)
            effective = max(0.0, prompt_cost(item) - self._aging * waited)
            key = (effective, seq)
            if best_key is None or key < best_key:
                best_key, best_idx = key, idx
        return best_idx

    # -- queue.Queue compatibility ------------------------------------
    def qsize(self) -> int:
        with self._lock:
            return len(self._items)

    def empty(self) -> bool:
        return self.qsize() == 0

    def full(self) -> bool:
        with self._lock:
            return bool(self._maxsize) and len(self._items) >= self._maxsize

    def task_done(self) -> None:
        with self._lock:
            if self._unfinished > 0:
                self._unfinished -= 1
