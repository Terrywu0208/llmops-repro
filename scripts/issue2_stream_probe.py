#!/usr/bin/env python3
"""Issue #2 probe: where does the SSE stream turn bursty?

Measures the same streaming request from three vantage points:

1. actor production   - per-delta timestamps recorded inside the Ray
                         actor before each Ray Queue put (returned in
                         the done event when LLMOPS_STREAM_DEBUG=1).
2. consumer relay     - per-delta timestamps recorded when the stream
                         server's get_async() returns (same done event).
3. client arrival     - raw socket chunk arrivals at this probe, for
                         both entry points (:8003 direct, :8000 via the
                         gateway relay).

Gap statistics per vantage point show at which hop smooth production
turns into bursts (long stalls + several events delivered at once).

Usage: python scripts/issue2_stream_probe.py [url ...]
Default URLs: http://127.0.0.1:8003/stream http://127.0.0.1:8000/stream
"""

from __future__ import annotations

import json
import statistics
import sys
import time

import httpx

PROMPT = "Explain how a hash table works, step by step, in simple words."
MAX_TOKENS = 96


def gap_stats(ts_ms: list[float]) -> dict:
    if len(ts_ms) < 2:
        return {"n": len(ts_ms)}
    gaps = [round(b - a, 1) for a, b in zip(ts_ms, ts_ms[1:])]
    ordered = sorted(gaps)
    return {
        "n": len(ts_ms),
        "gap_median_ms": round(statistics.median(gaps), 1),
        "gap_p95_ms": round(ordered[int(0.95 * (len(ordered) - 1))], 1),
        "gap_max_ms": max(gaps),
        "gaps_lt_5ms": sum(1 for g in gaps if g < 5),
        "gaps_gt_200ms": sum(1 for g in gaps if g > 200),
    }


def probe(url: str) -> dict:
    chunk_rows: list[tuple[float, int]] = []  # (arrival ms, events in chunk)
    event_ts: list[float] = []
    done_payload: dict = {}
    buf = b""
    t0 = time.perf_counter()
    with httpx.Client(trust_env=False, timeout=None) as client:
        with client.stream(
            "POST", url, json={"prompt": PROMPT, "max_tokens": MAX_TOKENS}
        ) as resp:
            resp.raise_for_status()
            for raw in resp.iter_raw():
                now_ms = (time.perf_counter() - t0) * 1000.0
                buf += raw
                n_events = 0
                while b"\n\n" in buf:
                    block, buf = buf.split(b"\n\n", 1)
                    for line in block.split(b"\n"):
                        if not line.startswith(b"data: "):
                            continue
                        payload = json.loads(line[6:])
                        n_events += 1
                        event_ts.append(now_ms)
                        if payload.get("done"):
                            done_payload = payload
                if n_events:
                    chunk_rows.append((round(now_ms, 1), n_events))
    timing = done_payload.get("timing") or {}
    return {
        "url": url,
        "client_events": gap_stats(event_ts),
        "events_per_chunk_max": max((n for _, n in chunk_rows), default=0),
        "chunks_with_events": len(chunk_rows),
        "actor": gap_stats(timing.get("actor_delta_ts_ms") or []),
        "consumer_relay": gap_stats(timing.get("consumer_relay_ts_ms") or []),
        "done_stats": {
            k: (done_payload.get("stats") or {}).get(k)
            for k in ("output_tokens", "ttft_seconds", "tpot_seconds")
        },
    }


def main() -> None:
    urls = sys.argv[1:] or [
        "http://127.0.0.1:8003/stream",
        "http://127.0.0.1:8000/stream",
    ]
    for url in urls:
        for run in (1, 2):
            result = probe(url)
            print(f"== {url} run {run}: {json.dumps(result)}", flush=True)


if __name__ == "__main__":
    main()
