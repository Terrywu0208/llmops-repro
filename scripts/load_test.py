#!/usr/bin/env python3
"""Burst load test against the local FastAPI gateway.

Sends N prompts concurrently to POST http://localhost:8000/generate, then
polls GET /result/{id} until all complete or a 300s timeout. Prints sent /
succeeded / failed / wall time / throughput / p50 / p95 latency and writes a
JSON summary to evidence/load_test_summary.json.

Usage:
  python scripts/load_test.py [--n 60] [--concurrency 20] [--shift]
  python scripts/load_test.py --base-url http://localhost:8000

Uses httpx if available, otherwise falls back to requests. Stdlib
concurrent.futures drives concurrency either way. Local only, $0.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import statistics
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SUMMARY_PATH = REPO_ROOT / "evidence" / "load_test_summary.json"

NORMAL_PROMPTS = [
    "Explain continuous batching in one sentence.",
    "What does a load balancer do?",
    "Why does a bounded queue prevent out of memory errors?",
    "Describe paged attention briefly.",
    "What is data drift?",
    "How does Prometheus collect metrics?",
    "What is a trace in OpenTelemetry?",
    "Explain backpressure in a streaming system.",
    "What does an autoscaler watch?",
    "Why decouple ingestion with Kafka?",
    "What is the p95 latency?",
    "Describe the role of a model registry.",
]

# Longer, shifted-topic (cooking / gardening) prompts — different lengths and
# vocabulary, which is exactly what should move the drift features.
SHIFT_PROMPTS = [
    "Write a long detailed recipe for a slow braised stew with roasted bones, onions, celery, carrots, bay leaves and peppercorns simmered for four hours until the sauce coats the back of a spoon, then explain how to store the leftovers, reheat them safely the next day, and serve them with mashed potatoes whipped with warm milk and butter.",
    "Explain in detail how to plan a vegetable garden for a full year, including rotating crops between raised beds, sowing beans after the last frost, mulching around young plants to retain moisture, composting kitchen scraps and dry leaves for several months, pruning roses in early spring, and protecting tender seedlings with fleece on frosty nights.",
    "Describe step by step how to bake a crusty loaf from scratch: kneading the dough for ten minutes until smooth and elastic, leaving it to rise somewhere warm for an hour, shaping it, baking it on the hottest shelf until the crust blisters, cooling it on a rack, and slicing it only once it has rested.",
    "Give a complete guide to making chutney and jam at home, covering sterilized jars, simmering apples with vinegar sugar onions and raisins until thick and glossy, testing for setting point on a cold saucer, potting into warm jars, and storing everything in a cool dark cupboard for months.",
]


def _percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    if len(values) == 1:
        return values[0]
    # Nearest-rank-ish via statistics.quantiles when possible.
    try:
        qs = statistics.quantiles(values, n=100, method="inclusive")
        idx = max(0, min(99, int(round(pct * 100)) - 1))
        return qs[idx]
    except Exception:
        ordered = sorted(values)
        k = max(0, min(len(ordered) - 1, int(round(pct * (len(ordered) - 1)))))
        return ordered[k]


def main() -> int:
    ap = argparse.ArgumentParser(description="Burst load test for the LLMOps gateway")
    ap.add_argument("--n", type=int, default=60, help="number of prompts to send (default 60)")
    ap.add_argument("--concurrency", type=int, default=20, help="concurrent senders (default 20)")
    ap.add_argument("--shift", action="store_true", help="use long shifted-topic (cooking/gardening) prompts")
    ap.add_argument("--base-url", default="http://localhost:8000", help="gateway base URL")
    ap.add_argument("--timeout", type=float, default=300.0, help="overall poll timeout seconds (default 300)")
    ap.add_argument("--max-new-tokens", type=int, default=32)
    args = ap.parse_args()

    base = args.base_url.rstrip("/")
    pool = SHIFT_PROMPTS if args.shift else NORMAL_PROMPTS
    prompts = [pool[i % len(pool)] for i in range(args.n)]

    # Prefer httpx; fall back to requests. Both are in requirements.txt.
    try:
        import httpx

        def post_generate(prompt: str) -> tuple[str | None, float, str | None]:
            t0 = time.perf_counter()
            try:
                with httpx.Client(timeout=30.0, trust_env=False) as c:
                    r = c.post(f"{base}/generate", json={"prompt": prompt, "max_new_tokens": args.max_new_tokens})
                dt_ms = (time.perf_counter() - t0) * 1000
                if r.status_code not in (200, 202):
                    return None, dt_ms, f"HTTP {r.status_code}: {r.text[:200]}"
                data = r.json()
                rid = data.get("request_id") or data.get("id")
                return (str(rid) if rid else None), dt_ms, (None if rid else f"no request_id in {data}")

            except Exception as exc:
                return None, (time.perf_counter() - t0) * 1000, str(exc)

        def get_result(rid: str) -> dict | None:
            try:
                with httpx.Client(timeout=15.0, trust_env=False) as c:
                    r = c.get(f"{base}/result/{rid}")
                if r.status_code == 200:
                    return r.json()
                return None
            except Exception:
                return None

    except ImportError:
        import requests  # type: ignore

        def post_generate(prompt: str) -> tuple[str | None, float, str | None]:  # type: ignore[no-redef]
            t0 = time.perf_counter()
            try:
                r = requests.post(
                    f"{base}/generate",
                    json={"prompt": prompt, "max_new_tokens": args.max_new_tokens},
                    timeout=30,
                )
                dt_ms = (time.perf_counter() - t0) * 1000
                if r.status_code not in (200, 202):
                    return None, dt_ms, f"HTTP {r.status_code}: {r.text[:200]}"
                data = r.json()
                rid = data.get("request_id") or data.get("id")
                return (str(rid) if rid else None), dt_ms, (None if rid else f"no request_id in {data}")
            except Exception as exc:
                return None, (time.perf_counter() - t0) * 1000, str(exc)

        def get_result(rid: str) -> dict | None:  # type: ignore[no-redef]
            try:
                r = requests.get(f"{base}/result/{rid}", timeout=15)
                if r.status_code == 200:
                    return r.json()
                return None
            except Exception:
                return None

    print(f"Load test: n={args.n} concurrency={args.concurrency} shift={args.shift} base={base}")
    wall0 = time.perf_counter()

    # --- Send burst ---
    request_ids: list[str] = []
    send_errors: list[str] = []
    submit_ms: list[float] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        futures = [ex.submit(post_generate, p) for p in prompts]
        for fut in concurrent.futures.as_completed(futures):
            rid, dt_ms, err = fut.result()
            submit_ms.append(dt_ms)
            if rid:
                request_ids.append(rid)
            else:
                send_errors.append(err or "unknown send error")
    print(f"Sent: {args.n}  accepted: {len(request_ids)}  send-failed: {len(send_errors)}")
    for e in send_errors[:5]:
        print(f"  send error: {e}")

    # --- Poll results until done / timeout ---
    pending: set[str] = set(request_ids)
    done_results: dict[str, dict] = {}
    deadline = time.perf_counter() + args.timeout
    poll_started = time.perf_counter()
    while pending and time.perf_counter() < deadline:
        for rid in list(pending):
            res = get_result(rid)
            if res is None:
                continue
            status = str(res.get("status", "")).lower()
            # Treat explicit terminal states, or presence of output text, as done.
            if status in ("done", "completed", "complete", "success", "succeeded", "finished") or res.get("output") or res.get("text") or res.get("result"):
                done_results[rid] = res
                pending.discard(rid)
            elif status in ("error", "failed", "failure"):
                done_results[rid] = res
                pending.discard(rid)
        if pending:
            time.sleep(0.5)
    timed_out = len(pending)

    wall = time.perf_counter() - wall0
    # Succeeded = completed with output and no error status.
    succeeded = 0
    latencies_ms: list[float] = []
    for rid, res in done_results.items():
        status = str(res.get("status", "")).lower()
        if status in ("error", "failed", "failure") or res.get("error"):
            continue
        succeeded += 1
        lat = res.get("latency_ms")
        if lat is None:
            lat = res.get("latency")
        if isinstance(lat, (int, float)):
            latencies_ms.append(float(lat))
    # Fall back to client submit timing if server gave no latency at all.
    latency_source = "server latency_ms"
    if not latencies_ms:
        latencies_ms = submit_ms
        latency_source = "client submit timing (server returned no latency_ms)"

    failed = args.n - succeeded
    throughput = (succeeded / wall) if wall > 0 else 0.0
    p50 = _percentile(latencies_ms, 0.50)
    p95 = _percentile(latencies_ms, 0.95)

    print(f"Succeeded: {succeeded}")
    print(f"Failed: {failed} (send-failed={len(send_errors)}, timed-out={timed_out}, poll-wait={time.perf_counter() - poll_started:.1f}s)")
    print(f"Wall time: {wall:.2f}s")
    print(f"Throughput: {throughput:.2f} req/s (succeeded / wall)")
    print(f"Latency ({latency_source}): p50={p50:.1f} ms  p95={p95:.1f} ms" if p50 is not None and p95 is not None else "Latency: n/a (no samples)")

    summary = {
        "n": args.n,
        "concurrency": args.concurrency,
        "shift": args.shift,
        "base_url": base,
        "sent": args.n,
        "accepted": len(request_ids),
        "succeeded": succeeded,
        "failed": failed,
        "send_failed": len(send_errors),
        "timed_out": timed_out,
        "wall_time_s": round(wall, 3),
        "throughput_req_per_s": round(throughput, 3),
        "latency_source": latency_source,
        "p50_ms": round(p50, 2) if p50 is not None else None,
        "p95_ms": round(p95, 2) if p95 is not None else None,
        "send_errors_sample": send_errors[:5],
    }
    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Summary written to: {SUMMARY_PATH}")
    # Non-zero exit only if nothing succeeded — useful in run_all.sh demo.
    return 0 if succeeded > 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
