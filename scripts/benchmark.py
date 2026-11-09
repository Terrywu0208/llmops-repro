"""Concurrency-sweep benchmark for the LLMOps gateway (phase 3).

Methodology (upgraded from phase 2):
- Each concurrency level runs ROUNDS independent rounds of N prompts;
  the headline numbers are the MEDIAN across rounds, and every round's
  raw summary is kept in the JSON so spread is visible (no cherry
  picking a single run).
- Client-observed latency p50/p95/p99, request throughput and token
  throughput are measured exactly as in phase 2, and are now joined
  with the SERVER-SIDE perf split stored in the features table
  (queue wait, TTFT, generation time, TPOT per request), so a level's
  bottleneck is attributable instead of guessed.

Usage:
    python scripts/benchmark.py [--levels 1,2,4,8] [--n 32]
                                [--rounds 3] [--timeout 900]
                                [--url http://localhost:8000]
                                [--out evidence/benchmark_results.json]

Writes the JSON report and prints a markdown table.
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EVIDENCE = PROJECT_ROOT / "evidence"
RESULTS_DB = PROJECT_ROOT / "data" / "results.db"

PROMPTS = [
    "What is the capital of France? Answer in one sentence.",
    "Explain what a queue is in computer science, in two sentences.",
    "Give one tip for staying healthy while working at a desk.",
    "What does a database index do? Answer briefly.",
    "Summarize why the sky is blue in one or two sentences.",
    "Name three primary colors and one fact about each.",
    "What is the difference between a virus and a bacterium?",
    "Describe how a bicycle stays upright, in two sentences.",
]


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, int(round((pct / 100.0) * (len(ordered) - 1))))
    return ordered[idx]


def _median(values: list[float]) -> float:
    return round(statistics.median(values), 3) if values else 0.0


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


def run_one(client: httpx.Client, base: str, prompt: str, timeout: float) -> dict:
    started = time.perf_counter()
    request_id = ""
    try:
        resp = client.post(f"{base}/generate", json={"prompt": prompt}, timeout=30.0)
        resp.raise_for_status()
        request_id = resp.json()["request_id"]
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "request_id": request_id,
                "latency_s": time.perf_counter() - started,
                "output": "", "error": f"submit:{type(exc).__name__}"}
    deadline = started + timeout
    while time.perf_counter() < deadline:
        try:
            got = client.get(f"{base}/result/{request_id}", timeout=15.0)
            payload = got.json()
        except Exception:  # noqa: BLE001
            time.sleep(1.0)
            continue
        status = str(payload.get("status", ""))
        if status == "completed":
            return {"ok": True, "request_id": request_id,
                    "latency_s": time.perf_counter() - started,
                    "output": payload.get("output", "") or "", "error": ""}
        if status.startswith("error"):
            return {"ok": False, "request_id": request_id,
                    "latency_s": time.perf_counter() - started,
                    "output": "", "error": status}
        time.sleep(1.0)
    return {"ok": False, "request_id": request_id,
            "latency_s": time.perf_counter() - started,
            "output": "", "error": "timeout"}


def feature_split(request_ids: list[str]) -> dict:
    """Median server-side perf split (ms) for the given requests."""
    split = {"queue_wait_ms": 0.0, "ttft_ms": 0.0, "gen_ms": 0.0, "tpot_ms": 0.0}
    if not request_ids or not RESULTS_DB.exists():
        return split
    conn = sqlite3.connect(str(RESULTS_DB))
    try:
        placeholders = ",".join("?" * len(request_ids))
        rows = conn.execute(
            "SELECT queue_wait_ms, ttft_ms, gen_ms, tpot_ms FROM features"
            f" WHERE request_id IN ({placeholders})",
            request_ids,
        ).fetchall()
    except sqlite3.OperationalError:
        rows = []
    finally:
        conn.close()
    for idx, key in enumerate(split):
        values = [r[idx] for r in rows if r[idx] is not None]
        split[key] = _median(values)
    return split


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--levels", default="1,2,4,8")
    parser.add_argument("--n", type=int, default=32)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=900.0)
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--out", default="benchmark_results.json")
    args = parser.parse_args()

    tokenizer = None
    try:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            str(PROJECT_ROOT / "models" / "smollm2-135m-instruct")
        )
    except Exception as exc:  # noqa: BLE001
        print(f"tokenizer unavailable ({exc}); token counts will be 0")

    def count_tokens(text: str) -> int:
        if tokenizer is None or not text:
            return 0
        return len(tokenizer(text)["input_ids"])

    results = []
    with httpx.Client(trust_env=False) as client:
        health = client.get(f"{args.url}/health", timeout=10.0)
        print(f"gateway health: {health.status_code} {health.text[:80]}")
        for _ in range(args.warmup):
            warm = run_one(client, args.url, PROMPTS[0], args.timeout)
            print(f"warmup ok={warm['ok']} latency={warm['latency_s']:.1f}s")
        for level in [int(x) for x in args.levels.split(",") if x.strip()]:
            rounds = []
            all_ids: list[str] = []
            for rnd in range(args.rounds):
                prompts = [PROMPTS[i % len(PROMPTS)] for i in range(args.n)]
                wall_started = time.perf_counter()
                with ThreadPoolExecutor(max_workers=level) as pool:
                    rows = list(pool.map(
                        lambda p: run_one(client, args.url, p, args.timeout),
                        prompts,
                    ))
                wall_s = time.perf_counter() - wall_started
                ok_rows = [r for r in rows if r["ok"]]
                all_ids.extend(r["request_id"] for r in ok_rows if r["request_id"])
                latencies = [r["latency_s"] for r in ok_rows]
                total_tokens = sum(count_tokens(r["output"]) for r in ok_rows)
                entry = {
                    "round": rnd + 1,
                    "sent": len(rows),
                    "succeeded": len(ok_rows),
                    "failed": len(rows) - len(ok_rows),
                    "wall_s": round(wall_s, 2),
                    "req_per_s": round(len(ok_rows) / wall_s, 3) if wall_s else 0.0,
                    "output_tokens": total_tokens,
                    "tokens_per_s": round(total_tokens / wall_s, 2) if wall_s else 0.0,
                    "latency_p50_s": round(_percentile(latencies, 50), 2),
                    "latency_p95_s": round(_percentile(latencies, 95), 2),
                    "latency_p99_s": round(_percentile(latencies, 99), 2),
                    "errors": sorted({r["error"] for r in rows if r["error"]}),
                }
                rounds.append(entry)
                print(f"level {level} round {rnd + 1}: {json.dumps(entry)}")
            split = feature_split(all_ids)
            flag_contention_outliers(rounds)
            clean = [r for r in rounds if not r["suspected_contention"]]
            level_entry = {
                "concurrency": level,
                "n_per_round": args.n,
                "rounds": rounds,
                "req_per_s_median": _median([r["req_per_s"] for r in rounds]),
                "tokens_per_s_median": _median([r["tokens_per_s"] for r in rounds]),
                "req_per_s_median_clean": _median(
                    [r["req_per_s"] for r in clean]),
                "tokens_per_s_median_clean": _median(
                    [r["tokens_per_s"] for r in clean]),
                "contention_flagged_rounds": [
                    r["round"] for r in rounds if r["suspected_contention"]],
                "latency_p50_s_median": _median([r["latency_p50_s"] for r in rounds]),
                "latency_p95_s_median": _median([r["latency_p95_s"] for r in rounds]),
                "latency_p99_s_median": _median([r["latency_p99_s"] for r in rounds]),
                "all_succeeded": all(r["failed"] == 0 for r in rounds),
                "server_split_median_ms": split,
            }
            results.append(level_entry)
            print(json.dumps(level_entry))

    EVIDENCE.mkdir(parents=True, exist_ok=True)
    out_path = EVIDENCE / args.out
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nwrote {out_path}")
    print("\n| concurrency | req/s (median) | tok/s (median) | p50 s | p95 s | queue ms | ttft ms | gen ms | tpot ms |")
    print("|---|---|---|---|---|---|---|---|---|")
    for e in results:
        s = e["server_split_median_ms"]
        print(
            f"| {e['concurrency']} | {e['req_per_s_median']} | {e['tokens_per_s_median']} "
            f"| {e['latency_p50_s_median']} | {e['latency_p95_s_median']} "
            f"| {s['queue_wait_ms']} | {s['ttft_ms']} | {s['gen_ms']} | {s['tpot_ms']} |"
        )
    for e in results:
        if e["contention_flagged_rounds"]:
            print(
                f"note: concurrency {e['concurrency']}: round(s) "
                f"{e['contention_flagged_rounds']} flagged as suspected "
                f"contention (req/s < {CONTENTION_RATIO:.0%} of the level "
                f"median); clean medians: {e['req_per_s_median_clean']} "
                f"req/s, {e['tokens_per_s_median_clean']} tok/s"
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
