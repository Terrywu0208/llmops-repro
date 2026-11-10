#!/usr/bin/env python3
"""Mixed-workload benchmark (issues B and C).

Submits a burst of LONG prompts (~1500 tokens of context) followed
immediately by SHORT prompts (~20 tokens), all concurrently, and
reports per-class latency. This is the workload shape that exposes
(1) prefill/decode interference — long prefills stalling short
requests — and (2) dispatch-order effects — short requests queueing
behind long generations under FIFO.

Transports:
- gateway: POST :8000/generate + poll /result (the Kafka path;
  end-to-end latency per request).
- stream:  POST :8003/stream (SSE; also records per-request TTFT and
  TPOT from the stream's final stats event).

Usage:
  .venv/bin/python scripts/bench_mixed.py --transport gateway \
      --longs 4 --shorts 12 --rounds 2 --out bench_mixed_fifo.json
"""

from __future__ import annotations

import argparse
import json
import statistics
import threading
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]

SHORT_PROMPTS = [
    "What is the capital of Japan?",
    "Name a primary color.",
    "What is 17 plus 25?",
    "Translate 'thank you' to French.",
    "What planet is known as the Red Planet?",
    "Who wrote Romeo and Juliet?",
    "What is the chemical symbol for gold?",
    "How many days are in a leap year?",
    "What is the largest ocean on Earth?",
    "Name the process plants use to make food.",
    "What is the square root of 144?",
    "Which language is spoken in Brazil?",
]

_FILLER = (
    "The municipal archive keeps a record of every bridge inspection "
    "carried out in the valley since 1962. Each report lists the "
    "structure, the inspector, the weather on the day of the visit, "
    "and a short note about the condition of the deck, the cables, "
    "and the footings. Clerks copy the notes into a ledger at the end "
    "of each month, and the ledger is stored in the basement vault. "
)


def long_prompt(i: int) -> str:
    body = _FILLER * 12  # ~1250 tokens, under the gateway 8000-char cap
    return (
        f"{body}\nBased only on the passage above, in one short "
        f"sentence: where is the ledger stored? (copy {i})"
    )


def run_gateway(prompt: str, max_tokens: int) -> dict:
    t0 = time.perf_counter()
    with httpx.Client(trust_env=False, timeout=1200.0) as c:
        r = c.post(
            "http://localhost:8000/generate",
            json={"prompt": prompt, "max_tokens": max_tokens},
        )
        r.raise_for_status()
        rid = r.json()["request_id"]
        while True:
            res = c.get(f"http://localhost:8000/result/{rid}").json()
            if res.get("status") in ("completed", "failed"):
                break
            time.sleep(0.5)
    return {"latency_s": time.perf_counter() - t0, "status": res.get("status")}


def run_stream(prompt: str, max_tokens: int) -> dict:
    t0 = time.perf_counter()
    ttft = None
    stats = {}
    with httpx.Client(trust_env=False, timeout=1200.0) as c:
        with c.stream(
            "POST",
            "http://localhost:8003/stream",
            json={"prompt": prompt, "max_tokens": max_tokens},
        ) as resp:
            resp.raise_for_status()
            for line in resp.iter_lines():
                if not line.startswith("data:"):
                    continue
                payload = json.loads(line[5:])
                if "token" in payload and ttft is None:
                    ttft = time.perf_counter() - t0
                if payload.get("done"):
                    stats = payload.get("stats", {})
    return {
        "latency_s": time.perf_counter() - t0,
        "ttft_s": ttft,
        "tpot_s": stats.get("tpot_seconds"),
        "status": "completed",
    }


def pct(values, q):
    values = sorted(values)
    if not values:
        return None
    return values[min(len(values) - 1, int(q * len(values)))]


def one_round(transport: str, longs: int, shorts: int) -> dict:
    jobs = [("long", long_prompt(i), 48) for i in range(longs)]
    jobs += [
        ("short", SHORT_PROMPTS[i % len(SHORT_PROMPTS)], 24)
        for i in range(shorts)
    ]
    results: dict[str, list[dict]] = {"long": [], "short": []}
    lock = threading.Lock()
    runner = run_gateway if transport == "gateway" else run_stream

    def work(cls, prompt, mt):
        try:
            out = runner(prompt, mt)
        except Exception as exc:  # keep the round's data, mark failure
            out = {"latency_s": None, "status": f"error:{type(exc).__name__}"}
        with lock:
            results[cls].append(out)

    threads = [
        threading.Thread(target=work, args=j) for j in jobs
    ]
    t0 = time.perf_counter()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    makespan = time.perf_counter() - t0
    summary = {"makespan_s": round(makespan, 2)}
    for cls, rows in results.items():
        lat = [r["latency_s"] for r in rows if r.get("latency_s")]
        entry = {
            "n": len(rows),
            "ok": sum(1 for r in rows if r.get("status") == "completed"),
            "latency_p50_s": round(statistics.median(lat), 2) if lat else None,
            "latency_p95_s": round(pct(lat, 0.95), 2) if lat else None,
        }
        ttfts = [r["ttft_s"] for r in rows if r.get("ttft_s")]
        if ttfts:
            entry["ttft_p50_s"] = round(statistics.median(ttfts), 3)
            entry["ttft_p95_s"] = round(pct(ttfts, 0.95), 3)
        summary[cls] = entry
    return summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--transport", choices=["gateway", "stream"],
                    default="gateway")
    ap.add_argument("--longs", type=int, default=4)
    ap.add_argument("--shorts", type=int, default=12)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--out", default="bench_mixed.json")
    args = ap.parse_args()
    rounds = []
    for i in range(args.rounds):
        r = one_round(args.transport, args.longs, args.shorts)
        rounds.append(r)
        print(f"round {i + 1}: {json.dumps(r)}", flush=True)
        time.sleep(3)
    out = {
        "transport": args.transport,
        "longs": args.longs,
        "shorts": args.shorts,
        "rounds": rounds,
    }
    (ROOT / "evidence" / args.out).write_text(json.dumps(out, indent=2))
    print(f"wrote evidence/{args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
