#!/usr/bin/env python3
"""Issue #26 routing A/B bench: round_robin vs least_loaded.

Workload designed to expose blind rotation: a burst of long
generations occupies every actor; short requests then drip in while
the longs are still running. Round-robin keeps alternating shorts
onto both actors regardless of who is busy; least-loaded sends them
to whichever actor currently runs fewer generations.

Per-actor work is measured from the OS (each InferenceActor
process's utime+stime delta over the run), not from self-reported
stats, so the distribution claim does not depend on the routing
code's own bookkeeping.

Usage: bench_routing.py --arm round_robin|least_loaded --out evidence/bench_routing_rr.json
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import httpx

GATEWAY = "http://localhost:8000"
LONG = ("The history of the Roman Empire is a long and complex story. " * 24) + "Summarize:"
SHORT = "The capital of France is"


def actor_cpu() -> dict:
    """pid -> cumulative CPU seconds for every InferenceActor proc."""
    out = {}
    for pid in os.listdir("/proc"):
        if not pid.isdigit():
            continue
        try:
            cmd = open(f"/proc/{pid}/cmdline", "rb").read()
            if b"InferenceActor" not in cmd:
                continue
            stat = open(f"/proc/{pid}/stat").read()
            parts = stat[stat.rindex(")") + 2:].split()
            ticks = int(parts[11]) + int(parts[12])  # utime + stime
            out[pid] = ticks / os.sysconf("SC_CLK_TCK")
        except OSError:
            continue
    return out


def pct(values: list, q: float) -> float:
    s = sorted(values)
    return s[min(len(s) - 1, int(q * len(s)))]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--longs", type=int, default=6)
    ap.add_argument("--shorts", type=int, default=8)
    ap.add_argument("--long-tokens", type=int, default=256)
    args = ap.parse_args()

    c = httpx.Client(trust_env=False, timeout=15.0, base_url=GATEWAY)

    def submit(payload: dict) -> str:
        return c.post("/generate", json=payload).json()["request_id"]

    def wait_result(rid: str, timeout: float = 240) -> dict:
        t0 = time.time()
        while time.time() - t0 < timeout:
            row = c.get(f"/result/{rid}").json()
            if row["status"] != "pending":
                return row
            time.sleep(1.0)
        return {"status": "TIMEOUT"}

    cpu0 = actor_cpu()
    t0 = time.time()
    long_ids = [submit({"prompt": LONG, "max_tokens": args.long_tokens})
                for _ in range(args.longs)]
    short_lat: list = []
    short_ids: list = []
    for _ in range(args.shorts):
        time.sleep(2.5)
        rid = submit({"prompt": SHORT, "max_tokens": 10})
        short_ids.append((rid, time.time()))
    for rid, submitted in short_ids:
        row = wait_result(rid)
        short_lat.append(round(time.time() - submitted, 2))
    for rid in long_ids:
        wait_result(rid)
    makespan = time.time() - t0
    cpu1 = actor_cpu()
    deltas = {pid: round(cpu1.get(pid, 0) - cpu0.get(pid, 0), 1)
              for pid in cpu1 if pid in cpu0}
    result = {
        "arm": args.arm,
        "longs": args.longs,
        "shorts": args.shorts,
        "short_latency_s": short_lat,
        "short_p50_s": pct(short_lat, 0.5),
        "short_p95_s": pct(short_lat, 0.95),
        "makespan_s": round(makespan, 1),
        "actor_cpu_delta_s": deltas,
    }
    Path(args.out).write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
