#!/usr/bin/env python3
"""Issue #10 burst test: what does an overload burst look like?

Fires N concurrent POST /generate calls (slow: 256 tokens each) and
records, per request, the HTTP status and — for accepted ones — the
wall time until the result completes. Appends a summary record with
a before/after label to evidence/issue10_burst_test.json.

Before admission control: every request is accepted (202) and the
tail latency explodes. After: only GATEWAY_MAX_INFLIGHT requests are
accepted, the rest get an immediate, retryable 429, and the accepted
set completes with a much healthier tail.

Usage: python scripts/issue10_burst_test.py <label> [n]
"""

from __future__ import annotations

import asyncio
import json
import statistics
import sys
import time
from pathlib import Path

import httpx

GATEWAY = "http://127.0.0.1:8000"
ROOT = Path(__file__).resolve().parent.parent
OUT_FILE = ROOT / "evidence" / "issue10_burst_test.json"
PROMPT = "Explain how a hash table works, step by step, in simple words."
DEADLINE_S = 900.0


async def one(client: httpx.AsyncClient, idx: int) -> dict:
    t0 = time.perf_counter()
    try:
        resp = await client.post(
            f"{GATEWAY}/generate",
            json={"prompt": PROMPT, "max_tokens": 256},
            timeout=30.0,
        )
        status = resp.status_code
        rid = resp.json().get("request_id") if status == 202 else None
    except Exception as exc:  # noqa: BLE001
        return {"idx": idx, "http": f"error:{type(exc).__name__}"}
    if rid is None:
        return {"idx": idx, "http": status}
    deadline = t0 + DEADLINE_S
    while time.perf_counter() < deadline:
        try:
            got = await client.get(f"{GATEWAY}/result/{rid}", timeout=10.0)
            if got.json().get("status") != "pending":
                return {
                    "idx": idx,
                    "http": status,
                    "completion_s": round(time.perf_counter() - t0, 1),
                    "final_status": got.json().get("status"),
                }
        except Exception:  # noqa: BLE001
            pass
        await asyncio.sleep(2.0)
    return {"idx": idx, "http": status, "completion_s": None,
            "final_status": "timeout"}


async def main() -> None:
    label = sys.argv[1]
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 40
    async with httpx.AsyncClient(trust_env=False) as client:
        rows = await asyncio.gather(*(one(client, i) for i in range(n)))
    counts: dict[str, int] = {}
    walls: list[float] = []
    for row in rows:
        counts[str(row["http"])] = counts.get(str(row["http"]), 0) + 1
        if row.get("completion_s") is not None:
            walls.append(row["completion_s"])
    record = {
        "label": label,
        "n": n,
        "http_counts": counts,
        "completed": len(walls),
        "completion_median_s": round(statistics.median(walls), 1) if walls else None,
        "completion_p95_s": (
            round(sorted(walls)[int(0.95 * (len(walls) - 1))], 1) if walls else None
        ),
        "completion_max_s": max(walls) if walls else None,
    }
    history = []
    if OUT_FILE.exists():
        history = json.loads(OUT_FILE.read_text())
    history.append(record)
    OUT_FILE.write_text(json.dumps(history, indent=2))
    print(json.dumps(record))


if __name__ == "__main__":
    asyncio.run(main())
