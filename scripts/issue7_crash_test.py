#!/usr/bin/env python3
"""Issue #7 crash test: does a killed consumer lose accepted requests?

Two phases, driven from the shell so the operator controls the kill:

  submit  - send N slow requests to the gateway, store their ids in
            evidence/issue7_ids.json.
  wait    - poll GET /result/{id} until every id reaches a terminal
            state or the timeout expires; append the outcome (with a
            before/after label) to evidence/issue7_crash_test.json.

Expected: with commit-at-enqueue offsets, requests that were queued
or in flight at kill time stay `pending` forever after the restart.
With commit-after-persist offsets they are redelivered and complete.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import httpx

GATEWAY = "http://127.0.0.1:8000"
ROOT = Path(__file__).resolve().parent.parent
IDS_FILE = ROOT / "evidence" / "issue7_ids.json"
OUT_FILE = ROOT / "evidence" / "issue7_crash_test.json"
PROMPT = "Explain how a hash table works, step by step, in simple words."


def submit(n: int = 10, max_tokens: int = 256) -> None:
    ids = []
    with httpx.Client(trust_env=False, timeout=30.0) as client:
        for _ in range(n):
            resp = client.post(
                f"{GATEWAY}/generate",
                json={"prompt": PROMPT, "max_tokens": max_tokens},
            )
            resp.raise_for_status()
            ids.append(resp.json()["request_id"])
    IDS_FILE.write_text(json.dumps(ids, indent=2))
    print(f"submitted {len(ids)} requests -> {IDS_FILE}")


def wait(label: str, timeout: float = 420.0) -> None:
    ids = json.loads(IDS_FILE.read_text())
    deadline = time.time() + timeout
    final: dict[str, str] = {}
    with httpx.Client(trust_env=False, timeout=10.0) as client:
        while time.time() < deadline:
            pending = 0
            for rid in ids:
                if final.get(rid) not in (None, "pending"):
                    continue
                try:
                    status = client.get(f"{GATEWAY}/result/{rid}").json().get(
                        "status", "pending"
                    )
                except Exception:  # noqa: BLE001
                    status = "pending"
                final[rid] = status
                if status == "pending":
                    pending += 1
            if pending == 0:
                break
            time.sleep(5.0)
    counts: dict[str, int] = {}
    for status in final.values():
        counts[status] = counts.get(status, 0) + 1
    record = {"label": label, "counts": counts, "total": len(ids)}
    history = []
    if OUT_FILE.exists():
        history = json.loads(OUT_FILE.read_text())
    history.append(record)
    OUT_FILE.write_text(json.dumps(history, indent=2))
    print(json.dumps(record))


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "submit":
        submit()
    elif len(sys.argv) >= 3 and sys.argv[1] == "wait":
        wait(sys.argv[2])
    else:
        print(__doc__)
        sys.exit(2)
