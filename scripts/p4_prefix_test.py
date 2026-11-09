"""Phase-4 station 18: prefix caching where it should actually help.

Every request shares one long system prompt (~450 tokens of
instructions) and asks a short unique question. Prefill is then the
dominant cost, so prefix caching has something real to cache —
unlike the Phase-3 A/B where the shared prefix was a ~15-token chat
template and TTFT did not move (319 -> 325 ms).

Usage: submit N requests through the gateway, then read the
server-side ttft_ms from the features table for exactly those
request ids. Run once per consumer configuration (prefix off / on)
and compare the medians.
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
GATEWAY = "http://localhost:8000"

SYSTEM_PROMPT = (
    "You are a careful teaching assistant for an operating-systems "
    "course. Follow these rules for every answer. Rule 1: answer in "
    "at most two short sentences. Rule 2: use plain language and avoid "
    "jargon unless the question explicitly asks for a technical term. "
    "Rule 3: if the question is ambiguous, state the most common "
    "interpretation and answer that. Rule 4: never invent facts; if "
    "you do not know, say so in one sentence. Rule 5: do not repeat "
    "the question back. Rule 6: prefer concrete examples over abstract "
    "definitions when both are possible. Rule 7: keep numbers exact "
    "when the question asks for a quantity. Rule 8: do not add "
    "warnings, disclaimers, or meta commentary. Rule 9: write in "
    "present tense. Rule 10: end the answer immediately after the "
    "second sentence, with no closing remarks. The course covers "
    "processes and threads, scheduling, virtual memory, file systems, "
    "and concurrency. Students are second-year undergraduates who "
    "have written C programs using fork, exec, and pthreads, and who "
    "have seen demand paging and page replacement algorithms in "
    "lecture. When a question mentions a mechanism, relate it to "
    "something the student has already implemented whenever that is "
    "possible, because connecting new material to working code is "
    "the fastest way for this cohort to build a correct mental "
    "model of the kernel. Avoid referring to specific textbook "
    "editions, page numbers, or figures, since students use several "
    "different books. If a question is outside the course scope, "
    "answer it briefly anyway under the same rules rather than "
    "refusing. Answers are graded by an automated checker that "
    "rewards correctness, brevity, and directness, in that order."
)

QUESTIONS = [
    "What is a process?",
    "What does fork do?",
    "What is a thread?",
    "What is demand paging?",
    "What is a page fault?",
    "What does a scheduler do?",
    "What is a race condition?",
    "What is a semaphore?",
    "What is virtual memory?",
    "What is a file descriptor?",
    "What is thrashing?",
    "What is a context switch?",
    "What is copy-on-write?",
    "What is an inode?",
    "What is deadlock?",
    "What is a mutex?",
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=48)
    ap.add_argument("--out", default="p4_prefix.json")
    args = ap.parse_args()

    prompts = [
        f"{SYSTEM_PROMPT}\n\nQuestion: {QUESTIONS[i % len(QUESTIONS)]}"
        for i in range(args.n)
    ]
    client = httpx.Client(base_url=GATEWAY, timeout=httpx.Timeout(900.0),
                          trust_env=False)

    def one(prompt: str) -> str:
        r = client.post("/generate", json={
            "prompt": prompt, "max_tokens": args.max_tokens})
        r.raise_for_status()
        rid = r.json()["request_id"]
        deadline = time.time() + 900
        while time.time() < deadline:
            got = client.get(f"/result/{rid}")
            if got.status_code == 200 and \
                    got.json().get("status") == "completed":
                return rid
            time.sleep(1.0)
        raise TimeoutError(rid)

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        ids = list(ex.map(one, prompts))
    wall = time.time() - t0

    db = sqlite3.connect(PROJECT_ROOT / "data" / "results.db")
    q = ",".join("?" for _ in ids)
    rows = db.execute(
        f"SELECT ttft_ms, gen_ms, queue_wait_ms FROM features "
        f"WHERE request_id IN ({q})", ids).fetchall()
    res = {
        "n": len(ids), "wall_s": round(wall, 2),
        "ttft_ms_median": round(statistics.median(r[0] for r in rows), 1),
        "gen_ms_median": round(statistics.median(r[1] for r in rows), 1),
        "queue_ms_median": round(statistics.median(r[2] for r in rows), 1),
    }
    out = PROJECT_ROOT / "evidence" / args.out
    out.write_text(json.dumps(res, indent=2))
    print(json.dumps(res))
    return 0


if __name__ == "__main__":
    sys.exit(main())
