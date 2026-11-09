#!/usr/bin/env python3
"""Issue #9 probe: what happens to a generation when its client leaves?

Opens an SSE stream (max_tokens=512), reads for ~1 s of token flow,
then disconnects. The interesting part happens afterwards: the probe
tails the consumer log for the actor's `generate_one ... finished`
line for this stream and reports how long after the disconnect the
generation actually stopped, and how many tokens it produced in
total.

Usage: python scripts/issue9_orphan_probe.py <consumer-log-path>
"""

from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

import httpx

URL = "http://127.0.0.1:8003/stream"
PROMPT = (
    "Write a long, detailed story about a lighthouse keeper who "
    "befriends a whale, chapter by chapter, without stopping."
)
FINISHED_RE = re.compile(
    r"generate_one (stream-[0-9a-f]+) finished: (\d+) tokens in ([\d.]+)s"
)


def main() -> None:
    log_path = Path(sys.argv[1])
    log_size_at_start = log_path.stat().st_size if log_path.exists() else 0

    tokens_seen = 0
    t0 = time.perf_counter()
    first_token_at: float | None = None
    disconnect_at: float | None = None
    with httpx.Client(trust_env=False, timeout=None) as client:
        with client.stream(
            "POST", URL, json={"prompt": PROMPT, "max_tokens": 512}
        ) as resp:
            buf = b""
            for raw in resp.iter_raw():
                buf += raw
                while b"\n\n" in buf:
                    block, buf = buf.split(b"\n\n", 1)
                    for line in block.split(b"\n"):
                        if line.startswith(b"data: "):
                            payload = json.loads(line[6:])
                            if "token" in payload:
                                tokens_seen += 1
                                if first_token_at is None:
                                    first_token_at = time.perf_counter()
                if (
                    first_token_at is not None
                    and time.perf_counter() - first_token_at >= 1.0
                ):
                    disconnect_at = time.perf_counter()
                    break
    if disconnect_at is None:
        disconnect_at = time.perf_counter()
    print(
        json.dumps(
            {
                "events_received_before_disconnect": tokens_seen,
                "disconnect_after_first_token_s": round(
                    disconnect_at - (first_token_at or t0), 2
                ),
            }
        ),
        flush=True,
    )

    # Tail the consumer log for this stream's actor finish line.
    deadline = time.time() + 300.0
    while time.time() < deadline:
        try:
            with log_path.open("rb") as fh:
                fh.seek(log_size_at_start)
                new_text = fh.read().decode("utf-8", errors="replace")
        except OSError:
            new_text = ""
        match = FINISHED_RE.search(new_text)
        if match:
            stopped_after_disconnect = time.perf_counter() - disconnect_at
            print(
                json.dumps(
                    {
                        "orphan_request_id": match.group(1),
                        "orphan_total_tokens": int(match.group(2)),
                        "orphan_gen_seconds": float(match.group(3)),
                        "orphan_stopped_after_disconnect_s": round(
                            stopped_after_disconnect, 1
                        ),
                    }
                ),
                flush=True,
            )
            return
        time.sleep(1.0)
    print(json.dumps({"orphan_finish_line": "not seen within 300 s"}))


if __name__ == "__main__":
    main()
