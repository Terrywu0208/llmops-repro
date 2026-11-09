"""Standalone autoscaler for the local LLMOps reproduction.

Design (first principles, processes stay decoupled): the autoscaler cannot
call the consumer's in-process scale_pool() across a process boundary, so
it communicates through two observable surfaces only:

1. READ  the consumer's Prometheus endpoint http://localhost:8002/metrics
         and parse the ``inference_queue_depth`` gauge (checked every 2 s).
2. WRITE the desired replica count to data/desired_replicas.txt; the
         consumer's file-watcher thread polls that file and calls its own
         scale_pool(n).

Policy (replicas clamped to 1..3, starting at 1):
- queue depth > 8                       -> scale up by 1 (max 3)
- queue depth == 0 for 3 consecutive
  checks                                -> scale down by 1 (min 1)
- otherwise                             -> hold

Every decision (including holds after a change of state) is logged with a
timestamp to logs/autoscaler.log and stdout.

Run:  python app/autoscaler.py
Env:  CONSUMER_METRICS_URL (default http://localhost:8002/metrics),
      AUTOSCALE_INTERVAL_S (default 2).
"""

from __future__ import annotations

import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

# --------------------------------------------------------------------------
# Paths / config (resolved relative to the project root, from __file__)
# --------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
LOG_DIR = PROJECT_ROOT / "logs"
DESIRED_REPLICAS_FILE = DATA_DIR / "desired_replicas.txt"
LOG_FILE = LOG_DIR / "autoscaler.log"

METRICS_URL = os.environ.get("CONSUMER_METRICS_URL", "http://localhost:8002/metrics")
INTERVAL_S = float(os.environ.get("AUTOSCALE_INTERVAL_S", "2"))
MIN_REPLICAS = 1
MAX_REPLICAS = 2
SCALE_UP_DEPTH = 8        # strictly greater than this -> scale up
EMPTY_CHECKS_TO_SCALE_DOWN = 3

_QUEUE_DEPTH_RE = re.compile(r"^inference_queue_depth\s+([0-9eE.+-]+)\s*$", re.MULTILINE)
_INFLIGHT_RE = re.compile(r"^inference_inflight\s+([0-9eE.+-]+)\s*$", re.MULTILINE)


def log(message: str) -> None:
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {message}"
    print(line, flush=True)
    try:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        with LOG_FILE.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")
    except OSError:
        pass  # stdout copy already emitted; logging must never kill the loop


def fetch_queue_depth() -> float | None:
    """Parse inference_queue_depth out of the consumer's /metrics text.
    Returns None when the consumer is unreachable or the gauge is absent."""
    values = fetch_metrics()
    return None if values is None else values[0]


def fetch_metrics() -> tuple[float, float] | None:
    """Fetch (queue_depth, inflight) from the consumer's /metrics text.
    Returns None when the consumer is unreachable or gauges are absent.
    Scale-down must require inflight == 0 as well: the queue reads 0
    while the dispatcher is mid-batch, and killing a busy actor would
    fail every request in its in-flight batch (seen in load run 2)."""
    try:
        with urllib.request.urlopen(METRICS_URL, timeout=3) as resp:
            text = resp.read().decode("utf-8", errors="replace")
    except (urllib.error.URLError, OSError):
        return None
    match = _QUEUE_DEPTH_RE.search(text)
    if match is None:
        return None
    inflight_match = _INFLIGHT_RE.search(text)
    try:
        depth = float(match.group(1))
        inflight = float(inflight_match.group(1)) if inflight_match else 0.0
    except ValueError:
        return None
    return depth, inflight


def write_desired(replicas: int) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    # Write-then-rename so the consumer never reads a half-written file.
    tmp = DESIRED_REPLICAS_FILE.with_suffix(".tmp")
    tmp.write_text(f"{replicas}\n", encoding="utf-8")
    tmp.replace(DESIRED_REPLICAS_FILE)


def main() -> None:
    current = MIN_REPLICAS  # start state: 1 replica
    empty_streak = 0
    write_desired(current)
    log(f"autoscaler started: replicas={current} metrics={METRICS_URL} interval={INTERVAL_S}s")

    while True:
        metrics = fetch_metrics()
        if metrics is None:
            log("metrics unavailable (consumer down?); holding replicas")
            time.sleep(INTERVAL_S)
            continue
        depth, inflight = metrics

        if depth > SCALE_UP_DEPTH:
            empty_streak = 0
            new = min(MAX_REPLICAS, current + 1)
            if new != current:
                current = new
                write_desired(current)
                log(f"scale UP: queue_depth={depth:g} -> replicas={current}")
            else:
                log(f"queue_depth={depth:g} high but already at max replicas={current}")
        elif depth == 0 and inflight == 0:
            empty_streak += 1
            if empty_streak >= EMPTY_CHECKS_TO_SCALE_DOWN:
                empty_streak = 0
                new = max(MIN_REPLICAS, current - 1)
                if new != current:
                    current = new
                    write_desired(current)
                    log(f"scale DOWN: queue_depth=0 for {EMPTY_CHECKS_TO_SCALE_DOWN} checks -> replicas={current}")
                else:
                    log(f"queue empty, already at min replicas={current}")
            else:
                log(f"queue_depth=0 (empty streak {empty_streak}/{EMPTY_CHECKS_TO_SCALE_DOWN}); replicas={current}")
        else:
            empty_streak = 0
            log(f"hold: queue_depth={depth:g} replicas={current}")

        time.sleep(INTERVAL_S)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        log("autoscaler stopped (KeyboardInterrupt)")
