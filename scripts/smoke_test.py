"""End-to-end smoke test for the local LLMOps stack.

Checks every component's health endpoint, then runs one real request
through the whole pipeline (gateway -> Kafka -> consumer -> Ray/vLLM
-> sqlite -> /result) and prints PASS/FAIL per check.

Usage: python scripts/smoke_test.py [--timeout 600]
"""
from __future__ import annotations

import argparse
import sys
import time

import httpx

CHECKS = [
    ("gateway", "http://localhost:8000/health"),
    ("mlflow", "http://localhost:5000/"),
    ("prometheus", "http://localhost:9090/-/healthy"),
    ("grafana", "http://localhost:3000/api/health"),
    ("jaeger", "http://localhost:16686/"),
    ("consumer metrics", "http://localhost:8002/metrics"),
]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--prompt", default="What is the capital of France? Answer in one sentence.")
    args = parser.parse_args()

    failures = 0
    with httpx.Client(trust_env=False) as client:
        for name, url in CHECKS:
            try:
                resp = client.get(url, timeout=10.0)
                ok = resp.status_code < 400
                extra = ""
                if name == "consumer metrics" and ok:
                    extra = "actors=" + (
                        "?" if "inference_actors" not in resp.text else "present"
                    )
                print(f"[{'PASS' if ok else 'FAIL'}] {name}: HTTP {resp.status_code} {extra}")
                failures += 0 if ok else 1
            except Exception as exc:  # noqa: BLE001
                print(f"[FAIL] {name}: {type(exc).__name__}")
                failures += 1

        # End-to-end generation.
        try:
            resp = client.post(
                "http://localhost:8000/generate",
                json={"prompt": args.prompt},
                timeout=30.0,
            )
            resp.raise_for_status()
            request_id = resp.json()["request_id"]
            started = time.perf_counter()
            status, output = "pending", ""
            while time.perf_counter() - started < args.timeout:
                got = client.get(f"http://localhost:8000/result/{request_id}", timeout=15.0)
                payload = got.json()
                status = str(payload.get("status", ""))
                if status == "completed":
                    output = payload.get("output", "") or ""
                    break
                if status.startswith("error"):
                    break
                time.sleep(2.0)
            ok = status == "completed"
            print(
                f"[{'PASS' if ok else 'FAIL'}] e2e generation: status={status} "
                f"in {time.perf_counter() - started:.1f}s output={output[:90]!r}"
            )
            failures += 0 if ok else 1
        except Exception as exc:  # noqa: BLE001
            print(f"[FAIL] e2e generation: {type(exc).__name__}: {exc}")
            failures += 1

    print(f"\nSMOKE {'OK' if failures == 0 else f'FAILED ({failures} check(s))'}")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
