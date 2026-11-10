"""Issue #15 verification: DLQ (poison request) and graceful drain.

Modes:
  poison  Send a deterministically failing request (max_tokens=-5 makes
          vLLM's SamplingParams raise ValueError inside the actor on
          every attempt) straight to Kafka, plus one healthy gateway
          request. Expect: 3 attempts, a terminal error row, a DLQ
          record with failure metadata, and the healthy request
          completing normally.
  drain   Submit 6 long gateway requests, SIGTERM the consumer while
          they are in flight, and verify every one still completes,
          the consumer exits on its own, and shutdown stays bounded.

Evidence is written to evidence/issue15_reliability.json (append-merge).
"""
import json
import os
import signal
import sqlite3
import sys
import time

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(ROOT, ".venv", "lib"))
EVIDENCE = os.path.join(ROOT, "evidence", "issue15_reliability.json")
DB = os.path.join(ROOT, "data", "results.db")
BOOTSTRAP = "[::1]:19092"


def save(key: str, data: dict) -> None:
    doc = {}
    if os.path.exists(EVIDENCE):
        with open(EVIDENCE) as fh:
            doc = json.load(fh)
    doc[key] = data
    with open(EVIDENCE, "w") as fh:
        json.dump(doc, fh, indent=2)
    print(f"[evidence] {key}: {json.dumps(data)[:400]}", flush=True)


def row_for(request_id: str):
    conn = sqlite3.connect(DB, timeout=5.0)
    try:
        return conn.execute(
            "SELECT status, model_version FROM results WHERE request_id = ?",
            (request_id,),
        ).fetchone()
    finally:
        conn.close()


def wait_row(request_id: str, timeout_s: float):
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        row = row_for(request_id)
        if row is not None:
            return row
        time.sleep(2.0)
    return None


def consumer_pid() -> int:
    for pid in os.listdir("/proc"):
        if not pid.isdigit():
            continue
        try:
            with open(f"/proc/{pid}/cmdline", "rb") as fh:
                cmd = fh.read().decode("utf-8", "ignore")
            if "app/consumer.py" in cmd and "issue15" not in cmd:
                return int(pid)
        except OSError:
            continue
    raise RuntimeError("consumer process not found")


def poison() -> None:
    import httpx
    from kafka import KafkaConsumer, KafkaProducer

    rid = "i15-poison-1"
    producer = KafkaProducer(
        bootstrap_servers=BOOTSTRAP,
        value_serializer=lambda v: json.dumps(v).encode("utf-8"),
    )
    producer.send("inference.requests",
                  {"request_id": rid, "prompt": "hello", "max_tokens": -5})
    producer.flush(timeout=10)
    producer.close()

    with httpx.Client(trust_env=False, timeout=30.0) as client:
        resp = client.post("http://127.0.0.1:8000/generate",
                           json={"prompt": "The capital of France is",
                                 "max_tokens": 32})
        healthy_id = resp.json()["request_id"]

    poison_row = wait_row(rid, 240)
    healthy_row = wait_row(healthy_id, 240)

    dlq_records = []
    consumer = KafkaConsumer(
        "inference.dlq",
        bootstrap_servers=BOOTSTRAP,
        group_id=f"i15-dlq-check-{int(time.time())}",
        auto_offset_reset="earliest",
        enable_auto_commit=False,
        value_deserializer=lambda b: json.loads(b.decode("utf-8")),
        consumer_timeout_ms=15000,
    )
    for message in consumer:
        if message.value.get("request_id") == rid:
            dlq_records.append(message.value)
            break
    consumer.close()

    save("poison_dlq", {
        "poison_request_id": rid,
        "poison_row": poison_row,
        "dlq_record": dlq_records[0] if dlq_records else None,
        "healthy_request_id": healthy_id,
        "healthy_row": healthy_row,
        "passed": bool(
            poison_row and poison_row[0].startswith("error:")
            and dlq_records and dlq_records[0].get("attempts") == 3
            and healthy_row and healthy_row[0] == "completed"
        ),
    })


def drain() -> None:
    import httpx

    ids = []
    with httpx.Client(trust_env=False, timeout=30.0) as client:
        for i in range(6):
            resp = client.post(
                "http://127.0.0.1:8000/generate",
                json={"prompt": f"Write a long story about a robot, part {i}.",
                      "max_tokens": 256},
            )
            ids.append(resp.json()["request_id"])
    time.sleep(3.0)  # let the consumer pick them up and start generating
    pid = consumer_pid()
    t0 = time.time()
    os.kill(pid, signal.SIGTERM)
    exit_after = None
    while time.time() - t0 < 240:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            exit_after = time.time() - t0
            break
        time.sleep(1.0)
    rows = {rid: row_for(rid) for rid in ids}
    completed = sum(1 for r in rows.values() if r and r[0] == "completed")
    save("graceful_drain", {
        "consumer_pid": pid,
        "submitted": len(ids),
        "completed_after_sigterm": completed,
        "rows": {k: v for k, v in rows.items()},
        "consumer_exit_seconds_after_sigterm": exit_after,
        "passed": bool(completed == len(ids) and exit_after is not None),
    })


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "poison"
    {"poison": poison, "drain": drain}[mode]()
