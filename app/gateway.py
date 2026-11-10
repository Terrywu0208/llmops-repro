"""Async FastAPI gateway for the local LLMOps reproduction.

POST /generate  -> publish the request to Kafka topic ``inference.requests``
                   and return 202 {"request_id": ...} immediately (ingestion
                   is decoupled from inference).
GET  /result/{id} -> read the inference result from sqlite data/results.db
                     ({"status": "pending"} while the consumer has not
                     written a row yet).
GET  /health

Observability:
- OpenTelemetry via app.otel_setup.setup_telemetry("gateway") when that
  module is importable (wrapped in try/except: telemetry must never crash
  the gateway), plus FastAPIInstrumentor.
- prometheus_client metrics HTTP server on :8001
  (gateway_requests_total, gateway_publish_latency).

Config via env: KAFKA_BOOTSTRAP (default localhost:9092),
GATEWAY_PORT (8000), GATEWAY_METRICS_PORT (8001),
GATEWAY_MAX_INFLIGHT (admission control, issue #10; default 64),
GATEWAY_INFLIGHT_EXPIRY_S (default 900).

Run:  python app/gateway.py   (or: uvicorn app.gateway:app --port 8000)
"""

from __future__ import annotations

import asyncio
import json
import os
import sqlite3
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

# --------------------------------------------------------------------------
# Paths / config (all resolved relative to the project root, from __file__)
# --------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DB = DATA_DIR / "results.db"

KAFKA_BOOTSTRAP = os.environ.get("KAFKA_BOOTSTRAP", "[::1]:19092")
REQUESTS_TOPIC = os.environ.get("KAFKA_REQUESTS_TOPIC", "inference.requests")
GATEWAY_PORT = int(os.environ.get("GATEWAY_PORT", "8000"))
METRICS_PORT = int(os.environ.get("GATEWAY_METRICS_PORT", "8001"))
DEFAULT_MAX_TOKENS = int(os.environ.get("DEFAULT_MAX_TOKENS", "128"))
# Admission control (issue #10): bound accepted-but-unfinished work so
# overload fails fast with a retryable 429 instead of silent, unbounded
# pending latency.
MAX_INFLIGHT = int(os.environ.get("GATEWAY_MAX_INFLIGHT", "64"))
INFLIGHT_EXPIRY_S = float(os.environ.get("GATEWAY_INFLIGHT_EXPIRY_S", "900"))
RETRY_AFTER_S = os.environ.get("GATEWAY_RETRY_AFTER_S", "2")
CONSUMER_STREAM_URL = os.environ.get(
    "CONSUMER_STREAM_URL", "http://127.0.0.1:8003/stream"
)

RESULTS_SCHEMA = """
CREATE TABLE IF NOT EXISTS results (
    request_id    TEXT PRIMARY KEY,
    status        TEXT,
    output        TEXT,
    latency_ms    REAL,
    batch_size    INTEGER,
    model_version TEXT,
    created_at    REAL
)
"""

# --------------------------------------------------------------------------
# OpenTelemetry (optional: never let telemetry break the app)
# --------------------------------------------------------------------------
try:  # pragma: no cover - depends on sibling module being present
    from app.otel_setup import setup_telemetry  # when run as a package
except Exception:  # noqa: BLE001
    try:
        from otel_setup import setup_telemetry  # when run from app/ dir
    except Exception:  # noqa: BLE001
        setup_telemetry = None  # type: ignore[assignment]

if setup_telemetry is not None:
    try:
        setup_telemetry("gateway")
    except Exception:  # noqa: BLE001 - telemetry is best-effort only
        pass

# --------------------------------------------------------------------------
# Prometheus metrics (own HTTP server on :8001)
# --------------------------------------------------------------------------
from prometheus_client import Counter, Histogram, start_http_server

GATEWAY_REQUESTS_TOTAL = Counter(
    "gateway_requests_total",
    "Total /generate requests accepted by the gateway",
)
GATEWAY_PUBLISH_LATENCY = Histogram(
    "gateway_publish_latency",
    "Seconds spent publishing a request to Kafka",
    buckets=(0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5),
)
GATEWAY_REJECTED_TOTAL = Counter(
    "gateway_rejected_total",
    "Total /generate requests rejected by admission control (429)",
)

# Accepted-but-not-yet-completed request ids -> accept time. The
# sweeper below removes an id when its result row lands in sqlite, or
# when it expires (a safety valve so a request lost downstream —
# impossible since issue #7, but belt and braces — cannot leak
# admission capacity forever).
_inflight: dict[str, float] = {}
_draining = False  # issue #15: set at shutdown start; /generate -> 503
_inflight_lock = asyncio.Lock()


def _existing_result_ids_sync(ids: list[str]) -> set[str]:
    if not ids or not RESULTS_DB.exists():
        return set()
    found: set[str] = set()
    conn = sqlite3.connect(str(RESULTS_DB), timeout=5.0)
    try:
        conn.execute(RESULTS_SCHEMA)
        for i in range(0, len(ids), 500):
            chunk = ids[i : i + 500]
            marks = ",".join("?" for _ in chunk)
            rows = conn.execute(
                f"SELECT request_id FROM results WHERE request_id IN ({marks})",
                chunk,
            ).fetchall()
            found.update(r[0] for r in rows)
    finally:
        conn.close()
    return found


async def _inflight_sweeper() -> None:
    while True:
        await asyncio.sleep(2.0)
        try:
            async with _inflight_lock:
                ids = list(_inflight.keys())
            if not ids:
                continue
            done = await asyncio.to_thread(_existing_result_ids_sync, ids)
            now = time.time()
            async with _inflight_lock:
                for rid in ids:
                    if rid in done or (
                        now - _inflight.get(rid, now) > INFLIGHT_EXPIRY_S
                    ):
                        _inflight.pop(rid, None)
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001 - sweeping must never kill the app
            pass

_metrics_started = False


def _start_metrics_server() -> None:
    global _metrics_started
    if _metrics_started:
        return
    try:
        start_http_server(METRICS_PORT)
        _metrics_started = True
    except OSError:
        # Port already bound (e.g. uvicorn reloader): metrics are optional.
        _metrics_started = True


# --------------------------------------------------------------------------
# Kafka producer (aiokafka, async)
# --------------------------------------------------------------------------
producer = None  # AIOKafkaProducer, created in lifespan


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global producer, _draining
    from aiokafka import AIOKafkaProducer

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    _start_metrics_server()

    producer = AIOKafkaProducer(
        bootstrap_servers=KAFKA_BOOTSTRAP,
        value_serializer=lambda v: json.dumps(v).encode("utf-8"),
        acks="all",
    )
    await producer.start()
    sweeper = asyncio.create_task(_inflight_sweeper())
    try:
        yield
    finally:
        # Issue #15 graceful drain: refuse new work first, then stop
        # the producer (aiokafka flushes queued publishes on stop).
        _draining = True
        sweeper.cancel()
        await producer.stop()
        producer = None


app = FastAPI(title="LLMOps Gateway", version="1.0.0", lifespan=lifespan)

# FastAPI auto-instrumentation (best-effort, after app creation).
try:
    from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor

    FastAPIInstrumentor.instrument_app(app)
except Exception:  # noqa: BLE001
    pass


# --------------------------------------------------------------------------
# API models
# --------------------------------------------------------------------------
class GenerateRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=8000)
    max_tokens: Optional[int] = Field(default=None, ge=1, le=512)


class GenerateResponse(BaseModel):
    request_id: str
    status: str = "accepted"


# --------------------------------------------------------------------------
# Result lookup (sqlite, written by the consumer)
# --------------------------------------------------------------------------
def _fetch_result_sync(request_id: str) -> Optional[dict]:
    if not RESULTS_DB.exists():
        return None
    conn = sqlite3.connect(str(RESULTS_DB), timeout=5.0)
    try:
        conn.execute(RESULTS_SCHEMA)
        row = conn.execute(
            "SELECT request_id, status, output, latency_ms, batch_size,"
            " model_version, created_at FROM results WHERE request_id = ?",
            (request_id,),
        ).fetchone()
    finally:
        conn.close()
    if row is None:
        return None
    return {
        "request_id": row[0],
        "status": row[1],
        "output": row[2],
        "latency_ms": row[3],
        "batch_size": row[4],
        "model_version": row[5],
        "created_at": row[6],
    }


# --------------------------------------------------------------------------
# Routes
# --------------------------------------------------------------------------
@app.get("/health")
async def health() -> dict:
    return {
        "status": "ok",
        "kafka_bootstrap": KAFKA_BOOTSTRAP,
        "producer_connected": producer is not None,
        "inflight": len(_inflight),
        "max_inflight": MAX_INFLIGHT,
        "draining": _draining,
        "ts": time.time(),
    }


@app.post("/generate", response_model=GenerateResponse, status_code=202)
async def generate(req: GenerateRequest) -> GenerateResponse:
    # Issue #15: while draining for shutdown, refuse new work cleanly
    # instead of accepting requests the producer may never publish.
    if _draining:
        raise HTTPException(
            status_code=503,
            detail="gateway is draining for shutdown; retry shortly",
        )
    request_id = uuid.uuid4().hex
    # Admission control (issue #10): past the cap, fail fast with a
    # retryable 429 instead of accepting work whose completion time
    # nobody can bound.
    async with _inflight_lock:
        if len(_inflight) >= MAX_INFLIGHT:
            GATEWAY_REJECTED_TOTAL.inc()
            raise HTTPException(
                status_code=429,
                detail="too many requests in flight; retry later",
                headers={"Retry-After": RETRY_AFTER_S},
            )
        _inflight[request_id] = time.time()
    message = {
        "request_id": request_id,
        "prompt": req.prompt,
        "max_tokens": req.max_tokens or DEFAULT_MAX_TOKENS,
        "ts": time.time(),
    }
    # Propagate the W3C trace context in Kafka headers so the consumer
    # continues THIS trace: one end-to-end trace per request in Jaeger.
    headers = None
    try:
        from opentelemetry import propagate

        carrier: dict = {}
        propagate.inject(carrier)
        if carrier:
            headers = [(k, v.encode("utf-8")) for k, v in carrier.items()]
    except Exception:  # noqa: BLE001 - tracing must never break ingestion
        headers = None
    started = time.perf_counter()
    try:
        await producer.send_and_wait(REQUESTS_TOPIC, message, headers=headers)
    except Exception as exc:  # noqa: BLE001 - free the admission slot
        async with _inflight_lock:
            _inflight.pop(request_id, None)
        raise HTTPException(
            status_code=502, detail="failed to enqueue request"
        ) from exc
    GATEWAY_PUBLISH_LATENCY.observe(time.perf_counter() - started)
    GATEWAY_REQUESTS_TOTAL.inc()
    return GenerateResponse(request_id=request_id)


@app.post("/stream")
async def stream(req: GenerateRequest):
    """Streaming (SSE) path: proxies the consumer's direct stream
    service. Bypasses Kafka — interactive requests should not pay the
    queue-and-poll cost; the Kafka path remains the async/batch API."""
    import httpx
    from fastapi.responses import StreamingResponse

    payload = {
        "prompt": req.prompt,
        "max_tokens": req.max_tokens or DEFAULT_MAX_TOKENS,
    }

    async def relay():
        async with httpx.AsyncClient(trust_env=False, timeout=None) as client:
            async with client.stream("POST", CONSUMER_STREAM_URL, json=payload) as resp:
                async for chunk in resp.aiter_bytes():
                    yield chunk

    return StreamingResponse(relay(), media_type="text/event-stream")


@app.get("/result/{request_id}")
async def result(request_id: str) -> dict:
    row = await asyncio.to_thread(_fetch_result_sync, request_id)
    if row is None:
        return {"request_id": request_id, "status": "pending"}
    return row


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=GATEWAY_PORT)
