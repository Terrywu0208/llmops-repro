"""Kafka consumer + Ray/vLLM inference pool for the local LLMOps reproduction.

Phase-3 serving design (supersedes the phase-1/2 batch dispatcher):

- Ingestion stays decoupled by Kafka topic ``inference.requests`` and a
  bounded in-memory queue (256). Offsets are committed MANUALLY only
  after the request's result row is persisted (issue #7: the original
  design committed at enqueue time, so a crash between enqueue and
  processing lost accepted requests while claiming at-least-once).
  The pump thread owns the KafkaConsumer and commits per-partition
  contiguous watermarks fed by an OffsetTracker; duplicate suppression
  is by request_id primary key in sqlite (INSERT OR REPLACE), so the
  redeliveries this creates are harmless.
- Requests are dispatched INDIVIDUALLY to Ray actors running vLLM's
  AsyncLLM engine. vLLM's own iteration-level continuous batching then
  schedules concurrent requests: a short request no longer waits for a
  whole outer batch to finish (the phase-2 design batched requests in
  the dispatcher and every request paid the batch's full latency).
- Per-request performance split is measured from the engine's token
  stream: TTFT (dispatch -> first token), TPOT (seconds per output
  token after the first), queue wait, total latency, output tokens.
- A failed request (engine death, OOM kill) is requeued up to
  MAX_ATTEMPTS times; a dead actor is replaced automatically. Only
  after the final attempt is an error row written.
- OpenTelemetry trace context travels in the Kafka message headers
  (W3C traceparent, injected by the gateway), so one Jaeger trace spans
  gateway -> Kafka -> consumer -> generation.
- A direct streaming path (POST :8003/stream, SSE) bypasses Kafka for
  interactive use; tokens flow from the actor through a Ray Queue.
  The Kafka path remains the async/batch API. Hybrid by design.

Pool management / model lifecycle: data/desired_replicas.txt
(autoscaler), data/active_model.txt + data/reload_model.flag
(retraining promotion / rollback). Actors are warmed — engine built
plus a 1-token probe generation — before they join the serving pool
(issue #8), including on model reload, where the old pool keeps
serving until the warm replacements are ready.

Engine configuration is environment-driven for A/B testing:
LLMOPS_DTYPE (float32|bfloat16), LLMOPS_PREFIX_CACHING (0|1),
LLMOPS_MAX_MODEL_LEN (0 = model config, capped 512), LLMOPS_KV_MB,
LLMOPS_MAX_NUM_SEQS.

Metrics on :8002 (prometheus_client): inference_queue_depth,
inference_latency, inference_queue_wait, inference_generation_time,
inference_ttft, inference_tpot, inference_output_tokens_total,
inference_tokens_per_second, inference_actors, inference_inflight,
inference_retries_total, cpu_percent / memory_percent,
inference_drift_score.

Run:  python app/consumer.py
"""
from __future__ import annotations

import asyncio
import json
import os
import queue
import signal
import sqlite3
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Optional

import ray
from kafka import KafkaConsumer, KafkaProducer
from kafka.structs import OffsetAndMetadata, TopicPartition

# --------------------------------------------------------------------------
# Paths / config
# --------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DB = DATA_DIR / "results.db"
ACTIVE_MODEL_FILE = DATA_DIR / "active_model.txt"
RELOAD_FLAG_FILE = DATA_DIR / "reload_model.flag"
DESIRED_REPLICAS_FILE = DATA_DIR / "desired_replicas.txt"
DRIFT_SCORE_FILE = DATA_DIR / "drift_score.json"
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "tiny-gpt2"

KAFKA_BOOTSTRAP = os.environ.get("KAFKA_BOOTSTRAP", "[::1]:19092")
REQUESTS_TOPIC = os.environ.get("KAFKA_REQUESTS_TOPIC", "inference.requests")
RESULTS_TOPIC = os.environ.get("KAFKA_RESULTS_TOPIC", "inference.results")
CONSUMER_GROUP = os.environ.get("KAFKA_CONSUMER_GROUP", "llmops-inference")
METRICS_PORT = int(os.environ.get("CONSUMER_METRICS_PORT", "8002"))
STREAM_PORT = int(os.environ.get("CONSUMER_STREAM_PORT", "8003"))

QUEUE_MAXSIZE = 256
STREAM_PUT_TIMEOUT_S = float(os.environ.get("LLMOPS_STREAM_PUT_TIMEOUT_S", "5"))
MIN_ACTORS = 1
MAX_ACTORS = 2
MAX_INFLIGHT = 32           # admission control: max concurrent generations
MAX_ATTEMPTS = 3            # 1 initial try + up to 2 requeues
FILE_WATCH_INTERVAL_S = 1.0

ENGINE_CFG = {
    "dtype": os.environ.get("LLMOPS_DTYPE", "float32"),
    "prefix_caching": os.environ.get("LLMOPS_PREFIX_CACHING", "0") == "1",
    "max_model_len": int(os.environ.get("LLMOPS_MAX_MODEL_LEN", "0")),
    "kv_mb": int(os.environ.get("LLMOPS_KV_MB", "256")),
    "max_num_seqs": int(os.environ.get("LLMOPS_MAX_NUM_SEQS", "8")),
    "speculative": os.environ.get("LLMOPS_SPECULATIVE", ""),
    "debug_timing": os.environ.get("LLMOPS_STREAM_DEBUG") == "1",
}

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

FEATURES_SCHEMA = """
CREATE TABLE IF NOT EXISTS features (
    request_id TEXT PRIMARY KEY,
    prompt_len INTEGER,
    output_len INTEGER,
    latency_ms REAL,
    cpu_pct    REAL,
    ts         REAL,
    queue_wait_ms REAL,
    gen_ms        REAL,
    output_tokens INTEGER,
    ttft_ms       REAL,
    tpot_ms       REAL
)
"""

FEATURES_MIGRATIONS = (
    "ALTER TABLE features ADD COLUMN queue_wait_ms REAL",
    "ALTER TABLE features ADD COLUMN gen_ms REAL",
    "ALTER TABLE features ADD COLUMN output_tokens INTEGER",
    "ALTER TABLE features ADD COLUMN ttft_ms REAL",
    "ALTER TABLE features ADD COLUMN tpot_ms REAL",
)

# --------------------------------------------------------------------------
# OpenTelemetry (optional, best-effort)
# --------------------------------------------------------------------------
_tracer = None
try:
    try:
        from app.otel_setup import setup_telemetry
    except Exception:  # noqa: BLE001
        from otel_setup import setup_telemetry  # type: ignore[no-redef]
    setup_telemetry("consumer")
    from opentelemetry import propagate, trace

    _tracer = trace.get_tracer("llmops.consumer")
except Exception:  # noqa: BLE001
    propagate = None  # type: ignore[assignment]
    _tracer = None


class _NullSpan:
    def __enter__(self):
        return self

    def __exit__(self, *exc: Any) -> bool:
        return False

    def set_attribute(self, *_a: Any, **_k: Any) -> None:
        pass

    def end(self, *_a: Any, **_k: Any) -> None:
        pass


def _span(name: str, context: Any = None):
    if _tracer is None:
        return _NullSpan()
    try:
        return _tracer.start_as_current_span(name, context=context)
    except Exception:  # noqa: BLE001
        return _NullSpan()


def _start_span(name: str, context: Any = None):
    """Start a span NOW and return it (caller must .end() it later).
    Used for the generation span: started at dispatch time in the
    dispatcher thread, ended in _finish, so its duration actually
    covers queue->generation->result-write instead of being a stub
    created at completion time."""
    if _tracer is None:
        return _NullSpan()
    try:
        return _tracer.start_span(name, context=context)
    except Exception:  # noqa: BLE001
        return _NullSpan()


def _extract_context(headers: Optional[dict]) -> Any:
    """Rebuild the OTel context from Kafka header values (strings)."""
    if propagate is None or not headers:
        return None
    try:
        return propagate.extract(headers)
    except Exception:  # noqa: BLE001
        return None


# --------------------------------------------------------------------------
# Prometheus metrics (:8002)
# --------------------------------------------------------------------------
from prometheus_client import Counter, Gauge, Histogram, start_http_server

QUEUE_DEPTH = Gauge("inference_queue_depth", "Requests waiting in the in-memory queue")
BATCH_SIZE = Histogram(
    "inference_batch_size",
    "Legacy phase-2 dispatcher batch size (unused in phase 3)",
    buckets=(1, 2, 3, 4, 5, 6, 7, 8),
)
INFERENCE_LATENCY = Histogram(
    "inference_latency",
    "End-to-end seconds per request (enqueue -> result written)",
    buckets=(0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0),
)
QUEUE_WAIT = Histogram(
    "inference_queue_wait",
    "Seconds a request waited in the in-memory queue before dispatch",
    buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0),
)
GENERATION_TIME = Histogram(
    "inference_generation_time",
    "Seconds the vLLM engine spent generating the request",
    buckets=(0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0),
)
TTFT = Histogram(
    "inference_ttft",
    "Time to first token in seconds (dispatch -> first generated token)",
    buckets=(0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0),
)
TPOT = Histogram(
    "inference_tpot",
    "Seconds per output token after the first (decode pace)",
    buckets=(0.01, 0.025, 0.05, 0.1, 0.2, 0.4, 0.8),
)
OUTPUT_TOKENS = Counter(
    "inference_output_tokens_total",
    "Total generated output tokens (rate() = system tokens/sec)",
)
TOKENS_PER_SECOND = Histogram(
    "inference_tokens_per_second",
    "Per-request effective generation throughput (output tokens / generation seconds)",
    buckets=(1, 2, 5, 10, 20, 40, 80, 160, 320),
)
RETRIES = Counter(
    "inference_retries_total",
    "Requests requeued after a failed generation attempt",
)
ACTORS = Gauge("inference_actors", "Number of live Ray inference actors")
INFLIGHT = Gauge("inference_inflight", "Requests dispatched but not yet finished")
CPU_PERCENT = Gauge("cpu_percent", "Host CPU utilisation percent (psutil)")
MEMORY_PERCENT = Gauge("memory_percent", "Host memory utilisation percent (psutil)")
DRIFT_SCORE = Gauge("inference_drift_score", "Latest Evidently drift score (0..1)")

# --------------------------------------------------------------------------
# Ray inference actor (async; vLLM AsyncLLM, per-request generation)
# --------------------------------------------------------------------------


@ray.remote(max_concurrency=64)
class InferenceActor:
    """One vLLM AsyncLLM engine. Concurrent generate_one calls are
    scheduled by vLLM's iteration-level continuous batching."""

    def __init__(self, model_path: str, engine_cfg: dict) -> None:
        self._model_path = model_path
        self._cfg = engine_cfg
        self._llm = None
        self._tokenizer = None
        self._engine_lock = asyncio.Lock()

    def _model_max_len(self) -> int:
        if self._cfg.get("max_model_len"):
            return int(self._cfg["max_model_len"])
        max_len = 512
        try:
            cfg = json.loads(
                (Path(self._model_path) / "config.json").read_text(encoding="utf-8")
            )
            positions = (
                cfg.get("n_positions")
                or cfg.get("max_position_embeddings")
                or cfg.get("max_seq_len")
            )
            if positions:
                max_len = min(512, int(positions))
        except Exception:  # noqa: BLE001
            pass
        return max_len

    async def _ensure_engine(self) -> None:
        if self._llm is not None:
            return
        async with self._engine_lock:
            if self._llm is not None:
                return
            os.environ.setdefault("VLLM_TARGET_DEVICE", "cpu")
            # AsyncLLM.from_engine_args reads async-only fields (e.g.
            # enable_log_requests) that exist on AsyncEngineArgs, not
            # on the plain EngineArgs used by the offline LLM class.
            from vllm.engine.arg_utils import AsyncEngineArgs
            from vllm.v1.engine.async_llm import AsyncLLM

            extra: dict = {}
            if self._cfg.get("speculative") == "ngram":
                # Phase-4 station 15: ngram (prompt-lookup) speculative
                # decoding — drafts come from n-gram matches in the
                # prompt/output, so no draft model is needed. Needs
                # the numba package at engine start.
                extra["speculative_config"] = {
                    "method": "ngram",
                    "num_speculative_tokens": 5,
                    "prompt_lookup_max": 4,
                    "prompt_lookup_min": 2,
                }
            args = AsyncEngineArgs(
                model=self._model_path,
                enforce_eager=True,
                max_model_len=self._model_max_len(),
                max_num_seqs=int(self._cfg.get("max_num_seqs", 8)),
                dtype=self._cfg.get("dtype", "float32"),
                kv_cache_memory_bytes=int(self._cfg.get("kv_mb", 256)) * 1024 * 1024,
                enable_prefix_caching=bool(self._cfg.get("prefix_caching", False)),
                **extra,
            )
            # Retry: vLLM 0.33's EngineCore handshake can fail
            # spuriously under host contention (10 s READY window).
            last_exc: Exception | None = None
            for attempt in range(3):
                try:
                    self._llm = AsyncLLM.from_engine_args(args)
                    break
                except Exception as exc:  # noqa: BLE001
                    last_exc = exc
                    print(
                        f"[actor] engine start attempt {attempt + 1} failed: "
                        f"{type(exc).__name__}: {exc}; retrying",
                        flush=True,
                    )
                    await asyncio.sleep(5)
            else:
                raise RuntimeError(f"engine failed to start: {last_exc}")
            try:
                from transformers import AutoTokenizer

                self._tokenizer = AutoTokenizer.from_pretrained(self._model_path)
            except Exception:  # noqa: BLE001
                self._tokenizer = None

    def _format_prompt(self, prompt: str) -> str:
        tok = self._tokenizer
        if tok is None or not getattr(tok, "chat_template", None):
            return prompt
        try:
            return tok.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )
        except Exception:  # noqa: BLE001
            return prompt

    async def warmup(self) -> dict:
        """Build the engine and serve a 1-token generation (issue #8).

        Until this returns, the actor is not part of the serving pool,
        so no user request ever pays the engine build. The build cost
        is paid once, at pool-management time, and reported so the
        startup log shows where the time went.
        """
        started = time.perf_counter()
        await self._ensure_engine()
        out = await self.generate_one(
            "warmup-" + uuid.uuid4().hex[:8], "Hello", 1, None
        )
        return {
            "warmup_seconds": round(time.perf_counter() - started, 1),
            "probe_output_tokens": out.get("output_tokens", 0),
        }

    async def abort_generate(self, request_id: str) -> bool:
        """Abort an in-flight generation (issue #9).

        Called by the stream server when the client disconnects: the
        engine stops at the next step instead of generating to
        max_tokens for a reader that no longer exists.
        """
        if self._llm is None:
            return False
        try:
            result = self._llm.abort(request_id)
            if asyncio.iscoroutine(result):
                await result
            return True
        except Exception:  # noqa: BLE001
            return False

    async def generate_one(
        self,
        request_id: str,
        prompt: str,
        max_tokens: int = 128,
        token_queue: Any = None,
    ) -> dict:
        """Generate for one request, streaming token deltas to
        token_queue (a ray.util.queue.Queue) when given. Returns the
        full text plus the perf split (ttft / tpot / gen seconds)."""
        await self._ensure_engine()
        from vllm import SamplingParams
        from vllm.sampling_params import RequestOutputKind

        params = SamplingParams(max_tokens=int(max_tokens), temperature=0.0)
        # DELTA outputs: each yield carries only the new tokens/text
        # (the default CUMULATIVE mode re-sends the whole text and the
        # v1 output processor merges yields under backpressure).
        params.output_kind = RequestOutputKind.DELTA
        formatted = self._format_prompt(prompt)
        started = time.perf_counter()
        first_token_at: float | None = None
        last_token_at: float | None = None
        n_tokens = 0
        text = ""
        # Issue #2 instrumentation: per-delta production timestamps
        # (ms since generation start), recorded before the queue put so
        # the stream probe can separate engine cadence from delivery
        # cadence hop by hop.
        delta_ts_ms: list[float] = []
        consumer_gone = False
        async for out in self._llm.generate(formatted, params, request_id):
            if not out.outputs:
                continue
            delta = out.outputs[0].text
            n_tokens += len(out.outputs[0].token_ids)
            now = time.perf_counter()
            if delta:
                if first_token_at is None:
                    first_token_at = now
                last_token_at = now
                if token_queue is not None:
                    delta_ts_ms.append(round((now - started) * 1000.0, 1))
            text += delta
            if token_queue is not None and delta:
                try:
                    # put_async: the sync put() blocks this actor's
                    # event loop on a Ray RPC and makes the token
                    # stream arrive in bursts. The wait_for bounds the
                    # damage when the consumer side vanishes (issue
                    # #9): a put into a queue whose actor was shut
                    # down on disconnect can otherwise hang forever,
                    # leaking this coroutine and the engine request.
                    await asyncio.wait_for(
                        token_queue.put_async(delta),
                        timeout=STREAM_PUT_TIMEOUT_S,
                    )
                except Exception:  # noqa: BLE001
                    consumer_gone = True
                    break
        if consumer_gone:
            try:
                await self._llm.abort(request_id)
            except Exception:  # noqa: BLE001
                pass
        finished = time.perf_counter()
        gen_s = finished - started
        if self._cfg.get("debug_timing"):
            # Issue #9 evidence: makes orphaned generations visible —
            # a stream whose client disconnected still completes here,
            # and this line shows how much work it did and for how long.
            print(
                f"[actor] generate_one {request_id} finished: "
                f"{n_tokens} tokens in {gen_s:.1f}s",
                flush=True,
            )
        ttft_s = (first_token_at - started) if first_token_at else gen_s
        if n_tokens > 1 and first_token_at and last_token_at:
            tpot_s = (last_token_at - first_token_at) / (n_tokens - 1)
        else:
            tpot_s = 0.0
        if token_queue is not None and not consumer_gone:
            try:
                await asyncio.wait_for(
                    token_queue.put_async(None),  # end-of-stream sentinel
                    timeout=STREAM_PUT_TIMEOUT_S,
                )
            except Exception:  # noqa: BLE001
                pass
        return {
            "text": text,
            "output_tokens": n_tokens,
            "gen_seconds": gen_s,
            "ttft_seconds": ttft_s,
            "tpot_seconds": tpot_s,
            "delta_ts_ms": delta_ts_ms,
            "stopped_early": consumer_gone,
        }

    def model_path(self) -> str:
        return self._model_path


# --------------------------------------------------------------------------
# Pool management
# --------------------------------------------------------------------------
_pool_lock = threading.Lock()
_pool: list = []
_pool_model_path = ""
_rr_index = 0


def current_model_path() -> str:
    try:
        text = ACTIVE_MODEL_FILE.read_text(encoding="utf-8").strip()
    except OSError:
        text = ""
    if not text:
        return str(DEFAULT_MODEL_PATH)
    path = Path(text)
    return str(path if path.is_absolute() else PROJECT_ROOT / path)


def model_version_of(model_path: str) -> str:
    return Path(model_path).name or "unknown"


def _new_actor():
    return InferenceActor.remote(_pool_model_path, ENGINE_CFG)


# Issue #8: an actor joins the serving pool only after its engine is
# built and it has answered a 1-token warmup generation. Warmup runs
# OUTSIDE _pool_lock so the existing pool keeps serving during a
# scale-up or a model reload; only the final list swap takes the lock.
ENGINE_WARMUP_TIMEOUT_S = float(os.environ.get("LLMOPS_WARMUP_TIMEOUT_S", "600"))


def _spawn_warm_actor():
    actor = _new_actor()
    try:
        info = ray.get(actor.warmup.remote(), timeout=ENGINE_WARMUP_TIMEOUT_S)
        print(
            f"[consumer] actor warmed in {info.get('warmup_seconds')}s "
            f"(probe tokens: {info.get('probe_output_tokens')})",
            flush=True,
        )
    except Exception as exc:  # noqa: BLE001 - degrade to the old lazy build
        print(
            f"[consumer] actor warmup failed ({type(exc).__name__}); "
            "actor joins cold and builds on first use",
            flush=True,
        )
    return actor


def scale_pool(n: int) -> int:
    global _pool_model_path
    n = max(MIN_ACTORS, min(MAX_ACTORS, int(n)))
    model_path = current_model_path()
    with _pool_lock:
        if not _pool:
            _pool_model_path = model_path
        victims = []
        while len(_pool) > n:
            victims.append(_pool.pop())
        need = n - len(_pool)
    for actor in victims:
        try:
            ray.kill(actor)
        except Exception:  # noqa: BLE001
            pass
    if need > 0:
        fresh = [_spawn_warm_actor() for _ in range(need)]
        with _pool_lock:
            for actor in fresh:
                if len(_pool) < n:
                    _pool.append(actor)
                else:  # a concurrent scale beat us to it
                    try:
                        ray.kill(actor)
                    except Exception:  # noqa: BLE001
                        pass
    with _pool_lock:
        ACTORS.set(len(_pool))
        return len(_pool)


def rebuild_pool() -> int:
    global _pool, _pool_model_path
    with _pool_lock:
        size = max(MIN_ACTORS, len(_pool))
        _pool_model_path = current_model_path()
    # Warm the replacements first; the old pool keeps serving until
    # the swap, so a model reload no longer opens a cold-start window.
    fresh = [_spawn_warm_actor() for _ in range(size)]
    with _pool_lock:
        old, _pool = _pool, fresh
        ACTORS.set(len(_pool))
    for actor in old:
        try:
            ray.kill(actor)
        except Exception:  # noqa: BLE001
            pass
    return len(fresh)


def pick_actor():
    global _rr_index
    with _pool_lock:
        if not _pool:
            return None
        actor = _pool[_rr_index % len(_pool)]
        _rr_index += 1
        return actor


def replace_actor(dead) -> None:
    with _pool_lock:
        if dead not in _pool:
            return
        replacement = _new_actor()
        _pool[_pool.index(dead)] = replacement
        ACTORS.set(len(_pool))
    try:
        ray.kill(dead)
    except Exception:  # noqa: BLE001
        pass
    # Warm the replacement in the background (issue #8): the dispatcher
    # must not block here, and a request routed to the replacement
    # meanwhile simply shares the same single engine build via the
    # actor's engine lock instead of triggering a second one.
    def _warm() -> None:
        try:
            info = ray.get(
                replacement.warmup.remote(), timeout=ENGINE_WARMUP_TIMEOUT_S)
            print(
                f"[consumer] replacement actor warmed in "
                f"{info.get('warmup_seconds')}s",
                flush=True,
            )
        except Exception:  # noqa: BLE001
            pass

    threading.Thread(target=_warm, name="actor-warmup", daemon=True).start()
    print("[consumer] replaced dead-engine actor", flush=True)


# --------------------------------------------------------------------------
# Result persistence
# --------------------------------------------------------------------------
_db_lock = threading.Lock()


def _apply_migrations(conn: sqlite3.Connection) -> None:
    conn.execute(FEATURES_SCHEMA)
    for migration in FEATURES_MIGRATIONS:
        try:
            conn.execute(migration)
        except sqlite3.OperationalError:
            pass


def write_result(row: dict) -> None:
    with _db_lock:
        conn = sqlite3.connect(str(RESULTS_DB), timeout=10.0)
        try:
            conn.execute(RESULTS_SCHEMA)
            conn.execute(
                "INSERT OR REPLACE INTO results (request_id, status, output,"
                " latency_ms, batch_size, model_version, created_at)"
                " VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    row["request_id"],
                    row["status"],
                    row["output"],
                    row["latency_ms"],
                    row["batch_size"],
                    row["model_version"],
                    row["created_at"],
                ),
            )
            if "prompt_len" in row:
                _apply_migrations(conn)
                conn.execute(
                    "INSERT OR REPLACE INTO features (request_id, prompt_len,"
                    " output_len, latency_ms, cpu_pct, ts, queue_wait_ms,"
                    " gen_ms, output_tokens, ttft_ms, tpot_ms)"
                    " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        row["request_id"],
                        row.get("prompt_len", 0),
                        row.get("output_len", 0),
                        row["latency_ms"],
                        row.get("cpu_pct", 0.0),
                        row["created_at"],
                        row.get("queue_wait_ms"),
                        row.get("gen_ms"),
                        row.get("output_tokens"),
                        row.get("ttft_ms"),
                        row.get("tpot_ms"),
                    ),
                )
            conn.commit()
        finally:
            conn.close()


# --------------------------------------------------------------------------
# Consumer service
# --------------------------------------------------------------------------
class OffsetTracker:
    """Per-partition completion tracking for commit-after-persist
    (issue #7).

    The pump registers every consumed offset; the dispatcher marks an
    offset done only when the request's result row has been persisted
    (a terminal state — retries do not count). The pump commits, per
    partition, watermark + 1, where the watermark is the highest
    offset such that it and every lower offset are done. Out-of-order
    completion across concurrent actors is expected and handled by
    keeping the done set until the watermark passes an offset.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._done: dict = {}        # tp -> set[int] of completed offsets
        self._watermark: dict = {}   # tp -> highest contiguous done offset
        self._committed_next: dict = {}  # tp -> next offset last committed

    def register(self, tp: TopicPartition, offset: int) -> None:
        with self._lock:
            if tp not in self._watermark:
                self._watermark[tp] = offset - 1
                self._committed_next[tp] = offset
                self._done[tp] = set()

    def mark_done(self, tp: TopicPartition, offset: int) -> None:
        with self._lock:
            if tp not in self._done:
                return
            self._done[tp].add(offset)
            watermark = self._watermark[tp]
            while watermark + 1 in self._done[tp]:
                watermark += 1
                self._done[tp].discard(watermark)
            self._watermark[tp] = watermark

    def committable(self) -> dict:
        """tp -> next offset to commit, only where the watermark moved."""
        with self._lock:
            out = {}
            for tp, watermark in self._watermark.items():
                nxt = watermark + 1
                if nxt > self._committed_next[tp]:
                    out[tp] = nxt
            return out

    def mark_committed(self, tp: TopicPartition, next_offset: int) -> None:
        with self._lock:
            self._committed_next[tp] = next_offset


class InferenceService:
    def __init__(self) -> None:
        self.work_queue: "queue.Queue[dict]" = queue.Queue(maxsize=QUEUE_MAXSIZE)
        self.stop_event = threading.Event()
        self.producer: Optional[KafkaProducer] = None
        self.offset_tracker = OffsetTracker()

    # -- ingestion: Kafka -> bounded queue, manual offset commit --------
    def kafka_pump(self) -> None:
        consumer = KafkaConsumer(
            REQUESTS_TOPIC,
            bootstrap_servers=KAFKA_BOOTSTRAP,
            group_id=CONSUMER_GROUP,
            value_deserializer=lambda b: json.loads(b.decode("utf-8")),
            auto_offset_reset="latest",
            enable_auto_commit=False,
        )
        try:
            while not self.stop_event.is_set():
                polled = consumer.poll(timeout_ms=1000)
                for _tp, messages in polled.items():
                    for message in messages:
                        if self.stop_event.is_set():
                            break
                        tp = TopicPartition(message.topic, message.partition)
                        self.offset_tracker.register(tp, message.offset)
                        item = message.value
                        if not isinstance(item, dict) or "request_id" not in item:
                            # Malformed: nothing to process, so it is
                            # complete by definition (as before, it is
                            # skipped — now via the tracker).
                            self.offset_tracker.mark_done(tp, message.offset)
                            continue
                        item.setdefault("enqueued_at", time.time())
                        item["_kafka_tp"] = tp
                        item["_kafka_offset"] = message.offset
                        headers = {}
                        for key, value in (message.headers or []):
                            try:
                                headers[key] = value.decode("utf-8")
                            except Exception:  # noqa: BLE001
                                pass
                        if headers:
                            item["_trace_headers"] = headers
                        # Backpressure: block until queued. NO commit
                        # here (issue #7): the offset is committed by
                        # the commit pass below once the dispatcher has
                        # persisted this request's result.
                        while not self.stop_event.is_set():
                            try:
                                self.work_queue.put(item, timeout=5.0)
                                break
                            except queue.Full:
                                continue
                        QUEUE_DEPTH.set(self.work_queue.qsize())
                # Commit pass: this thread owns the KafkaConsumer, so
                # all commits happen here, driven by the tracker's
                # per-partition contiguous watermarks.
                for tp, next_offset in self.offset_tracker.committable().items():
                    try:
                        consumer.commit(
                            {tp: OffsetAndMetadata(next_offset, None)})
                        self.offset_tracker.mark_committed(tp, next_offset)
                    except Exception:  # noqa: BLE001 - retry next pass
                        pass
        finally:
            consumer.close()

    # -- dispatch: per-request -> Ray actor; finisher handles results ---
    def dispatcher(self) -> None:
        inflight: dict = {}  # ObjectRef -> (item, actor, dispatch_ts)
        while not self.stop_event.is_set():
            # Admit new work while there is capacity.
            while len(inflight) < MAX_INFLIGHT:
                try:
                    item = self.work_queue.get_nowait()
                except queue.Empty:
                    break
                actor = pick_actor()
                if actor is None:
                    try:
                        self.work_queue.put_nowait(item)
                    except queue.Full:
                        pass
                    break
                item["_span"] = _start_span(
                    "inference.generate",
                    _extract_context(item.get("_trace_headers")),
                )
                ref = actor.generate_one.remote(
                    item["request_id"],
                    str(item.get("prompt", "")),
                    int(item.get("max_tokens") or 128),
                    None,
                )
                inflight[ref] = (item, actor, time.time())
                self.work_queue.task_done()
            QUEUE_DEPTH.set(self.work_queue.qsize())
            INFLIGHT.set(len(inflight))
            if not inflight:
                self.stop_event.wait(0.05)
                continue
            done, _ = ray.wait(list(inflight.keys()), num_returns=1, timeout=0.1)
            for ref in done:
                item, actor, dispatch_ts = inflight.pop(ref)
                self._finish(item, actor, dispatch_ts, ref)
            INFLIGHT.set(len(inflight))

    def _finish(self, item: dict, actor: Any, dispatch_ts: float, ref: Any) -> None:
        now = time.time()
        enqueued_at = float(item.get("enqueued_at", now))
        queue_wait_s = max(0.0, dispatch_ts - enqueued_at)
        version = model_version_of(current_model_path())
        span = item.pop("_span", None) or _NullSpan()
        try:
            out = ray.get(ref)
            status = "completed"
            error_name = ""
        except Exception as exc:  # noqa: BLE001 - record or retry, don't die
            out = {"text": "", "output_tokens": 0, "gen_seconds": 0.0,
                   "ttft_seconds": 0.0, "tpot_seconds": 0.0}
            status = f"error:{type(exc).__name__}"
            error_name = type(exc).__name__ + " " + str(exc)
        if status != "completed":
            attempts = int(item.get("_attempts", 0)) + 1
            if "EngineDead" in error_name or "ActorDied" in error_name \
                    or "OutOfMemoryError" in error_name:
                replace_actor(actor)
            if attempts < MAX_ATTEMPTS:
                item["_attempts"] = attempts
                item["enqueued_at"] = time.time()
                RETRIES.inc()
                try:
                    self.work_queue.put_nowait(item)
                    print(
                        f"[consumer] requeued {item['request_id']} "
                        f"(attempt {attempts + 1}) after {status}",
                        flush=True,
                    )
                    span.set_attribute("status", status)
                    span.set_attribute("retry_attempt", attempts)
                    span.end()
                    return
                except queue.Full:
                    pass  # fall through and record the error
        latency_s = now - enqueued_at
        gen_s = float(out.get("gen_seconds", 0.0))
        ttft_s = float(out.get("ttft_seconds", 0.0))
        tpot_s = float(out.get("tpot_seconds", 0.0))
        n_tokens = int(out.get("output_tokens", 0))
        span.set_attribute("model_version", version)
        span.set_attribute("status", status)
        span.set_attribute("output_tokens", n_tokens)
        span.set_attribute("ttft_ms", round(ttft_s * 1000.0, 1))
        span.set_attribute("queue_wait_ms", round(queue_wait_s * 1000.0, 1))
        INFERENCE_LATENCY.observe(latency_s)
        QUEUE_WAIT.observe(queue_wait_s)
        if gen_s > 0:
            GENERATION_TIME.observe(gen_s)
        if ttft_s > 0:
            TTFT.observe(ttft_s)
        if tpot_s > 0:
            TPOT.observe(tpot_s)
        if n_tokens > 0:
            OUTPUT_TOKENS.inc(n_tokens)
            if gen_s > 0:
                TOKENS_PER_SECOND.observe(n_tokens / gen_s)
        try:
            import psutil as _psutil

            cpu_pct = float(_psutil.cpu_percent(interval=None))
        except Exception:  # noqa: BLE001
            cpu_pct = 0.0
        row = {
            "request_id": item["request_id"],
            "status": status,
            "output": out.get("text", ""),
            "latency_ms": round(latency_s * 1000.0, 3),
            "batch_size": 1,
            "model_version": version,
            "created_at": now,
            "prompt_len": len(str(item.get("prompt", ""))),
            "output_len": len(out.get("text", "") or ""),
            "cpu_pct": cpu_pct,
            "queue_wait_ms": round(queue_wait_s * 1000.0, 3),
            "gen_ms": round(gen_s * 1000.0, 3),
            "output_tokens": n_tokens,
            "ttft_ms": round(ttft_s * 1000.0, 3),
            "tpot_ms": round(tpot_s * 1000.0, 3),
        }
        write_result(row)
        self._publish_result(row)
        # Issue #7: the result is now persisted, so this request's
        # Kafka offset may be committed (the pump's commit pass picks
        # it up via the tracker). Retried requests never reach this
        # point — only terminal rows mark completion.
        kafka_tp = item.get("_kafka_tp")
        kafka_offset = item.get("_kafka_offset")
        if kafka_tp is not None and kafka_offset is not None:
            self.offset_tracker.mark_done(kafka_tp, int(kafka_offset))
        try:
            span.end()
        except Exception:  # noqa: BLE001
            pass

    def _publish_result(self, row: dict) -> None:
        if self.producer is None:
            return
        try:
            self.producer.send(RESULTS_TOPIC, row)
        except Exception:  # noqa: BLE001
            pass

    # -- direct streaming service (:8003, SSE; bypasses Kafka) ----------
    def start_stream_server(self) -> None:
        try:
            import asyncio

            import uvicorn
            from fastapi import Body, FastAPI
            from fastapi.responses import StreamingResponse
            from ray.util.queue import Queue as RayQueue
        except Exception as exc:  # noqa: BLE001
            print(f"[consumer] stream server unavailable: {exc}", flush=True)
            return

        stream_app = FastAPI(title="LLMOps Stream", version="1.0.0")

        # Issue #2 fix: pre-created, pre-warmed Ray Queue pool.
        # A fresh ray.util.queue.Queue spawns a new queue actor per
        # request, and its first put_async blocks ~0.8s on this host
        # (measured 800-865 ms; up to several seconds under engine
        # load) while the actor process starts. That block landed on
        # the FIRST token: the actor's generation loop stalled, vLLM
        # aggregated the backlog, and the client saw a long silence
        # followed by a burst. Queues are therefore created and
        # warmed (one put/get round trip) once at startup and leased
        # per request; see evidence/issue2_stream_cadence.json.
        queue_pool: "queue.Queue[Any]" = queue.Queue()

        def _make_warm_queue() -> Any:
            warm = RayQueue(maxsize=4096)
            warm.put({"__warmup__": True})
            warm.get()
            return warm

        pool_size = int(os.environ.get("LLMOPS_STREAM_QUEUE_POOL", "4"))
        for _ in range(max(0, pool_size)):
            try:
                queue_pool.put(_make_warm_queue())
            except Exception as exc:  # noqa: BLE001
                print(f"[consumer] stream queue warm-up failed: {exc}",
                      flush=True)
                break
        print(f"[consumer] stream queue pool ready: "
              f"{queue_pool.qsize()} warm queue(s)", flush=True)

        @stream_app.post("/stream")
        async def stream(payload: dict = Body(...)):
            # NOTE: a plain dict body on purpose — a function-local
            # pydantic model cannot be resolved by FastAPI under
            # `from __future__ import annotations` and silently
            # degrades to a query parameter.
            prompt_text = str(payload.get("prompt", "")).strip()
            if not prompt_text:
                return {"error": "prompt is required"}
            max_toks = max(1, min(512, int(payload.get("max_tokens") or 128)))
            actor = pick_actor()
            if actor is None:
                return {"error": "no actors available"}
            # Lease a pre-warmed queue (issue #2). If the pool is
            # exhausted, fall back to a fresh queue but warm it BEFORE
            # dispatching generation, so the queue-actor cold start is
            # paid up front instead of landing on the first token.
            pooled = True
            try:
                token_queue = queue_pool.get_nowait()
            except queue.Empty:
                pooled = False
                token_queue = RayQueue(maxsize=4096)
                await token_queue.put_async({"__warmup__": True})
                await token_queue.get_async()
            request_id = "stream-" + uuid.uuid4().hex
            started = time.time()
            ref = actor.generate_one.remote(
                request_id, prompt_text, max_toks, token_queue
            )

            stream_completed = [False]

            async def _event_source_body():
                first_at: float | None = None
                # Issue #2 instrumentation: when each delta became
                # available to this relay (ms since relay start). The
                # gaps of this series vs the actor's delta_ts_ms gaps
                # show whether merging happens in the Ray queue hop or
                # further downstream (HTTP / client side).
                relay_t0 = time.perf_counter()
                relay_ts_ms: list[float] = []
                while True:
                    delta = await token_queue.get_async()
                    if delta is None:
                        break
                    relay_ts_ms.append(
                        round((time.perf_counter() - relay_t0) * 1000.0, 1)
                    )
                    if first_at is None:
                        first_at = time.time()
                    yield f"data: {json.dumps({'token': delta})}\n\n"
                try:
                    stats = ray.get(ref)
                except Exception as exc:  # noqa: BLE001
                    stats = {"error": type(exc).__name__}
                stream_completed[0] = True
                payload = {"done": True, "stats": stats}
                if os.environ.get("LLMOPS_STREAM_DEBUG") == "1":
                    payload["timing"] = {
                        "actor_delta_ts_ms": stats.get("delta_ts_ms"),
                        "consumer_relay_ts_ms": relay_ts_ms,
                    }
                yield f"data: {json.dumps(payload)}\n\n"
                # Persist for observability parity with the Kafka path.
                try:
                    now = time.time()
                    write_result({
                        "request_id": request_id,
                        "status": "completed" if "error" not in stats else "error:stream",
                        "output": stats.get("text", ""),
                        "latency_ms": round((now - started) * 1000.0, 3),
                        "batch_size": 1,
                        "model_version": model_version_of(current_model_path()),
                        "created_at": now,
                        "prompt_len": len(prompt_text),
                        "output_len": len(stats.get("text", "") or ""),
                        "cpu_pct": 0.0,
                        "queue_wait_ms": 0.0,
                        "gen_ms": round(float(stats.get("gen_seconds", 0.0)) * 1000.0, 3),
                        "output_tokens": int(stats.get("output_tokens", 0)),
                        "ttft_ms": round(float(stats.get("ttft_seconds", 0.0)) * 1000.0, 3),
                        "tpot_ms": round(float(stats.get("tpot_seconds", 0.0)) * 1000.0, 3),
                    })
                except Exception:  # noqa: BLE001
                    pass

            async def event_source():
                try:
                    async for chunk in _event_source_body():
                        yield chunk
                finally:
                    if not stream_completed[0]:
                        # Client went away mid-stream (issue #9): stop
                        # the generation instead of letting it run to
                        # max_tokens for nobody, and watch it stop so
                        # the saving lands in the log. The actor also
                        # protects itself: its queue puts are bounded
                        # by STREAM_PUT_TIMEOUT_S, so retiring the
                        # queue below cannot hang it.
                        try:
                            actor.abort_generate.remote(request_id)
                        except Exception:  # noqa: BLE001
                            pass

                        def _observe_stop(ref=ref, rid=request_id) -> None:
                            try:
                                stats = ray.get(ref)
                                print(
                                    f"[consumer] stream {rid} stopped "
                                    f"after client disconnect: "
                                    f"{stats.get('output_tokens')} tokens, "
                                    f"gen {float(stats.get('gen_seconds', 0.0)):.1f}s",
                                    flush=True,
                                )
                            except Exception as exc:  # noqa: BLE001
                                print(
                                    f"[consumer] stream {rid} stopped "
                                    f"after client disconnect: "
                                    f"{type(exc).__name__}",
                                    flush=True,
                                )

                        threading.Thread(
                            target=_observe_stop,
                            name="stream-abort-observer",
                            daemon=True,
                        ).start()
                    if pooled and stream_completed[0]:
                        # Generation finished and the end-of-stream
                        # sentinel was consumed; drain any stragglers
                        # and return the queue to the pool for reuse.
                        try:
                            while True:
                                await asyncio.wait_for(
                                    token_queue.get_async(), timeout=0.05
                                )
                        except Exception:  # noqa: BLE001
                            pass
                        queue_pool.put(token_queue)
                    elif pooled:
                        # Stream aborted mid-generation: the actor may
                        # still write to this queue, so retire it
                        # instead of leasing it to another request.
                        try:
                            token_queue.shutdown()
                        except Exception:  # noqa: BLE001
                            pass

            return StreamingResponse(event_source(), media_type="text/event-stream")

        config = uvicorn.Config(stream_app, host="127.0.0.1", port=STREAM_PORT,
                                log_level="warning")
        server = uvicorn.Server(config)
        thread = threading.Thread(target=server.run, name="stream-server", daemon=True)
        thread.start()
        print(f"[consumer] stream server on :{STREAM_PORT}", flush=True)

    # -- file watchers ----------------------------------------------------
    def file_watcher(self) -> None:
        last_desired: Optional[int] = None
        while not self.stop_event.is_set():
            try:
                desired = int(DESIRED_REPLICAS_FILE.read_text(encoding="utf-8").strip())
            except (OSError, ValueError):
                desired = None
            if desired is not None and desired != last_desired:
                last_desired = desired
                size = scale_pool(desired)
                print(f"[consumer] pool scaled to {size} actor(s)", flush=True)
            if RELOAD_FLAG_FILE.exists():
                size = rebuild_pool()
                try:
                    RELOAD_FLAG_FILE.unlink()
                except OSError:
                    pass
                print(
                    f"[consumer] model reloaded: {current_model_path()} "
                    f"({size} actor(s))",
                    flush=True,
                )
            self.stop_event.wait(FILE_WATCH_INTERVAL_S)

    # -- telemetry / drift loops ------------------------------------------
    def telemetry_loop(self) -> None:
        try:
            import psutil
        except Exception:  # noqa: BLE001
            return
        while not self.stop_event.is_set():
            CPU_PERCENT.set(psutil.cpu_percent(interval=None))
            MEMORY_PERCENT.set(psutil.virtual_memory().percent)
            self.stop_event.wait(2.0)

    def drift_loop(self) -> None:
        while not self.stop_event.is_set():
            try:
                payload = json.loads(DRIFT_SCORE_FILE.read_text(encoding="utf-8"))
                score = payload.get(
                    "drift_share",
                    payload.get("drift_score", payload.get("score")),
                )
                if score is not None:
                    DRIFT_SCORE.set(float(score))
            except (OSError, ValueError, TypeError):
                pass
            self.stop_event.wait(5.0)

    # -- lifecycle ---------------------------------------------------------
    def run(self) -> None:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(RESULTS_DB))
        try:
            conn.execute(RESULTS_SCHEMA)
            _apply_migrations(conn)
            conn.commit()
        finally:
            conn.close()

        start_http_server(METRICS_PORT)
        try:
            import ray._private.services as _ray_services

            _ray_services.get_node_ip_address = lambda address=None: "::1"
        except Exception:
            pass
        ray.init(address=os.environ.get("RAY_ADDRESS", "127.0.0.1:26379"),
                 ignore_reinit_error=True)
        scale_pool(1)
        print(
            f"[consumer] ready: model={current_model_path()} "
            f"kafka={KAFKA_BOOTSTRAP} metrics=:{METRICS_PORT} "
            f"engine_cfg={ENGINE_CFG}",
            flush=True,
        )

        self.producer = KafkaProducer(
            bootstrap_servers=KAFKA_BOOTSTRAP,
            value_serializer=lambda v: json.dumps(v).encode("utf-8"),
        )
        self.start_stream_server()

        threads = [
            threading.Thread(target=self.kafka_pump, name="kafka-pump", daemon=True),
            threading.Thread(target=self.dispatcher, name="dispatcher", daemon=True),
            threading.Thread(target=self.file_watcher, name="file-watcher", daemon=True),
            threading.Thread(target=self.telemetry_loop, name="telemetry", daemon=True),
            threading.Thread(target=self.drift_loop, name="drift", daemon=True),
        ]
        for thread in threads:
            thread.start()
        try:
            while not self.stop_event.is_set():
                self.stop_event.wait(0.5)
        finally:
            self.shutdown()

    def shutdown(self) -> None:
        self.stop_event.set()
        if self.producer is not None:
            try:
                self.producer.flush(timeout=5)
                self.producer.close(timeout=5)
            except Exception:  # noqa: BLE001
                pass
        try:
            ray.shutdown()
        except Exception:  # noqa: BLE001
            pass
        print("[consumer] shutdown complete", flush=True)


def main() -> None:
    service = InferenceService()

    def _handle_signal(signum, _frame):  # noqa: ANN001
        print(f"[consumer] received signal {signum}, shutting down", flush=True)
        service.stop_event.set()

    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)
    service.run()


if __name__ == "__main__":
    main()
