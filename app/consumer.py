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
MAX_INFLIGHT = int(os.environ.get("LLMOPS_MAX_INFLIGHT", "32"))
# admission control: max concurrent generations. Issue C: when this
# window is much larger than the engine's max_num_seqs, requests wait
# INSIDE the engine (FCFS, un-reorderable) instead of in the
# dispatcher's policy-ordered queue — align the two to make dispatch
# priority effective (the qwen profile sets LLMOPS_MAX_INFLIGHT=4).
MAX_ATTEMPTS = 3            # 1 initial try + up to 2 requeues
# Issue #15: reliability trio — per-generation timeout, graceful drain
# bound, and the dead-letter topic for terminally failed requests.
GEN_TIMEOUT_S = float(os.environ.get("LLMOPS_GEN_TIMEOUT_S", "300"))
DRAIN_TIMEOUT_S = float(os.environ.get("LLMOPS_DRAIN_TIMEOUT_S", "60"))
DLQ_TOPIC = "inference.dlq"
FILE_WATCH_INTERVAL_S = 1.0

ENGINE_CFG = {
    "dtype": os.environ.get("LLMOPS_DTYPE", "float32"),
    "prefix_caching": os.environ.get("LLMOPS_PREFIX_CACHING", "0") == "1",
    "max_model_len": int(os.environ.get("LLMOPS_MAX_MODEL_LEN", "0")),
    "kv_mb": int(os.environ.get("LLMOPS_KV_MB", "256")),
    "max_num_seqs": int(os.environ.get("LLMOPS_MAX_NUM_SEQS", "8")),
    "max_num_batched_tokens": int(
        os.environ.get("LLMOPS_MAX_NUM_BATCHED_TOKENS", "0")),
    "speculative": os.environ.get("LLMOPS_SPECULATIVE", ""),
    "debug_timing": os.environ.get("LLMOPS_STREAM_DEBUG") == "1",
    # Issue #19: vLLM executor backend. "uni" (UniProcExecutor) runs the
    # model in-process: no separate Worker process, so no fork+copy of the
    # loaded weights and no peak double-count of the model in RAM. On this
    # host the multiproc Worker's post-load profiling transient pushes
    # total RSS past the cgroup limit and the worker is OOM-killed before
    # READY (evidence: issue19_model_upgrade.json). Default stays "mp"
    # (vLLM default) for normal hosts.
    "executor_backend": os.environ.get("LLMOPS_EXECUTOR_BACKEND", "mp"),
    # Issue #19: engine transport. "async" = AsyncLLM (vLLM runs the
    # EngineCore in a separate process and the executor's model Worker
    # in yet another: three copies of engine state, and on this host the
    # Worker is OOM-killed during the post-load profiling transient).
    # "inproc" = synchronous LLMEngine driven on a background thread of
    # the actor itself: EngineCore + UniProcExecutor run the model in
    # THIS process, so the engine exists exactly once in RAM. The
    # continuous-batching semantics are identical (same scheduler,
    # same OutputProcessor); only the process topology changes.
    "engine_mode": os.environ.get("LLMOPS_ENGINE_MODE", "async"),
    # Issue #30: eager vs torch.compile. Eager (the default, and the
    # only mode measured so far) skips graph capture/compilation
    # entirely; #30 evaluates whether compile earns its warm-up cost.
    "enforce_eager": os.environ.get("LLMOPS_ENFORCE_EAGER", "1") == "1",
    # Issue #32 probes: KV cache dtype ("auto" = model dtype) and
    # block size (0 = vLLM default).
    "kv_cache_dtype": os.environ.get("LLMOPS_KV_CACHE_DTYPE", "auto"),
    "block_size": int(os.environ.get("LLMOPS_BLOCK_SIZE", "0")),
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

from app.canary_policy import (  # noqa: E402
    CanaryConfig,
    CohortStats,
    cohort_for,
    evaluate_canary,
)
from app import deadline_policy  # noqa: E402
from app.routing_policy import LoadTable  # noqa: E402
from app import budget_policy  # noqa: E402
from app import sampling_policy  # noqa: E402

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
INFLIGHT_TOKENS = Gauge(
    "inference_inflight_tokens",
    "Estimated tokens (prompt + max generation) of in-flight requests (issue #27)")
DLQ_PUBLISHED = Counter(
    "inference_dlq_total", "Requests quarantined to the dead-letter topic (issue #15)")
GEN_TIMEOUTS = Counter(
    "inference_generation_timeouts_total",
    "Generations cut by the per-generation timeout (issue #15)")
EXPIRED = Counter(
    "inference_expired_total",
    "Requests ended by their client deadline (issue #25): dropped at "
    "admission, aborted in flight, or refused/aborted on the stream path",
    ["stage"])
COHORT_REQUESTS = Counter(
    "inference_cohort_requests_total",
    "Terminal request outcomes by serving cohort (issue #16)",
    ["cohort", "outcome"])
COHORT_LATENCY = Histogram(
    "inference_cohort_latency_seconds",
    "End-to-end request latency by serving cohort (issue #16)",
    ["cohort"],
    buckets=(0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60, 120))
CANARY_ACTIVE = Gauge(
    "inference_canary_active",
    "1 while a canary rollout is being evaluated (issue #16)")
CANARY_DECISIONS = Counter(
    "inference_canary_decisions_total",
    "Canary rollout decisions (issue #16)",
    ["decision", "reason"])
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
        # Issue #19 in-process engine state (engine_mode == "inproc"):
        # the sync LLMEngine lives on a dedicated driver thread; request
        # outputs are handed back to the event loop through per-request
        # asyncio queues. _inflight holds the ids currently added to the
        # engine so the driver loop knows when to keep stepping.
        self._engine_thread: Any = None
        self._sync_queues: dict[str, asyncio.Queue] = {}
        self._inflight: set[str] = set()
        self._aborted: set[str] = set()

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
            if self._cfg.get("executor_backend") == "uni":
                # Issue #19: single-process executor (see ENGINE_CFG).
                extra["distributed_executor_backend"] = "uni"
            if int(self._cfg.get("block_size", 0)) > 0:
                # Issue #32: KV block-size probe (vLLM default is 16).
                extra["block_size"] = int(self._cfg["block_size"])
            if int(self._cfg.get("max_num_batched_tokens", 0)) > 0:
                # Issue #19: cap the scheduling batch (vLLM default
                # here was 2048 scheduled tokens). The post-load
                # memory-profiling run at 2048 tokens for a 1.5B model
                # spikes past this host's RAM and the vLLM worker dies
                # after loading weights, before serving anything;
                # capping the batch shrinks the profiling transient.
                extra["max_num_batched_tokens"] = int(
                    self._cfg["max_num_batched_tokens"])
            common = dict(
                model=self._model_path,
                enforce_eager=bool(self._cfg.get("enforce_eager", True)),
                max_model_len=self._model_max_len(),
                max_num_seqs=int(self._cfg.get("max_num_seqs", 8)),
                dtype=self._cfg.get("dtype", "float32"),
                kv_cache_dtype=self._cfg.get("kv_cache_dtype", "auto"),
                kv_cache_memory_bytes=int(self._cfg.get("kv_mb", 256)) * 1024 * 1024,
                enable_prefix_caching=bool(self._cfg.get("prefix_caching", False)),
                **extra,
            )
            if self._cfg.get("engine_mode") == "inproc":
                # Issue #19: build the synchronous LLMEngine in THIS
                # process (EngineCore + executor in-process when
                # VLLM_ENABLE_V1_MULTIPROCESSING=0) and drive it from a
                # background thread. Plain EngineArgs is right here:
                # AsyncEngineArgs only matters for AsyncLLM.
                from vllm.engine.arg_utils import EngineArgs
                from vllm.v1.engine.llm_engine import LLMEngine

                os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
                try:
                    self._llm = LLMEngine.from_engine_args(EngineArgs(**common))
                finally:
                    os.environ.pop("VLLM_ENABLE_V1_MULTIPROCESSING", None)
                self._start_engine_driver()
            else:
                # AsyncLLM.from_engine_args reads async-only fields
                # (e.g. enable_log_requests) that exist on
                # AsyncEngineArgs, not on the plain EngineArgs used by
                # the offline LLM class.
                from vllm.engine.arg_utils import AsyncEngineArgs
                from vllm.v1.engine.async_llm import AsyncLLM

                args = AsyncEngineArgs(**common)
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

    # -- Issue #19: in-process engine driver ------------------------------
    # The sync LLMEngine's step() both advances the scheduler AND returns
    # that step's per-request outputs, so a single driver thread owns the
    # engine: generate coroutines register a queue per request, the
    # driver steps while any request is in flight and fans each output
    # out to its queue via call_soon_threadsafe.
    def _start_engine_driver(self) -> None:
        import threading

        loop = asyncio.get_running_loop()

        def _deliver(request_id: str, payload: Any) -> None:
            queue = self._sync_queues.get(request_id)
            if queue is not None:
                try:
                    loop.call_soon_threadsafe(queue.put_nowait, payload)
                except RuntimeError:
                    pass  # loop closed during shutdown

        def _drive() -> None:
            llm = self._llm
            while True:
                if not self._inflight:
                    time.sleep(0.01)
                    continue
                try:
                    outputs = llm.step()
                except Exception as exc:  # noqa: BLE001
                    for rid in list(self._inflight):
                        _deliver(rid, exc)
                        self._inflight.discard(rid)
                    continue
                for out in outputs:
                    rid = getattr(out, "request_id", None)
                    if rid is None:
                        continue
                    _deliver(rid, out)
                    if getattr(out, "finished", False):
                        self._inflight.discard(rid)

        self._engine_thread = threading.Thread(
            target=_drive, name="llmops-engine-driver", daemon=True
        )
        self._engine_thread.start()

    async def _generate_inproc(self, request_id: str, prompt: str, params: Any):
        """Async-generator mirror of AsyncLLM.generate() for the
        in-process engine: registers the request, then yields each
        RequestOutput the driver thread produces for it."""
        queue: asyncio.Queue = asyncio.Queue()
        self._sync_queues[request_id] = queue
        self._inflight.add(request_id)
        try:
            await asyncio.to_thread(
                self._llm.add_request, request_id, prompt, params
            )
            while True:
                out = await queue.get()
                if isinstance(out, Exception):
                    raise out
                yield out
                if getattr(out, "finished", False):
                    break
        finally:
            self._sync_queues.pop(request_id, None)
            self._inflight.discard(request_id)
            if request_id in self._aborted:
                self._aborted.discard(request_id)
                try:
                    await asyncio.to_thread(
                        self._llm.abort_request, [request_id]
                    )
                except Exception:  # noqa: BLE001
                    pass

    async def _abort_engine(self, request_id: str) -> None:
        if self._cfg.get("engine_mode") == "inproc":
            # Mark first: _generate_inproc's finally performs the real
            # abort on the driver side; if the generator already exited,
            # abort directly here.
            self._aborted.add(request_id)
            queue = self._sync_queues.get(request_id)
            if queue is None:
                self._aborted.discard(request_id)
                await asyncio.to_thread(self._llm.abort_request, [request_id])
            else:
                queue.put_nowait(RuntimeError("aborted"))
            return
        result = self._llm.abort(request_id)
        if asyncio.iscoroutine(result):
            await result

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
            await self._abort_engine(request_id)
            return True
        except Exception:  # noqa: BLE001
            return False

    async def generate_one(
        self,
        request_id: str,
        prompt: str,
        max_tokens: int = 128,
        token_queue: Any = None,
        sampling: Any = None,
    ) -> dict:
        """Generate for one request, streaming token deltas to
        token_queue (a ray.util.queue.Queue) when given. Returns the
        full text plus the perf split (ttft / tpot / gen seconds)."""
        await self._ensure_engine()
        from vllm import SamplingParams
        from vllm.sampling_params import RequestOutputKind

        # Issue #29: client sampling, re-normalised here so a
        # hand-crafted message cannot push an out-of-range sampler
        # into the engine. Unset fields keep the pre-#29 behaviour
        # (greedy temperature 0.0, no stops, no seed, no guidance).
        sampling = sampling_policy.normalize_sampling(sampling)
        params_kwargs: dict = {
            "max_tokens": int(max_tokens),
            "temperature": float(sampling.get("temperature", 0.0)),
        }
        if "top_p" in sampling:
            params_kwargs["top_p"] = sampling["top_p"]
        if "stop" in sampling:
            params_kwargs["stop"] = sampling["stop"]
        if "seed" in sampling:
            params_kwargs["seed"] = sampling["seed"]
        params = SamplingParams(**params_kwargs)
        if "guided_json" in sampling:
            from vllm.sampling_params import StructuredOutputsParams

            params.structured_outputs = StructuredOutputsParams(
                json=sampling["guided_json"])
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
        if self._cfg.get("engine_mode") == "inproc":
            stream = self._generate_inproc(request_id, formatted, params)
        else:
            stream = self._llm.generate(formatted, params, request_id)
        async for out in stream:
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
                await self._abort_engine(request_id)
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
# Issue #26: least-loaded routing. LLMOPS_ROUTING=round_robin restores
# the legacy pure round-robin picks (kept for A/B measurement).
_ROUTING = os.environ.get("LLMOPS_ROUTING", "least_loaded")
_load_table = LoadTable()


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
    # Issue #16: while a canary is being evaluated, active_model.txt
    # already names the CANDIDATE; scaling the stable pool must keep
    # building actors for the incumbent it is actually serving.
    if _canary_state in ("warming", "active"):
        model_path = _pool_model_path
    else:
        model_path = current_model_path()
    with _pool_lock:
        if not _pool:
            _pool_model_path = model_path
        victims = []
        while len(_pool) > n:
            victims.append(_pool.pop())
        need = n - len(_pool)
    for actor in victims:
        _load_table.forget(actor)  # issue #26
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
        _load_table.forget(actor)  # issue #26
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
        if _ROUTING == "least_loaded":
            actor, _rr_index = _load_table.acquire(list(_pool), _rr_index)
            return actor
        actor = _pool[_rr_index % len(_pool)]
        _rr_index += 1
        return actor


def replace_actor(dead) -> None:
    with _pool_lock:
        if dead in _canary_pool:
            # Issue #16: a dead canary actor is replaced inside the
            # canary pool, with the candidate model — never from the
            # stable pool's path.
            replacement = InferenceActor.remote(_canary_candidate,
                                                ENGINE_CFG)
            _canary_pool[_canary_pool.index(dead)] = replacement
        elif dead in _pool:
            replacement = _new_actor()
            _pool[_pool.index(dead)] = replacement
            ACTORS.set(len(_pool))
        else:
            return
    _load_table.forget(dead)  # issue #26: drop the dead actor's counts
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
# Issue #16: canary promotion
#
# Until now a retrain promotion swapped the whole pool at once
# (rebuild_pool on the reload flag): if the new model was bad in a way
# the offline gate missed, 100% of traffic hit it until a human rolled
# back. With LLMOPS_CANARY_PERCENT > 0, a reload instead starts a
# canary: one actor serving the candidate takes a stable crc32 slice of
# request_ids while the incumbent pool keeps the rest. Terminal
# outcomes per cohort feed app/canary_policy.evaluate_canary; the
# canary controller (a consumer thread) then promotes (rebuilds the
# stable pool onto the candidate) or rolls back (kills the canary and
# restores active_model.txt to the incumbent) automatically.
#
# Ownership note: during a canary, data/active_model.txt names the
# CANDIDATE (the retrain worker wrote it). The stable pool's incumbent
# is _pool_model_path. On rollback the consumer restores the file; on
# promote it already names the right model.
#
# Memory note: a canary means one extra engine. On this host that is
# only feasible for the 135M profile — two 1.5B engines do not fit in
# ~6.4 GB — so the live verification uses the SmolLM2 pair; the code
# path itself is model-agnostic.
# --------------------------------------------------------------------------
CANARY_CFG = CanaryConfig(
    percent=int(os.environ.get("LLMOPS_CANARY_PERCENT", "0")),
    min_samples=int(os.environ.get("LLMOPS_CANARY_MIN_SAMPLES", "20")),
    max_error_delta=float(os.environ.get(
        "LLMOPS_CANARY_MAX_ERROR_DELTA", "0.10")),
    max_p95_ratio=float(os.environ.get("LLMOPS_CANARY_MAX_P95_RATIO", "2.0")),
)
CANARY_STATE_FILE = DATA_DIR / "canary_state.json"
CANARY_ABORT_FILE = DATA_DIR / "canary_abort.flag"

_canary_lock = threading.Lock()
_canary_pool: list = []
_canary_rr_index = 0
_canary_state = "idle"  # idle | warming | active
_canary_candidate = ""
_canary_incumbent = ""
_canary_started_at = 0.0
_canary_stats = {"stable": CohortStats(), "canary": CohortStats()}


def pick_canary_actor():
    global _canary_rr_index
    with _pool_lock:
        if not _canary_pool:
            return None
        if _ROUTING == "least_loaded":
            actor, _canary_rr_index = _load_table.acquire(
                list(_canary_pool), _canary_rr_index)
            return actor
        actor = _canary_pool[_canary_rr_index % len(_canary_pool)]
        _canary_rr_index += 1
        return actor


def _pick_for(request_id: str):
    """Route one request: (actor, cohort, served_model_path)."""
    if _canary_state == "active" and CANARY_CFG.percent > 0 and \
            cohort_for(request_id, CANARY_CFG.percent) == "canary":
        actor = pick_canary_actor()
        if actor is not None:
            return actor, "canary", _canary_candidate
    return pick_actor(), "stable", _pool_model_path


def _write_canary_state(**extra: Any) -> None:
    payload = {
        "state": _canary_state,
        "candidate": _canary_candidate,
        "incumbent": _canary_incumbent,
        "percent": CANARY_CFG.percent,
        "started_at": _canary_started_at,
        "stats": {k: v.snapshot() for k, v in _canary_stats.items()},
    }
    payload.update(extra)
    try:
        CANARY_STATE_FILE.write_text(json.dumps(payload, indent=2),
                                     encoding="utf-8")
    except OSError:
        pass


def start_canary(candidate: str) -> bool:
    """Begin a canary rollout for `candidate`; False if one is running."""
    global _canary_state, _canary_candidate, _canary_incumbent
    global _canary_started_at, _canary_stats
    with _canary_lock:
        if _canary_state != "idle":
            return False
        _canary_state = "warming"
        _canary_candidate = candidate
        _canary_incumbent = _pool_model_path
        _canary_started_at = time.time()
        _canary_stats = {"stable": CohortStats(), "canary": CohortStats()}
    CANARY_ACTIVE.set(1)
    _write_canary_state()
    print(
        f"[consumer] canary warming: candidate={candidate} "
        f"incumbent={_canary_incumbent} percent={CANARY_CFG.percent}",
        flush=True,
    )
    threading.Thread(target=_warm_canary, args=(candidate,),
                     name="canary-warmup", daemon=True).start()
    return True


def _warm_canary(candidate: str) -> None:
    global _canary_state
    actor = InferenceActor.remote(candidate, ENGINE_CFG)
    try:
        info = ray.get(actor.warmup.remote(),
                       timeout=ENGINE_WARMUP_TIMEOUT_S)
    except Exception as exc:  # noqa: BLE001 - candidate cannot serve at all
        try:
            ray.kill(actor)
        except Exception:  # noqa: BLE001
            pass
        print(
            f"[consumer] canary warmup FAILED ({type(exc).__name__}: "
            f"{exc}); rolling back before any traffic was routed",
            flush=True,
        )
        _canary_decide("rolled_back", f"warmup_failed:{type(exc).__name__}")
        return
    with _canary_lock:
        _canary_pool.append(actor)
        _canary_state = "active"
    print(
        f"[consumer] canary active: {candidate} warmed in "
        f"{info.get('warmup_seconds')}s; routing "
        f"{CANARY_CFG.percent}% of request_ids to it",
        flush=True,
    )
    _write_canary_state()


def _canary_decide(decision: str, reason: str) -> None:
    """Promote or roll back the running canary; no-op when idle."""
    global _canary_state
    with _canary_lock:
        if _canary_state == "idle":
            return
        candidate = _canary_candidate
        incumbent = _canary_incumbent
        canary_actors = list(_canary_pool)
        _canary_pool.clear()
        _canary_state = "idle"
        stats = {k: v.snapshot() for k, v in _canary_stats.items()}
    CANARY_ACTIVE.set(0)
    CANARY_DECISIONS.labels(decision=decision,
                            reason=reason.split(":")[0]).inc()
    if decision == "promoted":
        # active_model.txt already names the candidate; the zero-
        # downtime rebuild moves the stable pool onto it while the old
        # actors keep serving.
        size = rebuild_pool()
        print(
            f"[consumer] canary PROMOTED: {candidate} now serves 100% "
            f"({size} actor(s)); reason: {reason}",
            flush=True,
        )
    else:
        try:
            ACTIVE_MODEL_FILE.write_text(incumbent, encoding="utf-8")
        except OSError:
            pass
        print(
            f"[consumer] canary ROLLED BACK: candidate {candidate} "
            f"rejected ({reason}); incumbent {incumbent} restored as "
            "active model",
            flush=True,
        )
    for actor in canary_actors:
        try:
            ray.kill(actor)
        except Exception:  # noqa: BLE001
            pass
    _write_canary_state(decision=decision, reason=reason,
                        decided_at=time.time(), stats=stats)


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


class _SignalChannel:
    """Async-signal-safe hand-off from a C-level signal handler to a
    Python watcher thread (issue #15 drain fix).

    The C forwarding handler writes the signal number into an os.pipe;
    a watcher thread reads it and performs the Python-level drain.
    Writing to a pipe is async-signal-safe; running Python code inside
    a signal callback is not (it deadlocks the interpreter).
    """

    def __init__(self) -> None:
        self._r, self._w = os.pipe()
        os.set_blocking(self._w, False)

    def fire(self, signum: int) -> None:
        try:
            os.write(self._w, bytes([signum & 0xFF]))
        except OSError:
            pass

    def get(self) -> Optional[int]:
        data = os.read(self._r, 1)
        if not data:
            return None
        return data[0]

    def close(self) -> None:
        try:
            os.close(self._w)
        except OSError:
            pass


# Issue #15 drain fix: Ray's bundled glog installs its own C-level
# SIGTERM handler (its failure-signal handler) during ray.init, i.e.
# AFTER any signal.signal() call made in main(), so a Python handler
# registered by the app never runs — on SIGTERM the C handler prints
# a stack dump and _exit()s immediately, and no graceful drain can
# happen. Verified live: SIGTERM under load produced only the glog
# dump ("*** SIGTERM received ... DumpSignalInfo") and 0/6 in-flight
# requests finished. The fix CHAINS instead of replacing: after
# ray.init, install a tiny C forwarding handler that (1) forwards to
# the previously installed handler (Ray's) so its behavior/logging is
# preserved, and (2) pokes the signal channel so a Python watcher
# thread can run the drain. The ctypes callback only runs when the
# previous handler returns normally; for SIGTERM, glog's handler
# _exit()s, so a ctypes callback in the chain would never even be
# reached from a Python-level signal handler — hence the C chain.
_sig_channel: Optional[_SignalChannel] = None
_C_SIG_KEEPALIVE: object = None  # keeps the ctypes callback alive
_PREV_HANDLER = 0


def _install_ray_signal_forwarding() -> None:
    """Chain a forwarding handler in front of Ray's C signal handler.

    Idempotent: safe to call again after actor creation in case the
    handler was reinstalled.
    """
    global _C_SIG_KEEPALIVE, _PREV_HANDLER
    import ctypes
    import ctypes.util

    if _sig_channel is None:
        return
    libc = ctypes.CDLL(ctypes.util.find_library("c"), use_errno=True)

    class _SigInfo(ctypes.Structure):
        _fields_ = [("_pad", ctypes.c_byte * 128)]

    class _SigAction(ctypes.Structure):
        _fields_ = [
            ("sa_sigaction", ctypes.c_void_p),
            ("sa_mask", ctypes.c_ulong * 16),
            ("sa_flags", ctypes.c_int),
            ("sa_restorer", ctypes.c_void_p),
        ]

    _handler_t = ctypes.CFUNCTYPE(
        None, ctypes.c_int, ctypes.POINTER(_SigInfo), ctypes.c_void_p)
    channel = _sig_channel

    fired = {"done": False}

    def _forward(signum, _info, _ctx):  # noqa: ANN001
        # Fire exactly once. Ray's glog handler re-raises the signal
        # after dumping, expecting the process to die; with this
        # handler still installed, an unguarded chain re-enters and
        # storms (measured: 994 chained invocations during one drain).
        # The first invocation forwards (one dump) and pokes the
        # channel; repeats are swallowed so the drain can proceed and
        # the process exits through its normal shutdown path.
        if fired["done"]:
            return
        fired["done"] = True
        prev = _PREV_HANDLER
        if prev > 1:
            try:
                _handler_t(prev)(signum, _info, _ctx)
            except Exception:  # noqa: BLE001 - never raise in a handler
                pass
        channel.fire(signum)

    callback = _handler_t(_forward)
    callback_addr = ctypes.cast(callback, ctypes.c_void_p).value
    for signum in (signal.SIGTERM, signal.SIGINT):
        current = _SigAction()
        if libc.sigaction(signum, None, ctypes.byref(current)) != 0:
            continue
        prev = current.sa_sigaction or 0
        if prev == callback_addr:
            continue  # already installed
        if prev > 1:
            _PREV_HANDLER = prev
        new = _SigAction()
        new.sa_sigaction = callback_addr
        new.sa_mask = (ctypes.c_ulong * 16)()
        new.sa_flags = 0x00000004  # SA_SIGINFO
        new.sa_restorer = None
        libc.sigaction(signum, ctypes.byref(new), None)
    # If the CFUNCTYPE object were garbage-collected, the installed C
    # handler would dangle into freed memory. Keep it referenced.
    _C_SIG_KEEPALIVE = callback


class InferenceService:
    def __init__(self) -> None:
        # Issue C: dispatch ordering is policy-driven. "priority"
        # (default) admits shortest-prompt-first with wait-time aging
        # so short requests stop queueing behind long generations;
        # "fifo" restores the original arrival-order behaviour.
        from app.dispatch_policy import PriorityWorkQueue

        self.work_queue = PriorityWorkQueue(
            maxsize=QUEUE_MAXSIZE,
            policy=os.environ.get("LLMOPS_DISPATCH_POLICY", "priority"),
            aging_chars_per_sec=float(
                os.environ.get("LLMOPS_DISPATCH_AGING", "100")
            ),
        )
        self.stop_event = threading.Event()
        self.producer: Optional[KafkaProducer] = None
        self.offset_tracker = OffsetTracker()
        # Issue #27: token-budget admission (0 = disabled, count-only).
        from app.budget_policy import TokenBudget

        self._token_budget = TokenBudget(
            int(os.environ.get("LLMOPS_TOKEN_BUDGET", "0")))
        # Issue #15 drain state: when the drain started (signal time)
        # and whether the dispatcher has fully wound down.
        self._drain_started: Optional[float] = None
        self._dispatcher_done = threading.Event()
        self._dispatcher_thread: Optional[threading.Thread] = None
        global _sig_channel
        self._sigch = _SignalChannel()
        _sig_channel = self._sigch

    # -- ingestion: Kafka -> bounded queue, manual offset commit --------
    def _connect_kafka_consumer(self) -> KafkaConsumer:
        # Issue #19: tolerate the broker being down at startup. On
        # this RAM-tight host the engine build runs first and Kafka is
        # deliberately started only after the consumer is warm;
        # without a retry, this thread would die on
        # NoBrokersAvailable and ingestion would never start.
        deadline = time.time() + 600
        while True:
            try:
                return KafkaConsumer(
                    REQUESTS_TOPIC,
                    bootstrap_servers=KAFKA_BOOTSTRAP,
                    group_id=CONSUMER_GROUP,
                    value_deserializer=lambda b: json.loads(b.decode("utf-8")),
                    auto_offset_reset="earliest",
                    enable_auto_commit=False,
                )
            except Exception as exc:  # noqa: BLE001 - retry until deadline
                if time.time() > deadline or self.stop_event.is_set():
                    raise
                print(
                    f"[consumer] Kafka not reachable yet "
                    f"({type(exc).__name__}); retrying in 5s",
                    flush=True,
                )
                time.sleep(5)

    def kafka_pump(self) -> None:
        consumer = self._connect_kafka_consumer()
        try:
            while True:
                draining = self.stop_event.is_set()
                if draining:
                    # Issue #15 drain: stop ingesting new messages but
                    # keep running the commit pass below, so offsets of
                    # generations the dispatcher is still finishing get
                    # committed before this consumer closes.
                    if self._dispatcher_done.is_set():
                        break
                    if self._drain_started is not None and (
                        time.time() - self._drain_started > DRAIN_TIMEOUT_S + 5
                    ):
                        break
                    polled = {}
                else:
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
                if draining:
                    time.sleep(0.2)
        finally:
            consumer.close()

    # -- dispatch: per-request -> Ray actor; finisher handles results ---
    def dispatcher(self) -> None:
        inflight: dict = {}  # ObjectRef -> (item, actor, dispatch_ts)
        try:
            while True:
                stopping = self.stop_event.is_set()
                if stopping:
                    # Issue #15 graceful drain: stop admitting, keep
                    # finishing in-flight generations until they are
                    # done or the drain deadline passes. Anything left
                    # past the deadline is uncommitted, so Kafka
                    # redelivery covers it.
                    if not inflight:
                        break
                    if self._drain_started is not None and (
                        time.time() - self._drain_started > DRAIN_TIMEOUT_S
                    ):
                        print(
                            f"[consumer] drain deadline "
                            f"({DRAIN_TIMEOUT_S:.0f}s) reached with "
                            f"{len(inflight)} generation(s) still in "
                            "flight; abandoning them to Kafka redelivery",
                            flush=True,
                        )
                        break
                # Admit new work while there is capacity (never while
                # draining).
                if not stopping:
                    while len(inflight) < MAX_INFLIGHT:
                        # Issue #27: price the head item BEFORE the
                        # pop; if its estimated tokens do not fit the
                        # remaining budget it stays queued this pass
                        # (head-of-line is deliberate — see
                        # dispatch_policy.peek_nowait).
                        try:
                            head = self.work_queue.peek_nowait()
                        except queue.Empty:
                            break
                        cost = budget_policy.estimate_request_tokens(head)
                        if not self._token_budget.try_admit(cost):
                            break
                        item = self.work_queue.get_nowait()
                        # Issue #25: the client's deadline passed while
                        # this request waited in the queue. Drop it on
                        # purpose — terminal "expired" row, offset
                        # committed, never retried, never DLQ'd (see
                        # app/deadline_policy.py).
                        if deadline_policy.is_expired(item, time.time()):
                            self._token_budget.release(cost)
                            self.work_queue.task_done()
                            self._expire(item)
                            continue
                        actor, cohort, served_path = _pick_for(
                            item["request_id"])
                        if actor is None:
                            self._token_budget.release(cost)
                            try:
                                self.work_queue.put_nowait(item)
                            except queue.Full:
                                pass
                            break
                        item["_token_cost"] = cost
                        item["_cohort"] = cohort
                        item["_served_model_path"] = served_path
                        item["_span"] = _start_span(
                            "inference.generate",
                            _extract_context(item.get("_trace_headers")),
                        )
                        ref = actor.generate_one.remote(
                            item["request_id"],
                            str(item.get("prompt", "")),
                            int(item.get("max_tokens") or 128),
                            None,
                            item.get("sampling"),
                        )
                        inflight[ref] = (item, actor, time.time())
                        self.work_queue.task_done()
                QUEUE_DEPTH.set(self.work_queue.qsize())
                INFLIGHT.set(len(inflight))
                INFLIGHT_TOKENS.set(self._token_budget.used)
                if not inflight:
                    self.stop_event.wait(0.05)
                    continue
                done, _ = ray.wait(list(inflight.keys()), num_returns=1, timeout=0.1)
                for ref in done:
                    item, actor, dispatch_ts = inflight.pop(ref)
                    self._finish(item, actor, dispatch_ts, ref)
                # Issue #15: per-generation timeout sweep. A generation
                # older than GEN_TIMEOUT_S is cut: abort the engine
                # request (issue #9 machinery), free the slot, and route
                # the request through the normal error path (retry,
                # then DLQ) instead of letting it hold the slot forever.
                now = time.time()
                for ref, (t_item, t_actor, t_ts) in list(inflight.items()):
                    if now - t_ts > GEN_TIMEOUT_S:
                        inflight.pop(ref)
                        GEN_TIMEOUTS.inc()
                        print(
                            f"[consumer] generation timeout: "
                            f"{t_item['request_id']} exceeded "
                            f"{GEN_TIMEOUT_S:.0f}s; aborting engine request",
                            flush=True,
                        )
                        try:
                            t_actor.abort_generate.remote(t_item["request_id"])
                        except Exception:  # noqa: BLE001 - best effort
                            pass
                        t_item["_timed_out"] = True
                        self._finish(t_item, t_actor, t_ts, ref)
                # Issue #25: deadline sweep. A request whose client
                # deadline passes mid-generation is aborted and finished
                # as error:DeadlineExceeded (_finish handles the flag;
                # never retried — the budget is gone by definition).
                for ref, (d_item, d_actor, d_ts) in list(inflight.items()):
                    if deadline_policy.is_expired(d_item, now):
                        inflight.pop(ref)
                        EXPIRED.labels(stage="inflight").inc()
                        print(
                            f"[consumer] deadline exceeded in flight: "
                            f"{d_item['request_id']}; aborting engine "
                            "request",
                            flush=True,
                        )
                        try:
                            d_actor.abort_generate.remote(
                                d_item["request_id"])
                        except Exception:  # noqa: BLE001 - best effort
                            pass
                        d_item["_deadline_exceeded"] = True
                        self._finish(d_item, d_actor, d_ts, ref)
                INFLIGHT.set(len(inflight))
                INFLIGHT_TOKENS.set(self._token_budget.used)
        finally:
            self._dispatcher_done.set()

    def _expire(self, item: dict) -> None:
        """Issue #25: terminal handling for a request whose deadline
        passed while it waited in the work queue. Mirrors _finish's
        terminal bookkeeping (result row, result publish, cohort
        accounting, offset completion) minus everything generation-
        related: the request never ran, so there is no span (spans
        start at dispatch), no retry and no DLQ."""
        now = time.time()
        enqueued_at = float(item.get("enqueued_at", now))
        latency_s = max(0.0, now - enqueued_at)
        version = model_version_of(current_model_path())
        EXPIRED.labels(stage="admission").inc()
        print(
            f"[consumer] expired {item['request_id']} at admission: "
            f"deadline passed after {latency_s:.1f}s in queue",
            flush=True,
        )
        INFERENCE_LATENCY.observe(latency_s)
        QUEUE_WAIT.observe(latency_s)
        row = {
            "request_id": item["request_id"],
            "status": "expired",
            "output": "",
            "latency_ms": round(latency_s * 1000.0, 3),
            "batch_size": 1,
            "model_version": version,
            "created_at": now,
            "prompt_len": len(str(item.get("prompt", ""))),
            "output_len": 0,
            "cpu_pct": 0.0,
            "queue_wait_ms": round(latency_s * 1000.0, 3),
            "gen_ms": 0.0,
            "output_tokens": 0,
            "ttft_ms": 0.0,
            "tpot_ms": 0.0,
        }
        cohort = item.get("_cohort", "stable")
        COHORT_REQUESTS.labels(cohort=cohort, outcome="expired").inc()
        COHORT_LATENCY.labels(cohort=cohort).observe(latency_s)
        if _canary_state in ("warming", "active"):
            _canary_stats[cohort].record(False, latency_s)
        write_result(row)
        self._publish_result(row)
        kafka_tp = item.get("_kafka_tp")
        kafka_offset = item.get("_kafka_offset")
        if kafka_tp is not None and kafka_offset is not None:
            self.offset_tracker.mark_done(kafka_tp, int(kafka_offset))

    def _finish(self, item: dict, actor: Any, dispatch_ts: float, ref: Any) -> None:
        # Issue #26: this dispatch's load slot ends here, on EVERY
        # outcome (completion, error, retry decision, timeout/deadline
        # sweeps) — a requeued request re-acquires when re-dispatched.
        _load_table.release(actor)
        # Issue #27: same for the token budget reservation.
        self._token_budget.release(item.pop("_token_cost", 0))
        now = time.time()
        enqueued_at = float(item.get("enqueued_at", now))
        queue_wait_s = max(0.0, dispatch_ts - enqueued_at)
        # Issue #16 correctness fix: label the result with the model
        # that actually served it (recorded at dispatch), not whatever
        # active_model.txt happens to name now — during a canary or a
        # zero-downtime reload those routinely differ.
        version = model_version_of(
            item.get("_served_model_path") or current_model_path())
        span = item.pop("_span", None) or _NullSpan()
        if item.pop("_deadline_exceeded", False):
            # Issue #25: the dispatcher already aborted this generation
            # at the client's deadline; never ray.get the abandoned ref.
            out = {"text": "", "output_tokens": 0, "gen_seconds": 0.0,
                   "ttft_seconds": 0.0, "tpot_seconds": 0.0}
            status = "error:DeadlineExceeded"
            error_name = (
                "DeadlineExceeded: client deadline passed during "
                "generation; engine request aborted"
            )
        elif item.pop("_timed_out", False):
            # Issue #15: the dispatcher already aborted this generation
            # after GEN_TIMEOUT_S; never ray.get the abandoned ref.
            out = {"text": "", "output_tokens": 0, "gen_seconds": 0.0,
                   "ttft_seconds": 0.0, "tpot_seconds": 0.0}
            status = "error:GenerationTimeout"
            error_name = (
                f"GenerationTimeout: exceeded {GEN_TIMEOUT_S:.0f}s; "
                "engine request aborted and dispatcher slot freed"
            )
        else:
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
            # Issue #25: a deadline outcome is never retried — the
            # budget is gone, so a retry could only expire again.
            if attempts < MAX_ATTEMPTS and status != "error:DeadlineExceeded":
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
        if status != "completed" and status != "error:DeadlineExceeded":
            # Issue #15: this row is terminal (attempts exhausted, or
            # the requeue failed) — quarantine the request to the DLQ
            # with its failure metadata BEFORE the offset commit below
            # is allowed to advance past it. Issue #25: deadline
            # outcomes are exempt — expiry is the client's contract
            # ending, not a system failure worth quarantining.
            self._publish_dlq(item, status, error_name, attempts, version)
        # Issue #16: cohort accounting happens exactly here — at the
        # terminal outcome, once per request (retries returned above).
        cohort = item.get("_cohort", "stable")
        COHORT_REQUESTS.labels(
            cohort=cohort,
            outcome="completed" if status == "completed" else "error",
        ).inc()
        COHORT_LATENCY.labels(cohort=cohort).observe(latency_s)
        if _canary_state in ("warming", "active"):
            _canary_stats[cohort].record(status == "completed", latency_s)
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

    def _publish_dlq(self, item: dict, status: str, error_name: str,
                     attempts: int, version: str) -> None:
        """Issue #15: dead-letter a terminally failed request.

        The original payload plus failure metadata goes to
        `inference.dlq` so a poison request can be inspected and
        replayed later instead of vanishing into a log line.
        """
        if self.producer is None:
            return
        record = {
            "request_id": item.get("request_id"),
            "prompt": str(item.get("prompt", "")),
            "max_tokens": int(item.get("max_tokens") or 128),
            "attempts": attempts,
            "last_status": status,
            "last_error": error_name,
            "model_version": version,
            "failed_at": time.time(),
            "dlq_reason": "attempts_exhausted",
        }
        try:
            self.producer.send(DLQ_TOPIC, record)
            DLQ_PUBLISHED.inc()
            print(
                f"[consumer] DLQ: {record['request_id']} after "
                f"{attempts} attempt(s): {status}",
                flush=True,
            )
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
            # Issue #25: the gateway forwards the client's absolute
            # deadline; refuse up front when it has already passed
            # instead of paying an engine dispatch for nothing.
            deadline_item = {"deadline_ts": payload.get("deadline_ts")}
            if deadline_policy.is_expired(deadline_item, time.time()):
                EXPIRED.labels(stage="stream").inc()
                expired_id = "stream-" + uuid.uuid4().hex
                print(
                    f"[consumer] stream {expired_id} refused: deadline "
                    "already passed at admission",
                    flush=True,
                )
                try:
                    write_result({
                        "request_id": expired_id,
                        "status": "expired",
                        "output": "",
                        "latency_ms": 0.0,
                        "batch_size": 1,
                        "model_version": model_version_of(
                            current_model_path()),
                        "created_at": time.time(),
                        "prompt_len": len(prompt_text),
                        "output_len": 0,
                        "cpu_pct": 0.0,
                        "queue_wait_ms": 0.0,
                        "gen_ms": 0.0,
                        "output_tokens": 0,
                        "ttft_ms": 0.0,
                        "tpot_ms": 0.0,
                    })
                except Exception:  # noqa: BLE001
                    pass

                async def _expired_body():
                    yield (
                        "data: "
                        + json.dumps(
                            {"done": True,
                             "stats": {"error": "DeadlineExceeded"}})
                        + "\n\n"
                    )

                return StreamingResponse(
                    _expired_body(), media_type="text/event-stream")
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
                request_id, prompt_text, max_toks, token_queue,
                payload.get("sampling"),
            )
            # Issue #26: pick_actor() counted this dispatch in the
            # load table; release exactly once when the generation
            # resolves — on the normal path below, or in the
            # disconnect observer (whichever gets there first).
            released = [False]

            def _release_once() -> None:
                if not released[0]:
                    released[0] = True
                    _load_table.release(actor)

            stream_completed = [False]
            deadline_hit = [False]

            async def _event_source_body():
                first_at: float | None = None
                # Issue #2 instrumentation: when each delta became
                # available to this relay (ms since relay start). The
                # gaps of this series vs the actor's delta_ts_ms gaps
                # show whether merging happens in the Ray queue hop or
                # further downstream (HTTP / client side).
                relay_t0 = time.perf_counter()
                relay_ts_ms: list[float] = []
                # Issue #22 hardening: if the serving actor dies
                # mid-stream, its final None sentinel never arrives
                # and an unbounded get_async() hangs the stream (and
                # the client) forever. Bound each wait; on a stall,
                # fall through to the ray.get below, which surfaces
                # the actor error as the stream's final stats.
                stall_s = float(
                    os.environ.get("LLMOPS_STREAM_STALL_S", "120")
                )
                while True:
                    # Issue #25: the client's remaining budget tightens
                    # the stall bound — a deadline mid-stream aborts the
                    # generation instead of streaming past the SLA.
                    wait_s = stall_s
                    remaining = deadline_policy.remaining_s(
                        deadline_item, time.time())
                    if remaining is not None:
                        wait_s = min(wait_s, max(0.05, remaining))
                    try:
                        delta = await asyncio.wait_for(
                            token_queue.get_async(), timeout=wait_s
                        )
                    except asyncio.TimeoutError:
                        if remaining is not None and (
                            deadline_policy.is_expired(
                                deadline_item, time.time())
                        ):
                            deadline_hit[0] = True
                            EXPIRED.labels(stage="stream").inc()
                            print(
                                "[consumer] stream deadline exceeded "
                                f"for {request_id}; aborting generation",
                                flush=True,
                            )
                            try:
                                actor.abort_generate.remote(request_id)
                            except Exception:  # noqa: BLE001
                                pass
                        else:
                            print(
                                "[consumer] stream stalled "
                                f"{stall_s:.0f}s waiting for a token; "
                                "closing with the generation ref's outcome",
                                flush=True,
                            )
                        break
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
                if deadline_hit[0]:
                    # Keep whatever partial output the abort preserved,
                    # but the outcome is the deadline, not a completion.
                    stats = {**stats, "error": "DeadlineExceeded"}
                _release_once()  # issue #26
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
                        "status": (
                            "completed" if "error" not in stats else
                            "error:DeadlineExceeded"
                            if stats.get("error") == "DeadlineExceeded"
                            else "error:stream"),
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
                            finally:
                                _release_once()  # issue #26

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

        config = uvicorn.Config(stream_app, host=os.environ.get("CONSUMER_STREAM_HOST", "127.0.0.1"), port=STREAM_PORT,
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
                candidate = current_model_path()
                try:
                    RELOAD_FLAG_FILE.unlink()
                except OSError:
                    pass
                if CANARY_CFG.percent > 0 and _canary_state == "idle" \
                        and candidate != _pool_model_path:
                    # Issue #16: stage the promotion as a canary
                    # instead of swapping the whole pool at once.
                    start_canary(candidate)
                else:
                    size = rebuild_pool()
                    print(
                        f"[consumer] model reloaded: {candidate} "
                        f"({size} actor(s))",
                        flush=True,
                    )
            self.stop_event.wait(FILE_WATCH_INTERVAL_S)

    # -- issue #16: canary decision loop -----------------------------------
    def canary_controller(self) -> None:
        while not self.stop_event.is_set():
            if _canary_state == "active":
                if CANARY_ABORT_FILE.exists():
                    try:
                        CANARY_ABORT_FILE.unlink()
                    except OSError:
                        pass
                    _canary_decide("rolled_back", "manual_abort")
                else:
                    decision, reason = evaluate_canary(
                        _canary_stats["canary"], _canary_stats["stable"],
                        CANARY_CFG)
                    if decision == "promote":
                        _canary_decide("promoted", reason)
                    elif decision == "rollback":
                        _canary_decide("rolled_back", reason)
                    else:
                        _write_canary_state()
            self.stop_event.wait(5.0)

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
        print(
            "[consumer] dispatch policy: "
            f"{os.environ.get('LLMOPS_DISPATCH_POLICY', 'priority')} "
            f"(aging {os.environ.get('LLMOPS_DISPATCH_AGING', '100')} chars/s)",
            flush=True,
        )
        print(f"[consumer] routing: {_ROUTING}", flush=True)
        print(
            "[consumer] token budget: "
            f"{self._token_budget.budget or 'disabled (count-only)'}",
            flush=True,
        )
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

            ray_ip = "::1" if os.environ.get("LLMOPS_RAY_IPV6", "1") == "1" else "127.0.0.1"
            _ray_services.get_node_ip_address = lambda address=None: ray_ip
        except Exception:
            pass
        ray.init(address=os.environ.get("RAY_ADDRESS", "127.0.0.1:26379"),
                 ignore_reinit_error=True)
        scale_pool(1)
        # Issue #15: ray.init above let Ray's bundled glog install its
        # C-level SIGTERM handler over any Python handler; chain the
        # forwarding handler in front of it so SIGTERM can actually
        # reach the graceful-drain logic (see _SignalChannel notes).
        _install_ray_signal_forwarding()
        print(
            f"[consumer] ready: model={current_model_path()} "
            f"kafka={KAFKA_BOOTSTRAP} metrics=:{METRICS_PORT} "
            f"engine_cfg={ENGINE_CFG}",
            flush=True,
        )

        # Issue #19: same broker-late tolerance as the pump — the
        # results producer must not kill run() when Kafka is started
        # after the (RAM-hungry) engine build.
        producer_deadline = time.time() + 600
        while True:
            try:
                self.producer = KafkaProducer(
                    bootstrap_servers=KAFKA_BOOTSTRAP,
                    value_serializer=lambda v: json.dumps(v).encode("utf-8"),
                )
                break
            except Exception as exc:  # noqa: BLE001 - retry until deadline
                if time.time() > producer_deadline:
                    raise
                print(
                    f"[consumer] Kafka producer not reachable yet "
                    f"({type(exc).__name__}); retrying in 5s",
                    flush=True,
                )
                time.sleep(5)
        self.start_stream_server()

        threads = [
            threading.Thread(target=self.kafka_pump, name="kafka-pump", daemon=True),
            threading.Thread(target=self.dispatcher, name="dispatcher", daemon=True),
            threading.Thread(target=self.file_watcher, name="file-watcher", daemon=True),
            threading.Thread(target=self.canary_controller, name="canary-controller", daemon=True),
            threading.Thread(target=self.telemetry_loop, name="telemetry", daemon=True),
            threading.Thread(target=self.drift_loop, name="drift", daemon=True),
        ]
        self._dispatcher_thread = threads[1]
        _install_ray_signal_forwarding()  # re-assert (idempotent)
        for thread in threads:
            thread.start()
        try:
            while not self.stop_event.is_set():
                self.stop_event.wait(0.5)
        finally:
            self.shutdown()

    def shutdown(self) -> None:
        if self._drain_started is None:
            self._drain_started = time.time()
        self.stop_event.set()
        self._sigch.close()  # wake + retire the signal watcher thread
        # Issue #15 graceful drain: the dispatcher keeps finishing its
        # in-flight generations and the pump keeps committing their
        # offsets; wait for that wind-down (hard-bounded) BEFORE the
        # producer is flushed/closed and Ray goes away.
        if self._dispatcher_thread is not None:
            self._dispatcher_thread.join(timeout=DRAIN_TIMEOUT_S + 30)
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

    def _watch_signals() -> None:
        # Issue #15: Python-level signal handling cannot be trusted in
        # a Ray process (Ray's glog C handler pre-empts it), so signals
        # arrive here via the C forwarding handler + pipe instead.
        while True:
            signum = service._sigch.get()
            if signum is None:
                return
            print(
                f"[consumer] received signal {signum}; draining "
                f"(up to {DRAIN_TIMEOUT_S:.0f}s) before shutdown",
                flush=True,
            )
            if service._drain_started is None:
                service._drain_started = time.time()
            service.stop_event.set()

    threading.Thread(
        target=_watch_signals, name="signal-watcher", daemon=True).start()
    service.run()


if __name__ == "__main__":
    main()
