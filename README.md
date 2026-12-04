# LLMOps & Observability Platform — Local Reproduction

A complete, working reproduction of an LLMOps platform: an event-driven
inference service with continuous batching, full-stack observability, drift
detection, and a gated retraining loop — built and measured end to end.

**Constraints honoured throughout:** local only · CPU only (no GPU) ·
$0 spent · open-source software only. The system problems are the real
ones; only the model size and the hardware are scaled down, and every
place where CPU reality differs from the GPU original is stated plainly
instead of disguised.

> Design spec (single source of truth): [`ARCHITECTURE.md`](ARCHITECTURE.md)
> Measured evidence for every claim below: [`evidence/`](evidence/)
> (`measured_summary*.md` per phase, raw JSON for every benchmark).
> Current local CPU measurements and reproduction caveats: [`PERFORMANCE_REPORT.md`](PERFORMANCE_REPORT.md).

---

## What this reproduces

The first project on my resume describes:

1. An event-driven LLMOps pipeline via **Ray and vLLM** with an **MLflow**
   model registry; continuous in-memory batching to maximize throughput
   and prevent OOM.
2. Full-stack observability: **OpenTelemetry, Prometheus, Grafana,
   Jaeger**, and **Evidently AI** for telemetry and ML data drift.
3. An async **FastAPI + Kafka** gateway; auto-scaling and trigger-based
   retraining under burst traffic.

This repository implements all three bullets as a running system, then
keeps going: a second phase replaced the toy model with a real one
(SmolLM2-135M-Instruct), a third phase rewrote the serving path the way
an MLSys interviewer would demand, and a fourth phase ran a measured
optimization campaign (speculative decoding, quantization, prefix
caching, trace sampling, an incumbent-aware eval gate).

## Headline results

Same host throughout (~1.5 effective CPUs of a shared 4-core machine,
~8 GB RAM, no GPU). Numbers are medians of repeated rounds; conditions
differ per phase and are stated — they are a progression, not a single
leaderboard.

| Stage | Peak throughput | Notes |
|---|---|---|
| Phase 1 — toy GPT-2 (541K params, local, no downloads) | 2.22 req/s (burst of 24) | Platform proof: Kafka → Ray/vLLM → registry → drift → retrain all closed-loop |
| Phase 2 — SmolLM2-135M-Instruct, batched dispatch | 18.7 tok/s @ conc 4 | First real model; queue wait (10.4 s) > generation (8.0 s) at conc 8 exposed the batching flaw |
| Phase 3 — per-request dispatch, AsyncLLM, bf16 | 58.2 tok/s @ conc 8 | TTFT 316 ms / TPOT 98 ms at peak; queue wait collapses to 23–76 ms |
| Phase 4 — + speculative decoding, thread tuning, 10% trace sampling | **84.7 tok/s @ conc 8** | 1.363 req/s peak (+46% tok/s over Phase 3, same methodology); conc-8 TTFT 240 ms / TPOT 66 ms; single-stream TPOT 38 ms |

Selected single measurements (all reproducible from `evidence/`):

- **Speculative decoding (ngram/prompt-lookup): +77% tok/s** at
  concurrency 4 (32.9 → 58.3), TPOT 85 → 48 ms. Greedy verification
  keeps outputs exact by construction.
- **Prefix caching is workload-dependent:** no measurable effect with a
  ~15-token shared template (TTFT 319 → 325 ms), but **TTFT −63%**
  (1426 → 525 ms) with a realistic shared ~450-token system prompt.
- **Quantization buys memory, not speed, at 135M scale:** GGUF Q8_0 is
  −47% size at equal speed; Q4_K_M is −61% size, −5% speed, and visibly
  degraded output agreement (0/8 exact vs F16).
- **Observability is not free:** turning Grafana/Jaeger/MLflow off
  gained ~5% throughput; 10% trace sampling recovers part of it while
  keeping debugging traces.
- **Eval gate:** LoRA candidate must beat the base model on a held-out
  shifted set, not regress the original domain by >20%, *and* not lose
  to the currently-serving model by >1.5% — otherwise it is registered
  as a candidate only and production never changes. The 1.5% is not a
  guess: candidate and incumbent are scored on the same lines, and a
  paired bootstrap put the noise floor of that comparison at about
  ±1.1% (95% CI) on the enlarged 32/40-line eval sets
  (`scripts/issue1_eval_noise.py`, `evidence/issue1_eval_noise.json`).

## Architecture

```
                          ┌────────────┐  scrape :8001/:8002  ┌──────────┐
                          │ Prometheus │ ──────────────────► │ Grafana  │
                          │   :9090    │                     │  :3000   │
                          └────────────┘                     └──────────┘
                                ▲ metrics          dashboards (14 panels)
  client ──POST /generate──►┌───┴─────────┐  Kafka    ┌───────────────────┐
  (bench/  ◄──202 {id}──────│   FastAPI   │ ────────► │ inference.requests │
   curl)   ──GET /result───►│   gateway   │           └─────────┬─────────┘
           ──POST /stream──►│    :8000    │                     │ consumer
                            └──┬───────┬──┘           ┌─────────▼─────────┐
              traceparent ─────┘       │ OTLP :4318   │ Consumer (dispatch)│
              in Kafka headers         ▼              │ manual offset      │
                          ┌────────────┐              │ commit after       │
                          │   Jaeger   │              │ enqueue; bounded   │
                          │   :16686   │              │ queue (256)        │
                          └────────────┘              └─────────┬─────────┘
                                                   per-request  │ round-robin
                                                   dispatch     ▼
                                              ┌────────────────────────┐
                                              │ Ray actor pool (1–2)   │
                                              │ vLLM AsyncLLM engines  │
                                              │ bf16 · prefix cache ·  │
                                              │ ngram speculative      │
                                              └─────────┬──────────────┘
                              results + features ───────┤
              (prompt_len, output_len, ttft, tpot,      ▼
               queue_wait, cpu_pct) ─► SQLite features ─► Evidently drift
                                                              │ drift
                                                              ▼
  MLflow :5000 ◄── register/promote ── Retrain worker ◄── retraining.triggers
  (registry: llmops-smollm2 v1→v4)      LoRA train → triple eval gate
                                        promotion writes data/active_model.txt
                                        + reload flag → consumer swaps model
  Autoscaler: watches queue depth, scales the Ray pool 1–2 (cap set by RAM)
```

Kafka runs on `[::1]:19092` (ZooKeeper mode, Kafka 3.8.1) — see
"Environment notes" for why IPv6 loopback matters in this sandbox.

## Follow one request

1. `POST /generate {prompt, max_tokens}` → the gateway validates,
   starts a trace span, injects the W3C `traceparent` into the Kafka
   message headers, publishes to `inference.requests`, and returns
   `202 {request_id}` immediately. Ingestion is decoupled from
   inference: a burst fills the topic, not the model.
2. The consumer polls and **commits the offset only after** the request
   is safely in its bounded in-memory queue (at-least-once). A crash
   redelivers; writes are idempotent on `request_id`, so redelivery is
   harmless.
3. Each request is dispatched **individually** (no outer batching —
   vLLM's continuous batching already merges concurrent work inside
   the engine; an outer batching window only adds queue wait, which
   Phase 2's numbers proved).
4. A Ray actor running **vLLM AsyncLLM** applies the chat template,
   generates with the engine config below, and returns text plus
   `ttft_seconds` / `tpot_seconds` measured in the engine.
5. The consumer persists result + features to SQLite, ends the trace
   span it opened at dispatch (span lifetime = real work time — the
   naive version created 0 µs spans at completion), and records
   Prometheus TTFT/TPOT histograms.
6. `GET /result/{id}` reads the stored result. `POST /stream` takes a
   second path: the actor streams token deltas through a Ray queue and
   the gateway re-emits them as server-sent events.
7. In the background: the autoscaler sizes the actor pool to queue
   depth; Evidently compares the recent feature window against a
   reference window; on drift, a retraining trigger fires, a LoRA
   candidate is trained and gated, and only a passing candidate is
   promoted into serving.

## Core concepts, as implemented

Each of these is a section you can study in the code:

- **Continuous batching** — `app/consumer.py` + vLLM AsyncLLM: requests
  join and leave the running batch per token step; no padding to a
  fixed batch, no head-of-line blocking from one long generation.
- **TTFT vs TPOT** — first-token latency (prefill-bound) and per-token
  latency (decode-bound) are measured and exported separately
  (`inference_ttft`, `inference_tpot`); optimizing one does not
  optimize the other, and Phase 4's wins map cleanly onto the split.
- **KV cache budgeting** — SmolLM2-135M: 30 layers × 3 KV heads ×
  head_dim 64 × 2 (K and V) × 4 B ≈ **46 KB per token** in fp32. The
  engine gets an explicit `kv_cache_memory_bytes` (256 MB); vLLM's
  default would try to claim ~6 GB and refuse to start on an 8 GB box.
- **Delivery semantics** — manual offset commit after enqueue +
  idempotent persistence = at-least-once without duplicates; failed
  requests retry (max 3) and dead engine actors are replaced.
- **Trace context propagation** — W3C `traceparent` travels in Kafka
  headers, so one Jaeger trace covers gateway → consumer → generation
  despite the async hop. Verified merged traces are in `evidence/`.
- **Prefix caching** — caches shared prompt prefixes' KV blocks.
  Worthless when the shared prefix is 15 tokens and prefill is 5% of
  request time; worth −63% TTFT when the shared prefix is 450 tokens.
  The lesson is measuring your own workload before enabling a feature.
- **Speculative decoding** — an n-gram draft (prompt-lookup) proposes
  tokens, the model verifies them in one forward pass. On a
  bandwidth-bound CPU decoder this removes most per-token passes;
  with greedy sampling the output is provably unchanged.
- **Quantization** — weight-only GGUF quantization trades memory for
  dequantization compute; at 135M the working set is small enough that
  the trade is speed-neutral (Q8_0) or quality-negative (Q4_K_M).
- **Eval gating** — promotion is a policy decision, not a training
  by-product: beat the base, don't forget the old domain, don't lose
  to the incumbent. Every gate value is logged to MLflow.
- **Drift detection** — Evidently `DataDriftPreset` over behavioural
  features (prompt/output length, latency, CPU), not raw text.

## Engine configuration (environment knobs)

The consumer's vLLM config is env-driven (`ENGINE_CFG` in
`app/consumer.py`), which is what made the Phase 3/4 A/B campaign
possible without code edits:

| Variable | Default | Meaning |
|---|---|---|
| `LLMOPS_DTYPE` | `float32` | `bfloat16` won on this Zen 4 host (AVX512-BF16) |
| `LLMOPS_PREFIX_CACHING` | off | `1` enables prefix caching |
| `LLMOPS_SPECULATIVE` | off | `ngram` enables prompt-lookup speculative decoding |
| `LLMOPS_KV_MB` | `256` | Explicit KV cache budget (see above) |
| `LLMOPS_MAX_NUM_SEQS` | `8` | Max concurrent sequences per engine |
| `LLMOPS_MAX_MODEL_LEN` | `0` (auto ≤512) | Context cap |
| `OMP_NUM_THREADS` | unset | `2` matched the ~1.5-CPU quota (+5%) |
| `OTEL_TRACES_SAMPLER` / `_ARG` | always-on | `parentbased_traceidratio` / `0.1` for 10% sampling |

## Repository layout

```
app/          gateway.py (FastAPI), consumer.py (dispatch + Ray/vLLM),
              autoscaler.py, drift.py (Evidently), retrain_worker.py
              (LoRA + eval gates), otel_setup.py
scripts/      run_stack.py (infra/app processes), benchmark.py,
              baseline_compare.py (transformers vs vLLM vs llama.cpp),
              load_test.py, smoke_test.py, rollback.py, screenshots*.py
infra/        kafka/zk/prometheus configs, grafana-provisioning/
              (datasources + the 14-panel dashboard), ipv6_shim.c
evidence/     measured_summary*.md (one per phase) + raw benchmark JSON
ARCHITECTURE.md   design spec — read this before changing anything
```

Not in git (see `.gitignore`): model weights, the venv, vendored
binaries (Kafka/Grafana/Prometheus/Jaeger/JRE), runtime data and logs,
screenshots (they live in the written report). **No secrets exist in
this repository — there are no credentials to leak; services bind to
loopback and need no keys.**

## Quickstart

**Fresh machine / wiped VM: one command rebuilds everything**
(venvs, pinned infra binaries, the IPv6 shim, models and the W8A8
serving artifact) — see [REBUILD.md](REBUILD.md):

```bash
scripts/bootstrap.sh           # rebuild environment (idempotent)
scripts/bootstrap.sh --start   # rebuild + launch the Qwen stack
```

Prerequisites: Python 3.12, a JRE (Kafka), and the infra binaries
(Kafka 3.8.1, Prometheus, Jaeger, Grafana) placed under `infra/`
(layout described in `ARCHITECTURE.md`).

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
# Phase-1 all-in-one (toy model path):
./run_all.sh            # or: ./run_all.sh demo / ./run_all.sh stop
# Current stack (real model) is launched per-service with the env
# knobs above; scripts/run_stack.py starts the infra pieces.
.venv/bin/python scripts/smoke_test.py        # 6 end-to-end checks
.venv/bin/python scripts/benchmark.py --levels 1,2,4,8 --n 32 --rounds 3
.venv/bin/python scripts/baseline_compare.py  # engine comparison
.venv/bin/python scripts/rollback.py --list   # model rollback (MLflow)
```

UIs: Grafana `:3000` · Jaeger `:16686` · MLflow `:5000` ·
Prometheus `:9090` · gateway docs `:8000/docs`.

## Benchmark methodology (so the numbers mean something)

- Fixed prompt set (`scripts/benchmark.py`), greedy decoding, fixed
  token budget per phase; every level reports req/s, tok/s, p50/p95,
  and the queue/generation/TTFT/TPOT split from server-side features.
- Medians of 2–3 rounds. On a shared host, individual rounds
  occasionally run 3–5× slower (neighbour contention); medians reject
  them, and the raw rounds are kept in the JSON for inspection.
  `benchmark.py` also flags such rounds automatically
  (`suspected_contention`, req/s < 50% of the level median, ≥3 rounds)
  and reports clean medians beside the headline ones — regression
  test: `scripts/test_benchmark_outliers.py`.
- A/B comparisons change exactly one variable against a same-session
  control wherever the host allows it.

## Environment notes & gotchas (learned the hard way)

General (any machine):

- vLLM's async API needs `AsyncEngineArgs`, not `EngineArgs`.
- An offline `LLM()` with no KV budget tries to allocate ~6 GB of KV
  cache and fails on small machines — always set it explicitly.
- MLflow 3.x spawns ~10 job-runner processes (~2.4 GB) by default;
  `MLFLOW_SERVER_ENABLE_JOB_EXECUTION=false` turns that off.
- Evidently 0.7 requires pandas 2.x.
- ngram speculative decoding needs the `numba` package, which the
  vLLM CPU wheel does not pull in.
- A span created at *completion* time measures 0 µs: start the span
  at dispatch, carry it with the work item, end it when the work ends.

Specific to this sandbox (a gVisor-style overlay network):

- gRPC over IPv4 loopback never completes its handshake; Kafka, Ray
  and the JVM tools only work over native IPv6 loopback (`[::1]`),
  with an `LD_PRELOAD` shim (`infra/ipv6_shim.c`) rewriting Ray's
  IPv4 binds/connects. Ordinary HTTP and Python/Go services are
  unaffected. Details in `ARCHITECTURE.md`.
- Large downloads through the egress proxy get cut; resume with
  `curl -C -`.

## Limitations, honestly

- **CPU numbers are not GPU numbers.** The scheduling, batching and
  observability behaviour transfers; absolute throughput does not.
- The model is 135M parameters — chosen so a full train/serve/retrain
  loop fits in ~8 GB RAM. Conclusions about quantization and prefix
  caching are scale-dependent and are stated at this scale.
- Single node, single broker, SQLite stores: this is a reproduction
  for learning and demonstration, not a production deployment.
- Streaming cadence was investigated hop by hop (issue #2): the
  visible "silence, then a burst" at stream start was a per-request
  Ray queue-actor cold start (~0.8 s, up to ~7.8 s under engine load)
  blocking the actor's first queue put while vLLM aggregated the
  backlog. The stream server now leases pre-warmed queues from a
  pool, and warm-run measurements show client-side gaps matching
  actor production gaps within a few ms (max ≤ ~90 ms) — the
  remaining cadence is the engine's own step rhythm, not delivery
  merging. Evidence: `evidence/issue2_stream_cadence.json`.

## Status

Phases 1–4 complete: platform, real model, serving rewrite, and a
measured optimization campaign, including an incumbent-aware promotion
gate that has registered model versions v1–v4 in MLflow. Development
is tracked in GitHub issues from Phase 4 onward.
