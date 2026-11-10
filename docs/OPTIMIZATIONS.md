# Optimization Log — every method tried, what the data said, and the decision

This is the project's complete optimization record: directions pursued,
directions rejected, and the measured evidence for each. It is kept
current as a rule — every optimization issue closes by adding or
updating its entry here. Numbers are medians from the cited evidence
files; conditions differ between entries (model, topology, workload),
so compare within an entry, not across entries.

## Serving performance

| # | Method / direction | Problem it attacks | Measured result | Decision |
|---|---|---|---|---|
| P3 | Engine baselines (transformers fp32 / vLLM fp32 / llama.cpp F16, 135M, offline) | Know what the runtime itself is worth before tuning | 5.47 / 8.90 / 43.5 tok/s single-stream | vLLM chosen as the serving engine |
| P3 | bf16 dtype + prefix caching (135M serving) | fp32 wastes CPU compute and memory bandwidth | conc 8: 0.916 req/s, 58.2 tok/s, TTFT 316 ms, TPOT 98 ms | Adopted |
| P4 | Thread tuning (OMP_NUM_THREADS=2) | Thread oversubscription on a ~1.5-core box | 31.4 → 32.9 tok/s (+5%) | Adopted |
| P4 | Quantization for SPEED at 135M (llama.cpp Q8_0 / Q4_K_M) | Hypothesis: smaller weights = faster decode | Size −47% / −61%, speed unchanged; Q4 quality degraded (0/8 exact-match vs F16) | **Rejected for speed** — at 135M, quantization buys memory, not speed. (An early estimate claiming otherwise was corrected in writing.) |
| P4 | Speculative decoding, n-gram prompt-lookup (135M) | Decode-bound TPOT | Offline +72%; serving conc 4: 32.9 → 58.3 tok/s (+77%), TPOT 85 → 48 ms | Adopted (135M profile) |
| P4 | Trace sampling 100% → 10% (parent-based ratio) | Observability overhead on the hot path | 58.3 → 60.9 tok/s (+4.5%); ~3 traces kept per 32 requests | Adopted |
| P4 | Prefix caching re-test with a realistic workload (~450-token shared system prompt) | Phase 3's short-prefix test showed no effect — was the feature useless or the workload wrong? | TTFT 1426 → 525 ms (−63%) with the shared prompt; no effect with ~15-token prefixes | Adopted; lesson recorded: the workload decides, both measurements were correct |
| P4 | Combined Phase-4 configuration | — | conc 8: 1.363 req/s, 84.7 tok/s, TTFT 240 ms, TPOT 66 ms (+46% vs Phase 3) | Shipped as the 135M profile |

## Reliability & correctness of the serving path

| # | Method / direction | Problem | Measured result | Decision |
|---|---|---|---|---|
| R1-2 | Pre-warmed Ray Queue pool for streaming (issue #2) | Each stream's first token paid a ~0.8 s queue-actor cold start; tokens arrived in bursts | Max inter-delta gap after warm pool ≤ ~89 ms | Adopted |
| R2-7 | At-least-once Kafka offset commits (commit only after result persisted) | Crash lost in-flight requests silently | Crash test: 0/10 recovered before → 10/10 after (redelivery + idempotent writes) | Adopted |
| R2-8 | Engine warmup before pool admission | First request paid the full engine build | Cold first request 136.6 s → 2.2 s once the pool admits only warmed actors | Adopted |
| R2-9 | Stream disconnect → vLLM abort + bounded queue puts | Disconnected clients left orphan generations running 300 s+ | Orphan stopped at 25 tokens / 1.2 s after the fix | Adopted |
| R2-10 | Gateway admission control (inflight cap + 429/Retry-After) | Bursts degraded everyone equally; no backpressure | Burst median latency 61.0 s → 28.6 s | Adopted |
| R3-15 | DLQ + per-generation timeout + graceful drain | Poison requests retried forever; SIGTERM dropped in-flight work | Poison → DLQ after 3 attempts; timeouts terminate at the deadline; drain completed 6/6 in-flight before exit | Adopted |

## Model, quality gates & promotion

| # | Method / direction | Problem | Measured result | Decision |
|---|---|---|---|---|
| R1-1 | Eval-gate tolerance from paired bootstrap CIs | A fixed 2% gate tolerance was a guess | Bootstrap CIs ±1.11% / ±1.24% on the eval sets; tolerance policy derived from them | Adopted |
| R3-17 | Task-level eval gate (12 deterministic tasks) on top of perplexity gates | Perplexity cannot see task regressions | SmolLM2 base passes perplexity-style checks but scores 9/12 tasks (fails translation, colour, counting formats); Qwen candidates 12/12 | Adopted as gate 4 (ANDed with the perplexity gates) |
| R3-16 | Canary promotion (crc32 cohort split, error/p95 guardrails, auto-rollback) | Full pool rebuilds put 100% of traffic on an unproven model | Healthy candidate promoted after 18 outcomes, 0 errors, p95 1.48 s vs stable 2.30 s; broken candidate rolled back at warmup before serving anything | Adopted |
| R3-19 | Model upgrade 135M → Qwen2.5-1.5B-Instruct | 135M quality ceiling | W8A8 serving conc 4: 26.4 tok/s, TTFT 522 ms, TPOT 112 ms (~2.2× slower per token for 11× parameters) | Adopted as the production lineage |
| R3-19a | Serve the 1.5B in bf16 | Better quality than quantized | **Impossible on this host**: 2.88 GiB checkpoint vs 3.59 GiB free at load — OOM | Rejected (hardware) |
| R3-19b | W8A16 quantization for serving | Keep near-bf16 quality at half the size | vLLM CPU has **no WNA16 kernel** — the artifact loads nowhere | Rejected (dead end, do not retry) |
| R3-19c | vLLM default multiprocess topology for the 1.5B | Standard deployment shape | Worker OOM-killed during the post-load profiling transient on a ~6.4 GB host | Replaced by the in-process engine (sync LLMEngine + uni executor inside the Ray actor) — same continuous batching, one less process boundary |

## Platform & process

| # | Method / direction | Problem | Measured result | Decision |
|---|---|---|---|---|
| R2-11 | pytest suite + CI | Regressions were found by hand | 42 tests green (gate, canary, task-eval, dispatch policies + benchmark stats) | Adopted |
| R3-14 | Reproducible rebuild package (pinned requirements, bootstrap.sh, REBUILD.md, run_stack profiles) | VM replacements wiped the stack; recovery was folklore | Full rebuild from bootstrap verified, incl. the quant venv and idempotent shim build | Adopted |
| R3-18 | Migrate the actor pool to Ray Serve | Framework-managed replicas/autoscaling | Spike: conc 4 +15% for Serve (86.5 vs 75.5 tok/s), conc 1 tied; but Serve replaces only the pool+relay — Kafka offsets, DLQ, gates and canary live outside it either way | **Rejected for now** — benefit does not cover migration cost on a single node; revisit if the deployment goes multi-node |
| R3-18a | (Spike by-product) hand-rolled engine driver loop | — | A blocking 50 ms queue poll capped the engine step rate and made the replica 2.5× slower; the bottleneck was my loop, not the framework | Lesson recorded in the spike evidence |

## Round 4 — bottleneck hunt (in progress)

| # | Method / direction | Problem | Measured result | Decision |
|---|---|---|---|---|
| R4-24 | Concurrency scaling curve + KV/sequence-limit tuning (issue #24) | The 1.5B profile's knee was unknown; its limits were OOM-avoidance guesses | Knee exactly at max_num_seqs=4 (10.1 → 17.2 → 27.8 tok/s at conc 1/2/4); conc 6 flat with worse latency; conc 8 unstable (round collapse 0.514 → 0.063 req/s). seqs=6 + KV 192 MB warmed, then the actor died under conc-8 load and replacements death-looped | Profile unchanged — the binding constraint is **host memory headroom**, not KV size or the sequence cap; excess concurrency belongs in admission control |
| R4-21 | Speculative decoding on the 1.5B profile (issue #21) | TPOT 112 ms — decode dominates serving cost | **~4.3× SLOWER** at conc 4 (6.2 vs 27.8 tok/s) and ~2.7× slower at conc 1; mean acceptance length 1.83–2.00 of 6 verified positions — prompt-lookup drafts almost never match free-form answers, and on CPU every rejected draft costs a full forward position | **Rejected** — the +77% at 135M does not transfer; the technique is workload- and scale-dependent. Profile unchanged |
| R4-22 | Prefill-budget sweep under a mixed workload (issue #22) | Long prompts prefill across steps and stall everyone's decode; the 512-token budget was picked mid-firefight | Monotonic as predicted (clean round): short p50 6.0 s @256 vs 7.3 s @512 vs 10.4 s @1024; longs unchanged (decode-dominated); makespan best @256 | **Adopted 256** in the qwen profile. Side finding: concurrent-stream bursts OOM the engine via queue-actor sprawl — relay stall timeout shipped as the fix |
| R4-23 | Length-aware dispatch (shortest-prompt-first + aging) + admission window aligned to engine concurrency (issue #23) | FIFO lets a 20-token request wait behind 512-token generations; and with admission 32 ≫ engine seqs 4, requests actually waited inside vLLM's FCFS queue where no reordering is possible | Back-to-back clean rounds: short p50 7.1–7.8 s vs 9.8 s FIFO (−27%), short p95 −14%, makespan −11%, longs unaffected; priority arm consistent across rounds | **Adopted** — `app/dispatch_policy.py` is the default policy and the qwen profile sets LLMOPS_MAX_INFLIGHT=4 |

## How to use this in an interview

- **"What didn't work?"** — quantization-for-speed at small scale, W8A16 (no
  kernel), bf16 serving (OOM), Ray Serve migration (not worth it yet),
  raising concurrency limits (memory headroom). Each has numbers.
- **"How do you decide?"** — every entry follows the same loop: hypothesize,
  measure both arms under the same workload, keep the evidence file, and let
  the data pick. Two early estimates of mine were wrong (quantization speed,
  prefix caching with the wrong workload) and were corrected by re-measuring,
  not by arguing.
- **"What is the bottleneck now?"** — decode TPOT on CPU (issue #21), then
  prefill/decode interference (issue #22); the scaling ceiling is host RAM
  (issue #24), which is why admission control matters more than engine knobs
  on this box.
