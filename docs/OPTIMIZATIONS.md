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

## Round 4 — bottleneck hunt

| # | Method / direction | Problem | Measured result | Decision |
|---|---|---|---|---|
| R4-24 | Concurrency scaling curve + KV/sequence-limit tuning (issue #24) | The 1.5B profile's knee was unknown; its limits were OOM-avoidance guesses | Knee exactly at max_num_seqs=4 (10.1 → 17.2 → 27.8 tok/s at conc 1/2/4); conc 6 flat with worse latency; conc 8 unstable (round collapse 0.514 → 0.063 req/s). seqs=6 + KV 192 MB warmed, then the actor died under conc-8 load and replacements death-looped | Profile unchanged — the binding constraint is **host memory headroom**, not KV size or the sequence cap; excess concurrency belongs in admission control |
| R4-21 | Speculative decoding on the 1.5B profile (issue #21) | TPOT 112 ms — decode dominates serving cost | **~4.3× SLOWER** at conc 4 (6.2 vs 27.8 tok/s) and ~2.7× slower at conc 1; mean acceptance length 1.83–2.00 of 6 verified positions — prompt-lookup drafts almost never match free-form answers, and on CPU every rejected draft costs a full forward position | **Rejected** — the +77% at 135M does not transfer; the technique is workload- and scale-dependent. Profile unchanged |
| R4-22 | Prefill-budget sweep under a mixed workload (issue #22) | Long prompts prefill across steps and stall everyone's decode; the 512-token budget was picked mid-firefight | Monotonic as predicted (clean round): short p50 6.0 s @256 vs 7.3 s @512 vs 10.4 s @1024; longs unchanged (decode-dominated); makespan best @256 | **Adopted 256** in the qwen profile. Side finding: concurrent-stream bursts OOM the engine via queue-actor sprawl — relay stall timeout shipped as the fix |
| R4-23 | Length-aware dispatch (shortest-prompt-first + aging) + admission window aligned to engine concurrency (issue #23) | FIFO lets a 20-token request wait behind 512-token generations; and with admission 32 ≫ engine seqs 4, requests actually waited inside vLLM's FCFS queue where no reordering is possible | Back-to-back clean rounds: short p50 7.1–7.8 s vs 9.8 s FIFO (−27%), short p95 −14%, makespan −11%, longs unaffected; priority arm consistent across rounds | **Adopted** — `app/dispatch_policy.py` is the default policy and the qwen profile sets LLMOPS_MAX_INFLIGHT=4 |

## Round 5 — inference hardening

| # | Method / direction | Problem | Measured result | Decision |
|---|---|---|---|---|
| R5-25 | End-to-end request deadlines (issue #25) | A request had no way to say "worthless after T": stale work queued behind long generations and burned engine slots nobody was waiting for, and its result row looked like any other completion | Verified live on the production profile: a 5 s-deadline request behind 4 long jobs was dropped at admission after 13.9 s queued (status `expired`); a 6 s-deadline long generation was aborted in flight at ~8 s (`error:DeadlineExceeded`); stream path refuses a past deadline with a single terminal SSE event and aborts mid-stream at the deadline (37 tokens, then `DeadlineExceeded`); `inference_expired_total{admission,inflight,stream}` all firing. Deadline-free and generous-deadline requests unchanged | **Adopted** — `deadline_seconds` on both gateway endpoints, converted once to an absolute `deadline_ts` (`app/deadline_policy.py`, 6 tests); expiry is terminal, never retried, never DLQ'd. Acceptance detail: evidence/issue25_deadline.json |
| R5-26 | Least-loaded actor routing (issue #26) | Round-robin is cost-blind: request costs differ by ~50× (10 vs 512 tokens), so rotation can pile work onto a busy actor while another idles | **No measurable effect on this topology.** Two-actor SmolLM2 A/B (6 longs + 8 dripped shorts, per-actor CPU measured from /proc): short p50 10.09 s (RR) vs 10.10 s (least-loaded), p95 17.62 vs 17.67, makespan 21.3 s both, actor CPU 9.9/10.0 s both. The shorts' latency staircase is set by the dispatcher admission window draining as longs complete — not by actor choice — and vLLM's in-engine batching serves an admitted short alongside longs. Routing only binds when actor loads genuinely desync (e.g. after a replacement) | **Kept as default anyway** — `app/routing_policy.py` LoadTable (6 tests), cohort chosen first then least-loaded within it, `LLMOPS_ROUTING=round_robin` restores legacy picks. Zero cost, strictly more information than rotation, protects the desync tail; but the honest hierarchy on this system is admission window (#23) ≫ in-engine batching ≫ routing. Evidence: evidence/issue26_routing.json |
| R5-27 | Token-budget admission (issue #27) | The dispatcher's in-flight bound was a request COUNT, but one slot can mean 20 tokens of work or 2,500 — the engine's real constraint (KV capacity) is denominated in tokens, so count-based admission admits unpredictable real work | Verified live with a forcing budget of 1024: two identical long requests (est. 569 tokens each) — only one admitted (gauge `inference_inflight_tokens` = 569 mid-run, count cap had 3 free slots), second completed at 27 s only after the first released its budget at 15 s. An oversized single request (est. 2,512 > budget) still completed in 18 s via the progress guarantee | **Adopted** — `app/budget_policy.py` (estimate = ceil(chars/4) + max_tokens; TokenBudget with progress guarantee; 5 tests incl. queue peek), count cap kept as the second bound. Qwen profile sets LLMOPS_TOKEN_BUDGET=4096, sized under the engine's 4,608-token KV capacity. Evidence: evidence/issue27_token_budget.json |
| R5-29 | Sampling parameters end-to-end (issue #29) | The API offered no sampling control at all: one hard-coded greedy sampler for every client | All verified live on the production profile: invalid inputs (temperature 3, top_p 0, non-string stop entry) → 422 at the gateway; seed=42 at temperature 0.8 twice → byte-identical outputs; stop=["."] truncated "Paris." to "Paris"; guided JSON schema {capital: string} → raw output parsed as {"capital": "Paris"} | **Adopted** — `app/sampling_policy.py` single normaliser (6 tests) shared by gateway (embeds the dict in the Kafka message / stream payload; validated BEFORE any admission state is taken) and actor (re-normalises defensively, builds SamplingParams incl. seed + StructuredOutputsParams). Defaults reproduce the old behaviour exactly. Structured outputs probed in vllm/sampling_params.py first — present and wired, not a documented gap. Evidence: evidence/issue29_sampling.json |
| R5-28 | Exact-match response cache at the gateway (issue #28) | Deterministic requests are pure functions of (model, prompt, params), yet every repeat — probes, client-timeout retries, fixed eval suites — paid full generation | Live: first submit generated for real; identical repeat returned `cached: true` with the result already completed, latency_ms 2.27 (vs seconds of generation), byte-identical output. A temperature=0.7 repeat bypassed the cache entirely. Flipping the active-model pointer made the same prompt MISS (and the version mismatch correctly blocked a poisoned store); restoring the pointer made it HIT again — promotion invalidation needs no protocol | **Adopted** — `app/cache_policy.py` (sha256 key over model version + prompt + max_tokens + sampling; LRU 128 / TTL 300 s defaults, env-tunable; 4 tests). Gateway-side, /generate path only (stream relays do not assemble outputs at the gateway). Lazy fill: completions are observed via /result. A sqlite failure on the hit path falls back to normal generation — the cache can never fail a request. Metrics gateway_cache_total{hit,miss,store}. Evidence: evidence/issue28_cache.json |
| R5-30 | torch.compile instead of enforce_eager (issue #30) | Every measurement so far ran eager; compile promises fused kernels and lower per-step overhead, at a warm-up cost this service pays on EVERY actor start (canary candidates, replacements, scale events) | Same-session A/B on the production profile: warm 90.9 s (eager) vs 153.6 s (compile, +69%); conc1 8.75 vs 7.38 tok/s (−16%) with TTFT 340 vs 588 ms (+73%); conc4 16.4 vs 18.5 tok/s (+13%) with TPOT 90 vs 82 ms; actor RSS identical (4.01 GB). Output token counts differed slightly (150 vs 131 — compiled numerics shift EOS timing), tok/s already normalises for that | **Rejected for this host/profile** — the compile win sits in batched decode, where this host is not bottlenecked, while the interactive single-request path loses on both throughput and TTFT and every restart pays +69% warm. `LLMOPS_ENFORCE_EAGER` knob added (default 1 = eager) so a bigger host can flip it without code changes. Evidence: evidence/issue30_compile.json |
| R5-31 | CPU thread sweep OMP/MKL 1/2/3/4 (issue #31) | The profile's OMP_NUM_THREADS=2 was picked in Phase 4 and never swept on the 1.5B profile; actor logs also show vLLM NUMA MEMBIND warnings, suggesting CPU placement matters here | Conc4 (2 rounds each): 1 thread 14.77 tok/s / TPOT 97.0 ms; 2 threads 16.47 / 87.6; 3 threads 16.45 / 89.8; 4 threads 16.45 / 87.7. RSS flat (3.93–4.01 GB), p50/p95 identical from 2 up | **Profile unchanged (2 is the knee)** — one thread starves the engine (−10%), anything past 2 is free but useless: the binding constraint is the host's 1.5 shared CPUs, not the thread pool. Oversubscription does not hurt measurably here, it just cannot help. Evidence: evidence/issue31_threads.json |
| R5-32 | KV cache probes: fp8 dtype + block_size 32 (issue #32) | KV capacity is this profile's scarcest resource (4,608 tokens at bf16); fp8 KV could double it if the CPU backend honours it, and block size trades prefix-sharing granularity against table overhead | fp8: the CPU backend genuinely uses it — actor log KV capacity **9,344 tokens vs 4,608** for the same 128 MB (2.03×); conc4 TPOT 92.2 vs 87.6 ms (~5% cost), clean-round walls equal (9.1–9.2 s), quality spot checks exact. block_size 32 on top: clean round identical to block 16 (7.1 s wall, TPOT 89 ms) — no measurable effect | **fp8 ADOPTED** (with the #27 token budget raised 4096 → 8192 to match the new capacity, same under-capacity margin logic); **block_size stays 16** (finer prefix granularity wins ties). Caveats recorded: fp8 KV shifts numerics slightly (EOS points moved, 131 vs 150 output tokens on the bench set), and several benchmark sessions tonight hit intermittent multi-minute host stalls in round 1 across UNRELATED configs — treated as shared-tenancy noise, never attributed to the variable under test; clean rounds reproduced tightly in every arm. Evidence: evidence/issue32_kv_probes.json |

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
