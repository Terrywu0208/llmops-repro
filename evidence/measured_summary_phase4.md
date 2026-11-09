# Measured summary — Phase 4 (2026-11-08, all local, CPU-only, $0)

Final Phase-4 serving config: bf16 + prefix caching ON + ngram
speculative decoding + OMP_NUM_THREADS=2 + trace sampling 10%,
model llmops-smollm2 v4. All A/Bs at concurrency 4, n=16, 2 rounds,
medians, unless stated otherwise. Reference control (Phase-3 final
config, default threads): 31.4 tok/s, TPOT 95 ms.

## S16 Thread/quota tuning
OMP_NUM_THREADS=2 + MKL_NUM_THREADS=2 (aligning with the ~1.5 CPU
quota instead of 4 visible cores): 32.9 tok/s (+5%), TPOT 85 ms.
Small, free, kept.

## S14 Quantization (the estimate was wrong — measured instead)
Same prompts, batch=1, greedy. llama.cpp legs + vLLM bf16 offline:
| engine | size MB | tok/s | p50 s | agreement vs F16 |
|---|---|---|---|---|
| llama.cpp F16 | 270.9 | 47.71 | 0.906 | reference |
| llama.cpp Q8_0 | 144.8 | 48.78 | 0.918 | 5/8 exact, overlap 0.807 |
| llama.cpp Q4_K_M | 105.5 | 45.38 | 0.878 | 0/8 exact, overlap 0.342 |
| vLLM bf16 offline | 270.9 | 12.78 | 3.951 | n/a |
Quantization buys memory (-47% / -61%), NOT speed, at 135M scale on
this CPU: the working set is small, decode is not purely
weight-bandwidth-bound here, and Q4's dequantization cost eats the
savings while visibly degrading output agreement. The map's
estimate (TPOT -30..50%) is corrected by this measurement.
Side finding: vLLM's offline LLM() defaults to requesting ~6 GB of
KV cache and refuses to start on a busy 8 GB box; the platform's
explicit kv_cache_memory_bytes budget (256 MB) is what makes the
serving path robust. Also: ngram speculative decoding needs the
numba package, which the CPU wheel does not pull in.

## S15 Speculative decoding (ngram / prompt-lookup)
Offline sequential batch=1: 12.78 -> 22.0 tok/s (+72%).
Serving path at concurrency 4: 32.9 -> 58.3 tok/s (+77%),
req/s 0.529 -> 0.938, TPOT 85 -> 48 ms, TTFT 299 -> 188 ms.
The gain did NOT shrink at concurrency 4: with at most 4 sequences
in flight the forward pass is still under-amortized, so
draft-and-verify wins almost as much as at batch=1. Greedy
verification keeps outputs exact by construction.

## S17 Trace sampling (100% -> 10%)
Same config, OTEL_TRACES_SAMPLER=parentbased_traceidratio,
ARG=0.1 on gateway + consumer: 58.3 -> 60.9 tok/s (+4.5%).
Jaeger received ~3 traces for the 32-request benchmark window
(~10%) vs 32/32 at full sampling. Recovers part of the ~5%
observability cost measured in Phase 3; metrics and logs stay on.

## S18 Prefix caching, on a workload that can actually use it
Shared ~450-token system prompt + short unique question,
concurrency 4, n=16 (speculative decoding on for both legs):
| prefix caching | TTFT median | gen median | wall |
|---|---|---|---|
| ON | 524.9 ms | 3000 ms | 16.3 s |
| OFF | 1426.0 ms | 5550 ms | 86.6 s |
TTFT -63%. Phase 3's negative result (319 -> 325 ms) and this one
are both correct: with a ~15-token shared template there is
nothing to cache; with a real shared prefix the cache pays off in
TTFT and, under concurrency, in freed prefill compute.

## S19 Eval gate vs incumbent
retrain_worker now also evaluates the production incumbent on both
held-out sets; promotion requires the dual base gate AND
candidate <= incumbent x 1.02 (new domain) / x 1.05 (original).
Demonstration run (LoRA from base, incumbent = v3):
- candidate: new-domain 368.86, original 679.43
- incumbent v3: new-domain 364.01, original 682.96
- candidate is slightly WORSE than the incumbent on adaptation but
  inside the 2% tolerance (limit 371.29) -> full gate PASSED,
  registered as llmops-smollm2 version 4 and promoted.
Design note: with a strict <= rule this candidate would have been
rejected; the tolerance exists because perplexity on 12 lines is
noisy. Either way the decision is now auditable in MLflow
(ppl_incumbent_new / ppl_incumbent_orig / gate_incumbent_*).

## Final benchmark (Phase-4 config, n=32 x 3 rounds, medians)
evidence/benchmark_results_phase4.json — all levels all_succeeded.
| conc | req/s | tok/s | p50 s | TTFT ms | TPOT ms |
|---|---|---|---|---|---|
| 1 | 0.319 | 19.72 | 3.02 | 87 | 38 |
| 2 | 0.605 | 37.65 | 3.03 | 131 | 41 |
| 4 | 0.951 | 59.07 | 3.14 | 214 | 49 |
| 8 | 1.363 | 84.70 | 4.25 | 240 | 66 |
vs the Phase-3 final benchmark (identical methodology): peak
84.7 vs 58.2 tok/s (+46%), peak req/s 1.363 vs 0.916 (+49%),
conc-8 p50 4.25 vs 6.19 s, TPOT 66 vs 98 ms. Single-stream also
improved (19.7 vs 11.8 tok/s; TPOT 38 vs 70 ms) — speculative
decoding pays at every concurrency on this host. One conc-4 round
(0.297 req/s) was a shared-host contention outlier; the median
(0.951, rounds 0.951/0.981 beside it) rejects it, same documented
pattern as Phase 3.
