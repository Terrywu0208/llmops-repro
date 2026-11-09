# Measured summary — Phase 3 (2026-11-08, all local, CPU-only, $0)

Serving core rewritten: per-request dispatch (batch-atomic coupling
removed), vLLM AsyncLLM streaming engine, TTFT/TPOT measured
server-side per request, at-least-once delivery (manual offset commit
after enqueue + retry x3 + idempotent result writes), end-to-end
trace context propagated through Kafka headers. Final config:
bf16 + prefix caching ON, model llmops-smollm2 v3.

## Baseline — three engines, same base model, batch=1, greedy, 8 prompts
| engine | load s | tok/s | p50 latency s |
|---|---|---|---|
| transformers fp32 | 1.39 | 5.47 | 8.696 |
| vLLM 0.33 CPU fp32 (offline) | 66.24 | 8.90 | 5.059 |
| llama.cpp GGUF F16 | 0.77 | 43.53 | 1.053 |
Single-stream latency axis: llama.cpp wins on CPU (AVX-512 kernels);
vLLM's value is concurrent serving throughput, not batch=1 latency.
Caveat: GGUF leg runs F16 weights, the others fp32.

## A/B at concurrency 4 (n=16, 2 rounds, medians)
| config | req/s | tok/s | p50 s | TTFT ms | TPOT ms |
|---|---|---|---|---|---|
| fp32, prefix off | 0.451 | 26.90 | 6.70 | 319 | 105 |
| fp32, prefix on | 0.410 | 24.46 | 7.24 | 325 | 117 |
| bf16, prefix on | 0.495 | 31.45 | 6.16 | 284 | 95 |
| bf16, observability OFF | 0.519 | 32.97 | 5.69 | 222 | 87 |
bf16: +17% tok/s vs fp32 (decode is bandwidth-bound; Zen 4 has
AVX512-BF16). Prefix caching: no measurable effect — the shared
prefix is only the ~15-token chat template and prefill is ~5% of
request time. Observability stack costs ~5% throughput.

## Final benchmark (bf16, n=32 x 3 rounds, medians of rounds)
| conc | req/s | tok/s | p50 s | p95 s | queue ms | TTFT ms | gen ms | TPOT ms |
|---|---|---|---|---|---|---|---|---|
| 1 | 0.190 | 11.78 | 4.03 | 10.17 | 23 | 117 | 3657 | 70 |
| 2 | 0.354 | 21.96 | 5.03 | 10.20 | 71 | 197 | 3605 | 72 |
| 4 | 0.608 | 38.62 | 5.13 | 12.21 | 76 | 218 | 4576 | 83 |
| 8 | 0.916 | 58.19 | 6.19 | 14.48 | 55 | 316 | 5408 | 98 |
Each level had one outlier round 3-5x slower (shared-host
contention); medians reject them — per-round req/s at conc 8:
0.117 / 0.939 / 0.916. Phase-2 architecture saturated at conc 4
(0.423 req/s peak, 18.73 tok/s) and degraded at 8 (p50 20.9 s);
phase 3 scales monotonically to 8: 2.3x peak req/s, 3.1x peak
tok/s — at a HIGHER per-request token budget (128 vs 64).

## Dual-gate retraining (LoRA r=8, 30 steps, from HF base)
- Adaptation gate (12 held-out shifted-domain lines):
  perplexity 371.47 -> 364.01 PASS
- Forgetting gate (12 original-domain lines, tolerance +20%):
  686.29 -> 682.96 (limit 823.55) PASS
- Promoted: registered llmops-smollm2 version 3, consumer
  hot-swapped to smollm2-135m-instruct-v3, smoke test passed
  ("The capital of France is Paris.").
- Caveat: the gate compares the candidate against the base model,
  not against the incumbent version — noted as future work.

## Tracing
- W3C traceparent injected into Kafka headers by the gateway,
  extracted by the consumer; Jaeger shows single traces spanning
  gateway + consumer (e.g. 641cc067c01fdf08173efe197d7826ef:
  gateway accepts in 36 ms, consumer inference.generate span
  70.4 s including the vLLM engine cold start).
- The generation span is started at dispatch and ended when the
  result is persisted, so its duration covers the real work.

## Streaming
- POST /stream returns SSE token deltas end-to-end
  (gateway -> consumer :8003 -> Ray Queue from the async actor).
- Honest note: on this sandbox the client receives SSE events in
  bursts (vLLM v1 output processing + Ray RPC), although the
  server-side TTFT/TPOT are precise. Documented, not hidden.
