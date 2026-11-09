# Phase 2 measured results — 2026-11-08 (all local, CPU-only, $0)

## Real model from Hugging Face
- HuggingFaceTB/SmolLM2-135M-Instruct downloaded via huggingface_hub
  (model.safetensors 269,060,552 bytes; LlamaForCausalLM, 30 layers,
  hidden 576, 9 heads / head_dim 64, 3 KV heads, vocab 49,152).
- Standalone vLLM CPU check: engine load 68.3 s; 2 prompts generated
  in 11.4 s. Sample outputs (real, correct English):
  - "The capital of France is Paris."
  - "A queue is a linear data structure that follows the FIFO
    (First-In-First-Out) principle, ..."
- Registered in MLflow as `llmops-smollm2` version 1 (run
  5cd5ba82aa034c5d959af49094654d39).

## Full-stack smoke test
- scripts/smoke_test.py: all 6 health checks PASS; end-to-end request
  through gateway -> Kafka -> consumer -> Ray/vLLM -> sqlite completed
  in 106.3 s cold (engine load included), output "The capital of
  France is Paris."

## Inference benchmark (scripts/benchmark.py, 16 prompts per level,
## fixed single replica, greedy decoding, max 64 output tokens)
| concurrency | ok | wall s | req/s | tok/s | p50 s | p95 s | p99 s |
|---|---|---|---|---|---|---|---|
| 1 | 16/16 | 87.51 | 0.183 | 8.09 | 6.09 | 8.12 | 10.20 |
| 2 | 16/16 | 61.17 | 0.262 | 11.57 | 8.18 | 10.20 | 10.21 |
| 4 | 16/16 | 37.80 | 0.423 | 18.73 | 8.23 | 11.21 | 11.22 |
| 8 | 16/16 | 40.12 | 0.399 | 17.65 | 20.88 | 21.19 | 21.79 |
- Throughput peaks at concurrency 4 (0.423 req/s, 18.7 tok/s) and
  saturates: at concurrency 8 the single actor serializes batches, so
  p50 latency jumps to ~21 s while throughput slightly declines —
  the classic single-replica saturation curve.
- Perf split is recorded per request in the features table
  (queue_wait_ms, gen_ms, output_tokens) and exposed as Prometheus
  histograms (inference_queue_wait, inference_generation_time,
  inference_tokens_per_second, inference_output_tokens_total);
  sample warm row: queue_wait 10.38 s / generation 7.95 s at
  concurrency 8. Grafana dashboard grew from 8 to 12 panels.

## Drift -> retrain -> eval gate -> promote (full loop, Kafka-triggered)
- Shifted traffic: 24 cooking/gardening prompts via load_test --shift.
- Evidently on 92 real feature rows: drift_detected=true,
  drift_share=0.75 (3/4 columns); trigger published to
  retraining.triggers and consumed by the retrain worker.
- LoRA fine-tuning (peft r=8, alpha=16, target q/v proj; trainable
  params 460,800 = 0.34% of the model): 30 steps on 72 shifted-corpus
  lines, ~0.9-2.0 s/step, 41-93 tokens/s, process RSS ~1.0-1.4 GB.
  Per-step loss / step time / tokens-per-sec / RSS logged to MLflow
  (run bd24d86b75c7482387649cd2842218b6). Loss series is noisy at
  batch=4 lines (first step 6.88; range ~6.3-9.6).
- Eval gate: perplexity on 8 held-out shifted lines — base 266.44 ->
  retrained 259.10 -> gate PASSED (promote only on improvement).
- Promoted: registered `llmops-smollm2` version 2, saved
  models/smollm2-135m-instruct-v2, active_model.txt switched, consumer
  rebuilt its pool; smoke test on v2 PASS (72.2 s cold), output for
  "Give one tip for cooking rice perfectly." -> "One tip for cooking
  rice perfectly is to use a rice cooker that has a high heat
  setting. ..." with model_version=smollm2-135m-instruct-v2 recorded.

## Environment findings added in phase 2
- MLflow 3.x server by default spawns ~10 huey_consumer job processes
  (~2.4 GB RSS) which starved the vLLM engine on this 8 GB box (Ray
  OOM-killed actor workers). Fix: MLFLOW_SERVER_ENABLE_JOB_EXECUTION
  =false (+ periodic tasks off) -> 0 huey processes, server ~200 MB.
- Ray's OutOfMemoryError added to the consumer's dead-actor detection
  (alongside EngineDead/ActorDied) so a memory-killed actor is
  replaced automatically.
- During retraining the consumer was paused deliberately to give the
  training job memory headroom (single 8 GB box); the Kafka trigger
  path itself is unchanged.
- scripts/rollback.py switches serving to any local model version
  (writes active_model.txt + reload flag) — the manual counterpart of
  automatic promotion.
