# Résumé evidence index — local CPU experiments

All measurements below are from the local CPU reproduction on 2026-12-04.
The structured [consolidated JSON](resume_evidence_consolidated.json) is a
derived index assembled from the original files and local file-size checks;
it is not the raw benchmark output itself.

## Machine

Intel(R) Core(TM) Ultra 7 355. WSL2 reported **8 logical CPUs**, one thread
per reported core, on x86-64. This is the count exposed to WSL; it is not an
independent verification of the physical core count of the whole PC. The
experiments were CPU-only; no GPU claim is supported.

## 1. 156.6 tokens/s and 39% smaller weights

Model: SmolLM2-135M-Instruct, vLLM CPU, 2 OMP/MKL threads, maximum 4
concurrent sequences. Eight fixed prompts generated 32 tokens each per round;
EOS was ignored. Each arm ran **three rounds, summarized by the median**,
in original → W8A8 → original order.

| Arm | Raw round tokens/s | Median tokens/s | `model.safetensors` bytes |
|---|---|---:|---:|
| Original, initial | 94.59347, 95.08587, 90.26675 | 94.59 | 269,060,552 |
| W8A8 | 156.62801, 160.18434, 146.63640 | 156.63 | 163,226,688 |
| Original, repeat | 100.45015, 95.31420, 95.41057 | 95.41 | 269,060,552 |

The W8A8 median is 64.2% higher than the repeated original median; the
weight file is 39.3% smaller. The raw benchmark JSON files record the
individual outputs and token rates, **not file sizes**. File sizes above were
checked from the local artifacts and recorded in the derived index.

Raw files: [original](smollm2_base_fixed_offline.json),
[W8A8](smollm2_w8a8_fixed_offline.json),
[original repeat](smollm2_base_fixed_repeat_offline.json).
Method and limitations: [quantization evidence](synthetic_quantization_demo.md).
This is offline fixed-work throughput, not gateway throughput. Output text
was not identical on 8/8 prompts; do not describe quantization as lossless.

## 2. Synthetic held-out perplexity

The isolated MLflow run `7a8ba66199484d6ab2f1eb98b8f03bdf` reports base
perplexity **567.14** and candidate perplexity **386.80** on **32 shifted
held-out lines**, a 31.8% reduction. The corpus is synthetic and does not
represent customer data or a business result. The separate original-domain
forgetting evaluation used 40 lines.

Evidence: [MLflow run API response](synthetic_retrain_mlflow_run.json),
[selected raw container log lines](synthetic_retrain_run.log), and
[methodology](synthetic_retrain_demo.md). The log is a filtered extraction
from the container output, including two distinct demo runs; use the run ID
above for the 567.14 → 386.80 result.

## 3. 10/12 task comparison

In that same LoRA retraining run, **base: 10/12; candidate: 10/12**.
Both values are present in the MLflow API response (`task_base_passed`,
`task_candidate_passed`, `task_total`) and on the same task-suite line in
the filtered container log linked above. The original run used the project's
Transformers-based evaluation path.

The separate **9/12 versus 9/12** measurement compares the original model
against its W8A8 version using vLLM. It is a different evaluation pair and
execution path: [base vLLM tasks](smollm2_base_vllm_tasks.json) and
[W8A8 vLLM tasks](smollm2_w8a8_vllm_tasks.json). Do not mix these results.

## 4. Gateway measurement

For the repeated two-thread end-to-end gateway run at concurrency 4:
**0.980 requests/s**, median client **p50 3.07 s** and **p95 5.09 s**;
three rounds of eight requests each, all 24 successful. The gateway response
cache was disabled. [Raw per-round JSON](bench_local_omp2_repeat.json) and
[comparison methodology](local_cpu_thread_comparison.md).

The benchmark polls once per second and the sample is small, so these
latencies are coarse measurements, not precise production SLOs. It measures
the FastAPI → Kafka → Ray → vLLM request path, not gateway-only overhead.
