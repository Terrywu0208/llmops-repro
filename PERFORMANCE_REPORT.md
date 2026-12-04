# Local CPU Performance and Reproduction Report

Date: 2026-12-04 (America/Los_Angeles). This report records experiments on
one local CPU host. It does not report GPU or production results.

## Summary

| Experiment | Baseline | Comparison | Result and scope |
|---|---:|---:|---|
| SmolLM2-135M W8A8, offline vLLM | 95.41 output tokens/s | 156.63 output tokens/s | **+64.2%** versus repeated baseline; fixed generation work |
| SmolLM2 weight file | 269,060,552 bytes | 163,226,688 bytes | **39.3% smaller on disk**; not runtime RAM |
| Gateway throughput, CPU threads | 44.05 output tokens/s, 1 thread | 60.38 output tokens/s, 2 threads | **+37.1%** at concurrency 4; A/B/A order |
| Gateway client p50 latency | 4.08 s, 1 thread | 3.07 s, 2 threads | **24.8% lower**; one-second polling limits precision |
| Qwen2.5-1.5B weight file | 3,087,467,144 bytes | 1,778,583,864 bytes | **42.4% smaller on disk** after W8A8 |

The offline and gateway numbers come from different workloads and cannot
be added together. The two-thread setting already existed in the repository;
the experiment validated that configuration on this host.

## Host and serving configuration

- Intel Core Ultra 7 355; 8 logical CPUs visible to WSL2; CPU-only.
- Linux 6.18.58.1-microsoft-standard-WSL2; Docker Engine 29.1.3.
- vLLM 0.33.0 CPU, Ray 2.60.0, PyTorch 2.14.0+cpu, float32 compute.
- Tests shared the host with local platform services; the machine was not
  isolated. Results are medians of three rounds, not confidence intervals.

## W8A8 fixed-work engine benchmark

The original SmolLM2-135M model and its W8A8 artifact were measured in
separate vLLM processes, with two OMP/MKL threads, four maximum concurrent
sequences, 128 MiB KV cache, prefix caching disabled, greedy decoding, and
one warmup. Each of eight fixed prompts generated exactly 32 tokens per
round, with EOS ignored; each round therefore generated 256 tokens. Runs
were ordered original, W8A8, original again.

| Model | Round 1 | Round 2 | Round 3 | Median |
|---|---:|---:|---:|---:|
| Original, initial | 94.59 | 95.09 | 90.27 | 94.59 tokens/s |
| W8A8 | 156.63 | 160.18 | 146.64 | 156.63 tokens/s |
| Original, repeat | 100.45 | 95.31 | 95.41 | 95.41 tokens/s |

See the raw files for unrounded values. These numbers measure an offline engine,
not the FastAPI/Kafka service. Exact output text differed on all eight
forced-length prompts. With normal EOS handling, both models passed the same
9 of 12 deterministic tasks; this small suite does not establish equivalent
quality. The W8A8 recipe selected llmcompressor's **data-free** pipeline;
although a synthetic corpus was supplied, the logs do not establish that it
was used for calibration.

Raw data: [original](evidence/smollm2_base_fixed_offline.json),
[W8A8](evidence/smollm2_w8a8_fixed_offline.json),
[original repeat](evidence/smollm2_base_fixed_repeat_offline.json),
[original task results](evidence/smollm2_base_vllm_tasks.json), and
[W8A8 task results](evidence/smollm2_w8a8_vllm_tasks.json).
Method and limitations: [quantization evidence](evidence/synthetic_quantization_demo.md).

## End-to-end gateway thread benchmark

The request path was FastAPI → Kafka → Ray → vLLM, with the gateway's
exact-match response cache disabled. Each concurrency-4 round sent eight
fixed prompts; each setting ran three rounds after a warmup. OMP and MKL
thread counts were changed together. All requests succeeded. Sequence:
two threads, one thread, then two threads again.

| Setting | Median output tokens/s | Median requests/s | Median client p50 |
|---|---:|---:|---:|
| 2 threads, initial | 60.45 | 0.981 | 3.07 s |
| 1 thread | 44.05 | 0.715 | 4.08 s |
| 2 threads, repeat | 60.38 | 0.980 | 3.07 s |

Output tokens were counted by retokenizing returned text, rather than by
the engine's internal counter. The client polls at one-second intervals;
small rounds and coarse polling limit latency precision and generalization.
Raw rounds and further details are in [thread comparison evidence](evidence/local_cpu_thread_comparison.md).

## Qwen and retraining checks

Qwen2.5-1.5B W8A8 loaded in an isolated CPU process and successfully
answered a request through the full FastAPI → Kafka → Ray → vLLM path.
Its offline fixed-work benchmark measured 38.62 tokens/s median; it was not
compared with unquantized Qwen. See [Qwen evidence](evidence/qwen_local_reproduction.md).

The drift → Kafka → LoRA → evaluation → MLflow workflow was exercised with
explicitly synthetic data in an isolated model/data directory. Synthetic
held-out perplexity changed from 567.14 to 386.80 and the candidate matched
the base on 10 of 12 deterministic tasks. These are demonstration results,
not production accuracy or business outcomes. The original project training
corpora were not present. See [synthetic retraining evidence](evidence/synthetic_retrain_demo.md).

## Reproducing

See [REBUILD.md](REBUILD.md) for the installed Compose setup, the separate
CPU quantization environment, and model switching. The gateway benchmark is
`scripts/benchmark.py`; set `LLMOPS_CACHE_SIZE=0` on the gateway before
measuring inference and supply the served model's tokenizer with
`--tokenizer-dir`. The benchmark rejects responses marked as cache hits.
The offline fixed-work comparison uses `scripts/benchmark_quant_offline.py`;
the task comparison uses `scripts/evaluate_quant_tasks.py`. Model weights,
runtime state, and synthetic data are intentionally excluded from Git.
