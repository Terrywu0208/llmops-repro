# Local CPU thread comparison — 2026-12-04

This is a small exploratory benchmark of the installed platform on this
machine. It compares the existing 2-thread setting with a 1-thread control;
it does not establish a GPU or production-scale result.

## Setup

- Intel Core Ultra 7 355, 8 logical CPUs visible to WSL2; CPU-only inference,
  Linux 6.18.58.1-microsoft-standard-WSL2, Docker 29.1.3.
- SmolLM2-135M-Instruct, vLLM 0.33.0+cpu, Ray 2.60.0, Torch 2.14.0+cpu;
  float32, one Ray actor, prefix caching enabled, speculative decoding off,
  max 4 sequences, 128 MiB KV cache.
- Gateway exact-match response cache disabled (`LLMOPS_CACHE_SIZE=0`),
  same eight prompts, default generation limit, concurrency 4, one warmup,
  three rounds of eight requests; OMP and MKL thread counts set together.
  All requests succeeded. Each round returned 493 retokenized output tokens.
- Order: 2 threads, 1 thread, then 2 threads again. The benchmark client ran
  in the consumer container; Kafka, MLflow and the observability services
  remained running. Other host workloads were not isolated.

## Results

| Setting | Output tokens/s, median of rounds | Requests/s, median | Client p50 latency, median |
|---|---:|---:|---:|
| 2 threads, initial | 60.45 | 0.981 | 3.07 s |
| 1 thread | 44.05 | 0.715 | 4.08 s |
| 2 threads, repeat | 60.38 | 0.980 | 3.07 s |

The repeated 2-thread result is 37.1% higher throughput than the 1-thread
control, and client p50 is 24.8% lower. The comparison validates retaining
the repository's existing 2-thread setting; it is not a newly invented
engine optimization. Raw per-round data: `bench_local_omp2.json`,
`bench_local_omp1.json`, and `bench_local_omp2_repeat.json`.

The benchmark polls completed requests at one-second intervals and uses
only eight requests per round. This quantizes client-observed wall time and
latencies, and the small sample limits confidence; use larger rounds and
finer polling before presenting it as a general performance result. Token
throughput is calculated by retokenizing the returned text, not taken from
the engine's internal counter. Model output agreement is evidenced by equal
per-round token counts, not a byte-for-byte comparison of every response.
