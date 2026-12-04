# Resume evidence and performance plan

This repository is a local CPU reproduction, not a GPU benchmark or a production deployment. The measurements below are existing repository evidence and have not been rerun on this machine. Use first-person claims only for work you actually performed or can substantiate.

## Resume bullets (English)

Fresh local CPU experiment, 2026-12-04 (see `evidence/local_cpu_thread_comparison.md`):

- Tuned CPU inference threading for a Ray/vLLM serving pipeline, increasing output throughput by 37% (44.05 to 60.38 tokens/s at concurrency 4) versus a one-thread baseline; verified the two-thread configuration across repeated benchmark rounds.

These are controlled local measurements with SmolLM2-135M, not GPU or production results. The two-thread configuration already existed; this work measured and validated it.

Another option, only if the offline workload and small quality check are clear in discussion (see `evidence/synthetic_quantization_demo.md`):

- Quantized a 135M-parameter language model to W8A8 for CPU inference, reducing weight-file size by 39% and improving fixed-work offline throughput by 64% (95.4 to 156.6 tokens/s); both models passed 9 of 12 deterministic tasks.

This is not an end-to-end serving result or a lossless-accuracy claim; forced-length output texts differed on all eight compared prompts.

Previously recorded repository experiments (not independently rerun in the same configuration):

- Improved CPU LLM inference throughput by 46% (58.2 to 84.7 tokens/s at concurrency 8) through speculative decoding, thread tuning, and trace sampling in a Ray/vLLM serving pipeline; evaluated with 32 requests across three rounds.
- Reduced median time to first token by 63% (1,426 to 525 ms) for requests sharing a ~450-token system prompt by enabling vLLM prefix caching in a controlled CPU benchmark at concurrency 4.
- Built an asynchronous FastAPI/Kafka inference gateway with OpenTelemetry tracing, Prometheus/Grafana dashboards, and Evidently drift detection; added admission control and evaluated burst handling and latency tradeoffs.

## Evidence and caveats

- `evidence/measured_summary_phase4.md`, `evidence/benchmark_results_phase4.json`, and `evidence/measured_summary_phase3.md`: peak throughput uses SmolLM2-135M, CPU, concurrency 8, n=32, three rounds, median; the improvement is for the combined configuration, not solely speculative decoding.
- `evidence/measured_summary_phase4.md`: prefix caching comparison used a ~450-token shared prompt, concurrency 4, n=16; short shared prefixes did not improve TTFT. Avoid generalizing to arbitrary prompts.
- `evidence/issue10_burst_test.json`: burst admission comparison completed 40/40 before and 16/40 after, with 24 HTTP 429 responses after. The p95 decrease is conditional on admitted requests, not an across-the-board service improvement.
- GPU throughput, production-scale reliability and OOM prevention are not established by the CPU reproduction. Do not claim these without separate evidence.

## Proposed fresh benchmark

1. Run a smoke request and confirm model, engine version, CPU instruction support, worker readiness and all relevant services.
2. Fix workload, input/output token counts, request concurrency and engine settings; warm the model; run at least three rounds and save raw results for each arm.
   Set `LLMOPS_CACHE_SIZE=0` on the gateway: the benchmark repeats prompts and the response cache otherwise turns inference requests into cache hits. The benchmark now aborts on a reported hit.
3. Compare one change at a time: speculative decoding off/on, prefix caching off/on for both long and short shared prefixes, and thread count. Report throughput, p50/p95 latency, TTFT/TPOT, success and rejection rates, memory, and output agreement.
4. Re-run the baseline after each treatment to detect machine load or thermal drift; report host and model details. CPU results do not imply GPU results.
