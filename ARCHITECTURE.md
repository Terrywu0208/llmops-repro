# LLMOps & Observability Platform — Local CPU Reproduction (SPEC, single source of truth)

Resume original (Terry_CV.pdf, Project Experience #1):
1. Event-driven LLMOps pipeline via Ray and vLLM, MLflow model registry; continuous in-memory batching to maximize GPU throughput and prevent OOM.
2. Full-stack observability: OpenTelemetry collection, Prometheus + Grafana + Jaeger distributed tracing, Evidently AI for hardware telemetry and ML data drift.
3. Async FastAPI + Kafka gateway decoupling ingestion; auto-scaling and trigger-based retraining for resilience under burst traffic.

Hard constraints: LOCAL ONLY, CPU ONLY (no GPU), ZERO COST (open-source only), NO cloud service, NO git push.

## First-principles mapping (same tech, CPU scale)
- The system problem = decouple burst ingestion from slow inference, batch work in memory, watch everything, react (scale / retrain). Model size is NOT the claim -> use a LOCALLY GENERATED tiny GPT-2 (2 layers, n_embd=64, vocab~1000 BPE trained on local corpus) saved under models/tiny-gpt2/. This keeps vLLM CPU engine honest (real vLLM, real PagedAttention/continuous batching scheduler) while fitting 8GB RAM and preventing OOM.
- GPU throughput -> CPU throughput; GPU telemetry -> CPU/RAM telemetry via psutil (state this honestly in report).
- OOM prevention: bounded in-memory queue (max 256), max_model_len=128, max_num_seqs=16, batch window 50ms / max batch 8, enforce_eager=True.

## Components & ports (all localhost)
- FastAPI gateway app/gateway.py :8000 (POST /generate -> Kafka publish, 202 {request_id}; GET /result/{id}; GET /health; OTEL FastAPI+Kafka instrumentation; prometheus_client metrics on :8001)
- Kafka (Apache Kafka KRaft binary, infra/kafka/) :9092 topics: inference.requests, inference.results, retraining.triggers
- Consumer + Ray pool app/consumer.py: polls Kafka, routes to Ray InferenceActor pool; each actor holds vllm.LLM (device=cpu). Results -> results topic + sqlite data/results.db. Exposes metrics :8002 incl queue depth, batch size histogram, actor count.
- Autoscaler app/autoscaler.py: every 2s reads queue depth; replicas 1..3 (scale up if depth>8, down if depth==0 for 3 checks); logs events to logs/autoscaler.log + metric.
- MLflow :5000 sqlite backend + local artifact store; scripts/register_model.py registers models/tiny-gpt2 as "llmops-tiny-gpt2" v1; inference runs and retraining runs logged.
- OpenTelemetry: OTEL SDK in gateway/consumer, OTLP HTTP exporter -> Jaeger :4318; Jaeger all-in-one binary (infra/jaeger/) UI :16686, Prometheus binary (infra/prometheus/) :9090 scraping :8001,:8002.
- Grafana binary (infra/grafana/) :3000, provisioned datasources Prometheus+Jaeger, dashboard "LLMOps Overview" (request rate, latency, batch size, queue, cpu/ram, drift).
- Evidently app/drift.py: reference window (first N requests) vs current window on features prompt_len, output_len, latency_ms, cpu_pct -> DataDriftPreset report HTML evidence/evidently_drift.html + drift score JSON data/drift_score.json + metric file for Prometheus textfile / drift gauge in consumer metrics. If drift detected -> publish retraining.triggers.
- Retraining worker app/retrain_worker.py: consumes trigger, runs REAL tiny CPU training (torch loop, ~20 steps on data/corpus_shifted.txt) starting from tiny-gpt2 weights, saves models/tiny-gpt2-v2/, logs to MLflow, registers new version, consumer reloads actors to new version. Log logs/retrain.log.
- Load test scripts/load_test.py: burst of 60 concurrent requests to gateway, polls results, prints p50/p95 latency, throughput, success count.
- Tiny model builder scripts/make_tiny_model.py: trains BPE tokenizer (tokenizers lib) on data/corpus.txt, builds GPT2Config tiny, saves model+tokenizer to models/tiny-gpt2/ (no downloads, weights random-init local).

## Evidence to capture (evidence/)
Grafana dashboard, Jaeger trace list/detail, MLflow experiment + registry, FastAPI /docs, vLLM/Ray terminal run, load test output, Evidently report. Screenshots via Playwright headless Chromium, saved evidence/*.png.
