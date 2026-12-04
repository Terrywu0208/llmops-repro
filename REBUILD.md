# REBUILD — restoring this project from a bare machine

Issue #14 deliverable: everything needed to rebuild the full LLMOps
reproduction stack after the workspace VM is wiped. All local, CPU
only, $0 — the only downloads are public package indexes, vendor
binary tarballs and public model weights.

## The one command

```bash
git clone https://github.com/Terrywu0208/llmops-repro.git
cd llmops-repro
scripts/bootstrap.sh            # rebuild the environment (idempotent)
scripts/bootstrap.sh --start    # ... and launch the stack afterwards
```

Prerequisites: Linux x86_64, Python ≥ 3.12, `gcc`, `curl`, ~15 GB free
disk (venvs ≈ 6 GB, models ≈ 8.5 GB, infra binaries ≈ 0.7 GB).
Re-running `bootstrap.sh` is safe: every step prints `[skip]` for work
already done. A full cold rebuild takes roughly 20–40 minutes, almost
all of it package and model downloads.

## What bootstrap does, step by step

| Step | Output | Why it exists |
|---|---|---|
| Serving venv | `.venv/` from `requirements.txt` | The app stack. Torch comes from the PyTorch CPU wheel index; vLLM 0.33.0+cpu comes from `https://wheels.vllm.ai/0.33.0/cpu` and requires glibc 2.39; llama-cpp-python comes from the author's prebuilt wheel index. `requirements-lock.txt` records the original environment. |
| Quant venv | `.venv-quant/` from `requirements-quant.txt` | llmcompressor **upgrades torch/transformers in whatever env it is installed into** — it broke the serving venv once during issue #19. The quantization toolchain therefore lives in its own venv and only its output artifacts reach the serving stack. |
| Infra binaries | `infra/jre`, `infra/kafka38`, `infra/grafana`, `infra/prometheus`, `infra/jaeger` | Pinned vendor tarballs (Temurin JRE 17, Kafka 3.8.1, Grafana 11.4.0, Prometheus 3.1.0, Jaeger 1.65.0), fetched with resumable `curl -C -`. |
| IPv6 shim | `infra/ipv6_shim.so` from `infra/ipv6_shim.c` | This sandbox mangles IPv4 TCP streams (gRPC handshakes never complete). Ray/gRPC and the JVM stack run over native IPv6 loopback `[::1]` via this LD_PRELOAD shim. On a normal host it is built but harmless. |
| Models | `models/smollm2-135m-instruct`, `models/qwen2.5-1.5b-instruct`, `models/qwen2.5-1.5b-instruct-w8a8` | HF downloads are resumable with retries (`scripts/download_model.py`). The bf16 1.5B checkpoint **cannot be served on this host** (vLLM engine build is OOM-killed, issue #19), so bootstrap also produces the W8A8 serving artifact with `scripts/quantize_model.py` and points `data/active_model.txt` at it. |
| Verify | `pytest tests/ -q` | The pure-stdlib gate/benchmark tests must pass before anything launches. |

## Launching

```bash
.venv/bin/python scripts/run_stack.py start --profile qwen   # 1.5B W8A8 (current)
.venv/bin/python scripts/run_stack.py start                  # 135M classic profile
.venv/bin/python scripts/run_stack.py status
.venv/bin/python scripts/run_stack.py stop
```

The `qwen` profile is the measured issue #19 serving configuration
(in-process engine, `LLMOPS_ENGINE_MODE=inproc`,
`LLMOPS_EXECUTOR_BACKEND=uni`, KV cache 128 MB, prefix caching on,
autoscaler off). Verify with a smoke request:

```bash
curl -s localhost:8000/health
curl -s -X POST localhost:8000/generate -H 'Content-Type: application/json' \
  -d '{"prompt": "The capital of France is", "max_tokens": 16}'
# -> {"request_id": "...", "status": "accepted"}; then
curl -s localhost:8000/result/<request_id>
# -> status "completed", output " Paris." (model_version qwen2.5-1.5b-instruct-w8a8 or later)
```

## Docker path (hosts with a Docker daemon)

The Compose configuration uses Ubuntu 24.04 for the vLLM CPU wheel
(glibc 2.39), and defaults to SmolLM2 in float32 for AVX2-capable x86
machines. On this Windows/WSL2 installation, start the already-built
image from the repository directory with:

```bash
docker compose up -d --no-build
docker compose ps
curl -s http://localhost:8000/health
```

The existing setup includes an autoscaler and the `llmops-smollm2`
MLflow registry entry. On a fresh installation, register the checkpoint
after the services start with:

```bash
docker compose exec -T consumer python scripts/register_smollm2.py
```

The drift job is a separate, on-demand job (`python app/drift.py`); it is
not scheduled by Compose. When it detects drift it publishes a retraining
trigger, so provide and validate the training data before running it with
the live broker.

For a fresh machine, build the image, download the public model, and set
the model pointer before starting (the model download may be large):

```bash
docker compose build
mkdir -p models data
docker run --rm -v "$PWD/models:/app/models" \
  -e LLMOPS_HF_REPO=HuggingFaceTB/SmolLM2-135M-Instruct \
  -e LLMOPS_MODEL_DIR=/app/models/smollm2-135m-instruct \
  --entrypoint python llmops-repro-local scripts/download_model.py
printf '/app/models/smollm2-135m-instruct\n' > data/active_model.txt
docker compose up -d --no-build
```

The model pointer above is a container path; native launches need their
own path. The repository does not contain `data/corpus.txt` or
`data/corpus_shifted.txt`. The retraining worker has demonstration
fallback text, but without the original corpus its original-domain
forgetting check cannot reproduce the recorded experiment. Compose
therefore requires both corpora, with at least 33 shifted lines and no
overlap between training and either held-out set, before retraining can run.

For inference benchmarks, disable the exact-match response cache before
running the benchmark, and restore the default gateway afterwards:

```bash
LLMOPS_CACHE_SIZE=0 docker compose up -d --no-build --no-deps gateway
docker compose exec -T consumer python scripts/benchmark.py \
  --url http://gateway:8000 --levels 1,4 --n 8 --rounds 3 \
  --out my_benchmark.json
docker compose up -d --no-build --no-deps gateway
```

Results are saved to the host `evidence/` directory. The benchmark exits
if it encounters a cached response. See `evidence/local_cpu_thread_comparison.md`
for one measured comparison and its limitations.
When benchmarking another model, pass `--tokenizer-dir` with that model's
tokenizer directory; the default is SmolLM2.

On the current WSL installation, the isolated quantization environment is
`/home/llmops-quant-venv`. For example, after creating the synthetic demo
corpora in an isolated directory, quantize the small checkpoint with:

```bash
LLMOPS_QUANT_SRC="$PWD/models/smollm2-135m-instruct" \
LLMOPS_QUANT_DST="$PWD/models/smollm2-135m-instruct-w8a8-synthetic-demo" \
LLMOPS_QUANT_CORPUS="$PWD/tmp/retrain-demo/data/corpus.txt" \
  /home/llmops-quant-venv/bin/python scripts/quantize_model.py
```

The W8A8 recipe tested here selected llmcompressor's data-free pipeline;
supplying a corpus does not imply it was used for calibration. See
`evidence/synthetic_quantization_demo.md` for measured size, offline
throughput, and task-score limitations.

Qwen 2.5 1.5B and its W8A8 artifact are installed on this machine as well;
the isolated and end-to-end smoke checks are documented in
`evidence/qwen_local_reproduction.md`. SmolLM2 remains the default model.
To switch the running consumer to Qwen, and later switch it back:

```bash
printf '/app/models/qwen2.5-1.5b-instruct-w8a8\n' > data/active_model.txt
touch data/reload_model.flag
# Wait for "model reloaded" in: docker compose logs -f consumer
printf '/app/models/smollm2-135m-instruct\n' > data/active_model.txt
touch data/reload_model.flag
```

The Qwen model-loading phase reported 4.12 GiB in the isolated smoke test;
allow sufficient memory when switching, especially while the old engine
is still running. For a Qwen benchmark, use its own tokenizer path with
`--tokenizer-dir /app/models/qwen2.5-1.5b-instruct-w8a8`.

## Troubleshooting — the traps this package already knows about

- **Kafka never comes up and `run_stack` waits forever.** A stale pid
  in `logs/pids.json` can point at a *zombie* process, which passes a
  plain `os.kill(pid, 0)` liveness check. `start_bg` now checks the
  `/proc/<pid>/stat` state field; if you still hit it, delete the
  `kafka` key from `logs/pids.json` and restart.
- **Broker dies with "node already exists" right after a restart.**
  The old broker's ZooKeeper ephemeral node lingers ~18 s. Wait for
  "Expiring session" in `logs/zookeeper.log`, then start the broker.
- **vLLM worker OOM-killed (exit -9) during engine build.** Memory is
  choreographed on this ~6.4 GB host: Qwen engine ≈ 4.1 GB RSS, Kafka
  ≈ 0.43 GB, Ray head ≈ 0.35 GB, MLflow (slim) ≈ 0.36 GB. Let the
  consumer warm up before starting benchmarks, and do not run MLflow
  or a benchmark client while measuring the 1.5B engine. The
  multiprocess vLLM topology cannot build the 1.5B engine here at
  all — that is why the qwen profile uses the in-process engine.
- **MLflow suddenly eats gigabytes.** MLflow 3.x spawns ~10 huey job
  consumers by default. `run_stack.py` sets
  `MLFLOW_SERVER_ENABLE_JOB_EXECUTION=false` and
  `MLFLOW_SERVER_JOB_ENABLE_PERIODIC_TASKS=false`; keep them.
- **torch/vLLM version drift after installing anything.** vLLM
  0.33.0 hard-requires `torch==2.14.0+cpu`. Never install the
  quantization toolchain (or anything that pulls a CUDA torch) into
  `.venv`; use `.venv-quant`. `bootstrap.sh` asserts the pins.
- **First request after a restart is slow.** Expected: the actor pool
  warms engines before serving (issue #8); the Qwen engine takes
  ~50 s to warm on this host.
