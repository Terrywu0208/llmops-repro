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
| Serving venv | `.venv/` from `requirements.txt` | The app stack. torch/vLLM come from the PyTorch **CPU** wheel index; llama-cpp-python from the author's prebuilt wheel index (the PyPI sdist compiles for >10 min). `requirements-lock.txt` is the pip-freeze of the exact verified environment. |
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

`Dockerfile` + `compose.yaml` mirror the same topology with official
images for Kafka/Prometheus/Grafana/Jaeger and the app image for the
Python services: `docker compose up -d`. Models are mounted from
`./models`, so run `bootstrap.sh --skip-quant-venv` first (or reuse an
existing models directory). This sandbox has no Docker daemon, so the
compose path is delivered statically validated; the native path above
is the one exercised end-to-end (including for this rebuild package).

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
