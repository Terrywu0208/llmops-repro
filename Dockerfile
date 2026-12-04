# App image for the LLMOps reproduction stack (issue #14).
#
# This is the Docker-host path: on a machine WITH Docker, `docker compose
# up` brings the whole platform up (see compose.yaml). The sandbox this
# project was developed in has no Docker daemon, so there the executable
# rebuild path is scripts/bootstrap.sh + scripts/run_stack.py; this image
# is kept statically valid and mirrors the same pins.
#
# The image carries only the Python services (gateway, consumer, retrain
# worker, autoscaler). Kafka, MLflow's store, Prometheus, Grafana and
# Jaeger are separate compose services using their official images.
FROM ubuntu:24.04

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    VLLM_TARGET_DEVICE=cpu

# gcc is needed only if llama-cpp-python ever falls back to an sdist
# build; the wheel index below normally serves a prebuilt CPU wheel.
RUN apt-get update \
 && apt-get install -y --no-install-recommends gcc g++ curl libnuma1 python3 python3-dev python3-venv \
 && python3 -m venv /opt/venv \
 && rm -rf /var/lib/apt/lists/*

ENV PATH="/opt/venv/bin:$PATH"

WORKDIR /app

# Same indexes as scripts/bootstrap.sh. vLLM's 0.33 CPU wheel requires
# glibc 2.39, so Ubuntu 24.04 is used instead of Debian bookworm.
COPY requirements.txt ./
RUN pip install --upgrade pip \
 && pip install \
      --extra-index-url https://download.pytorch.org/whl/cpu \
      --extra-index-url https://wheels.vllm.ai/0.33.0/cpu \
      --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu \
      -r requirements.txt

COPY app/ ./app/
COPY scripts/ ./scripts/
COPY data/eval_tasks.jsonl ./data/
COPY infra/prometheus.yml ./infra/prometheus.yml
COPY infra/grafana-provisioning/ ./infra/grafana-provisioning/

# Models are mounted at runtime (they are gigabytes and gitignored):
#   -v "$PWD/models:/app/models" -v "$PWD/data:/app/data"
EXPOSE 8000 8001 8002 8003

# Default command is the gateway; compose overrides it per service.
CMD ["python", "-m", "uvicorn", "app.gateway:app", "--host", "0.0.0.0", "--port", "8000"]
