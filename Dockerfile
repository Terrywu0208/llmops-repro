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
FROM python:3.12-slim-bookworm

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    VLLM_TARGET_DEVICE=cpu

# gcc is needed only if llama-cpp-python ever falls back to an sdist
# build; the wheel index below normally serves a prebuilt CPU wheel.
RUN apt-get update \
 && apt-get install -y --no-install-recommends gcc g++ curl \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Same install order as scripts/bootstrap.sh: torch/vLLM from the
# PyTorch CPU index, llama-cpp-python from the author's wheel index.
COPY requirements.txt ./
RUN pip install --upgrade pip \
 && pip install \
      --extra-index-url https://download.pytorch.org/whl/cpu \
      --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu \
      -r requirements.txt

COPY app/ ./app/
COPY scripts/ ./scripts/
COPY data/corpus.txt data/corpus_shifted.txt ./data/
COPY infra/prometheus.yml ./infra/prometheus.yml
COPY infra/grafana-provisioning/ ./infra/grafana-provisioning/

# Models are mounted at runtime (they are gigabytes and gitignored):
#   -v "$PWD/models:/app/models" -v "$PWD/data:/app/data"
EXPOSE 8000 8001 8002 8003

# Default command is the gateway; compose overrides it per service.
CMD ["python", "-m", "uvicorn", "app.gateway:app", "--host", "0.0.0.0", "--port", "8000"]
