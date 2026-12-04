#!/usr/bin/env bash
# bootstrap.sh — one-command rebuild of the whole LLMOps reproduction
# environment after a VM wipe (issue #14). Idempotent: every step skips
# work that is already done, so re-running is cheap and safe.
#
#   scripts/bootstrap.sh              # rebuild everything (no launch)
#   scripts/bootstrap.sh --start      # rebuild, then launch the stack
#                                     # (Qwen serving profile)
#   scripts/bootstrap.sh --skip-quant-venv   # skip the .venv-quant build
#   scripts/bootstrap.sh --skip-models       # skip model download/quantize
#
# Local only, CPU only, $0: the only network traffic is public package
# indexes, vendor binary tarballs and public model weights.
#
# Layout produced:
#   .venv/         serving/app stack      (requirements.txt)
#   .venv-quant/   quantization toolchain (requirements-quant.txt) —
#                  isolated because llmcompressor moves torch and
#                  transformers versions in whatever env it touches
#   infra/         JRE, Kafka, Prometheus, Grafana, Jaeger binaries
#                  + the IPv6 loopback shim this sandbox requires
#   models/        HF checkpoints + the W8A8 serving artifact
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export TMPDIR="$ROOT/tmp"          # /tmp is a 512 MB tmpfs here
mkdir -p "$TMPDIR" logs data models

BUILD_QUANT_VENV=1
FETCH_MODELS=1
START_STACK=0
for arg in "$@"; do
  case "$arg" in
    --skip-quant-venv) BUILD_QUANT_VENV=0 ;;
    --skip-models)     FETCH_MODELS=0 ;;
    --start)           START_STACK=1 ;;
    *) echo "unknown argument: $arg" >&2; exit 2 ;;
  esac
done

step() { echo; echo "=== $* ==="; }
skip() { echo "[skip] $*"; }

CPU_INDEX="https://download.pytorch.org/whl/cpu"
VLLM_CPU_INDEX="https://wheels.vllm.ai/0.33.0/cpu"
LLAMA_INDEX="https://abetlen.github.io/llama-cpp-python/whl/cpu"

# ---------------------------------------------------------------- preflight
step "preflight"
command -v python3 >/dev/null || { echo "python3 not found" >&2; exit 1; }
command -v gcc     >/dev/null || { echo "gcc not found (needed for the IPv6 shim)" >&2; exit 1; }
command -v curl    >/dev/null || { echo "curl not found" >&2; exit 1; }
python3 - <<'EOF'
import sys
assert sys.version_info >= (3, 12), f"need Python >= 3.12, got {sys.version}"
print(f"[ok] python {sys.version.split()[0]}")
EOF

# ------------------------------------------------------------ serving venv
step "serving venv (.venv)"
if [ ! -x .venv/bin/python ]; then
  python3 -m venv .venv
  echo "[ok] .venv created"
else
  skip ".venv already exists"
fi
if .venv/bin/python -c "
import torch, vllm, ray, mlflow
assert torch.__version__.startswith('2.14.0'), torch.__version__
assert '+cpu' in torch.__version__, torch.__version__
assert vllm.__version__.startswith('0.33'), vllm.__version__
" 2>/dev/null; then
  skip "serving stack imports OK (torch/vllm pins verified)"
else
  echo "[install] requirements.txt (CPU wheel indexes; long on first run)"
  .venv/bin/pip install --upgrade pip
  .venv/bin/pip install \
    --extra-index-url "$CPU_INDEX" \
    --extra-index-url "$VLLM_CPU_INDEX" \
    --extra-index-url "$LLAMA_INDEX" \
    -r requirements.txt
  .venv/bin/python -c "import torch, vllm, ray; print('[ok] serving imports:', torch.__version__, vllm.__version__, ray.__version__)"
fi

# -------------------------------------------------------------- quant venv
step "quant venv (.venv-quant)"
if [ "$BUILD_QUANT_VENV" = "0" ]; then
  skip "quant venv disabled by flag"
elif [ ! -x .venv-quant/bin/python ]; then
  python3 -m venv .venv-quant
  echo "[install] requirements-quant.txt (isolated quantization toolchain)"
  .venv-quant/bin/pip install --upgrade pip
  .venv-quant/bin/pip install \
    --extra-index-url "$CPU_INDEX" \
    -r requirements-quant.txt
  .venv-quant/bin/python -c "import llmcompressor; print('[ok] llmcompressor', llmcompressor.__version__)"
else
  skip ".venv-quant already exists"
fi

# ---------------------------------------------------------- infra binaries
step "infra binaries"
fetch_tarball() { # name sentinel url strip_components destdir
  local name="$1" sentinel="$2" url="$3" strip="$4" dest="$5"
  if [ -e "$sentinel" ]; then
    skip "$name already present"
    return
  fi
  echo "[download] $name <- $url"
  mkdir -p "$dest"
  curl -fL -C - --retry 5 --retry-delay 5 -o "$TMPDIR/$name.tgz" "$url"
  tar -xzf "$TMPDIR/$name.tgz" -C "$dest" --strip-components="$strip"
  [ -e "$sentinel" ] || { echo "$name extraction did not produce $sentinel" >&2; exit 1; }
  echo "[ok] $name installed"
}
fetch_tarball jre "infra/jre/bin/java" \
  "https://api.adoptium.net/v3/binary/latest/17/ga/linux/x64/jre/hotspot/normal/eclipse" \
  1 "infra/jre"
fetch_tarball kafka "infra/kafka38/bin/kafka-server-start.sh" \
  "https://archive.apache.org/dist/kafka/3.8.1/kafka_2.13-3.8.1.tgz" \
  1 "infra/kafka38"
fetch_tarball grafana "infra/grafana/bin/grafana-server" \
  "https://dl.grafana.com/oss/release/grafana-11.4.0.linux-amd64.tar.gz" \
  1 "infra/grafana"
fetch_tarball prometheus "infra/prometheus/prometheus" \
  "https://github.com/prometheus/prometheus/releases/download/v3.1.0/prometheus-3.1.0.linux-amd64.tar.gz" \
  1 "infra/prometheus"
fetch_tarball jaeger "infra/jaeger/jaeger-all-in-one" \
  "https://github.com/jaegertracing/jaeger/releases/download/v1.65.0/jaeger-1.65.0-linux-amd64.tar.gz" \
  0 "infra/jaeger"

# --------------------------------------------------------------- IPv6 shim
step "IPv6 loopback shim"
# This sandbox mangles IPv4 TCP streams (gRPC handshakes never complete);
# Ray/gRPC and the JVM stack must run over native IPv6 loopback. The shim
# rewrites loopback binds/connects to [::1]. See ARCHITECTURE.md.
if [ ! -f infra/ipv6_shim.so ] || [ infra/ipv6_shim.c -nt infra/ipv6_shim.so ]; then
  # Build beside the target and rename into place: a running stack may
  # have the old .so mapped, and overwriting it in place could corrupt
  # its pages. A rename swaps the directory entry atomically instead.
  gcc -O2 -shared -fPIC -o "infra/ipv6_shim.so.tmp.$$" infra/ipv6_shim.c -ldl
  mv "infra/ipv6_shim.so.tmp.$$" infra/ipv6_shim.so
  echo "[ok] infra/ipv6_shim.so built"
else
  skip "infra/ipv6_shim.so up to date"
fi

# ------------------------------------------------------------------ models
step "models"
if [ "$FETCH_MODELS" = "0" ]; then
  skip "model fetch disabled by flag"
else
  if [ -f models/smollm2-135m-instruct/config.json ]; then
    skip "SmolLM2-135M base present"
  else
    LLMOPS_HF_REPO="HuggingFaceTB/SmolLM2-135M-Instruct" \
    LLMOPS_MODEL_DIR="$ROOT/models/smollm2-135m-instruct" \
      .venv/bin/python scripts/download_model.py
  fi
  if [ -f models/qwen2.5-1.5b-instruct/config.json ]; then
    skip "Qwen2.5-1.5B base present"
  else
    .venv/bin/python scripts/download_model.py
  fi
  if [ -f models/qwen2.5-1.5b-instruct-w8a8/config.json ]; then
    skip "Qwen W8A8 serving artifact present"
  else
    # bf16 cannot be served on this host (engine build is OOM-killed,
    # issue #19); the W8A8 artifact is the serving model. Prefer the
    # isolated quant venv; fall back to the serving venv.
    QUANT_PY=".venv/bin/python"
    [ -x .venv-quant/bin/python ] && QUANT_PY=".venv-quant/bin/python"
    echo "[quantize] building W8A8 serving artifact with $QUANT_PY"
    "$QUANT_PY" scripts/quantize_model.py
  fi
  if [ ! -f data/active_model.txt ]; then
    echo "$ROOT/models/qwen2.5-1.5b-instruct-w8a8" > data/active_model.txt
    echo "[ok] data/active_model.txt -> qwen2.5-1.5b-instruct-w8a8"
  else
    skip "data/active_model.txt already set: $(cat data/active_model.txt)"
  fi
fi

# ------------------------------------------------------------------ verify
step "verify"
.venv/bin/python -m pytest tests/ -q
echo "[ok] unit tests pass"

step "done"
echo "Environment rebuilt. Launch the stack with:"
echo "  .venv/bin/python scripts/run_stack.py start --profile qwen   # 1.5B serving"
echo "  .venv/bin/python scripts/run_stack.py start                  # 135M classic"
if [ "$START_STACK" = "1" ]; then
  step "launching stack (qwen profile)"
  .venv/bin/python scripts/run_stack.py start --profile qwen
fi
