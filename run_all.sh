#!/usr/bin/env bash
# run_all.sh — local orchestration for the LLMOps reproduction.
# Local only, CPU only, $0, no cloud, no git push. See ARCHITECTURE.md.
#
# Usage:
#   ./run_all.sh          # start everything (infra + app), leave running
#   ./run_all.sh demo     # start (if needed), then run the demo sequence
#   ./run_all.sh stop     # kill everything recorded in logs/pids.txt
#
# Infra binaries are expected under infra/ (downloaded/extracted separately):
#   infra/kafka/          Apache Kafka (KRaft)   -> :9092
#   infra/prometheus/     prometheus binary      -> :9090
#   infra/jaeger/         jaeger-all-in-one      -> :16686 UI, :4318 OTLP HTTP
#   infra/grafana/        grafana-server         -> :3000
#   infra/grafana-provisioning/  provisioning (datasources + dashboards)
# App code lives in app/ (gateway.py, consumer.py, autoscaler.py,
# retrain_worker.py, drift.py) — this script only starts it, never edits it.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
mkdir -p logs evidence data models
PIDS_FILE="$ROOT/logs/pids.txt"
PY="${PYTHON:-python3}"

# ---------------------------------------------------------------- helpers
log() { echo "[run_all] $*"; }

wait_for_port() {
  # wait_for_port <port> <name> [timeout_seconds]
  local port="$1" name="$2" timeout="${3:-60}" waited=0
  log "Waiting for $name on :$port (timeout ${timeout}s) ..."
  while ! (echo > "/dev/tcp/127.0.0.1/$port") >/dev/null 2>&1; do
    sleep 2; waited=$((waited + 2))
    if [ "$waited" -ge "$timeout" ]; then
      echo "[run_all] ERROR: $name did not open :$port within ${timeout}s — see logs/" >&2
      return 1
    fi
  done
  log "$name is up on :$port"
}

start_bg() {
  # start_bg <name> <logfile> <cmd...> — records pid in logs/pids.txt
  local name="$1" logfile="$2"; shift 2
  log "Starting $name -> logs/$logfile"
  nohup "$@" > "$ROOT/logs/$logfile" 2>&1 &
  echo "$! $name" >> "$PIDS_FILE"
  log "$name pid $!"
}

find_bin() {
  # find_bin <glob...> — echo first executable match, fail loudly otherwise
  for pat in "$@"; do
    for f in $pat; do
      [ -x "$f" ] && { echo "$f"; return 0; }
    done
  done
  return 1
}

# ---------------------------------------------------------------- stop
do_stop() {
  if [ -f "$PIDS_FILE" ]; then
    log "Stopping pids from $PIDS_FILE ..."
    # Kill in reverse order; tolerate already-dead pids.
    tac "$PIDS_FILE" | while read -r pid name; do
      if [ -n "${pid:-}" ] && kill -0 "$pid" 2>/dev/null; then
        echo "[run_all] kill $pid ($name)"
        kill "$pid" 2>/dev/null || true
      fi
    done
    sleep 2
    tac "$PIDS_FILE" | while read -r pid name; do
      if [ -n "${pid:-}" ] && kill -0 "$pid" 2>/dev/null; then
        kill -9 "$pid" 2>/dev/null || true
      fi
    done
    rm -f "$PIDS_FILE"
  else
    log "No $PIDS_FILE — nothing recorded. (Kafka/Grafana started elsewhere must be stopped manually.)"
  fi
  # Best-effort: Ray head/workers from consumer runs.
  "$PY" -c "import ray; ray.shutdown()" >/dev/null 2>&1 || true
  log "Stopped."
}

# ---------------------------------------------------------------- infra
start_kafka() {
  if (echo > /dev/tcp/127.0.0.1/9092) >/dev/null 2>&1; then log "Kafka already on :9092, skipping"; return 0; fi
  local kafka_home="$ROOT/infra/kafka"
  local server_props=""
  server_props="$(find_bin "$kafka_home/config/kraft/server.properties" "$kafka_home/config/server.properties" || true)"
  local kafka_start=""
  kafka_start="$(find_bin "$kafka_home/bin/kafka-server-start.sh" || true)"
  local kafka_storage=""
  kafka_storage="$(find_bin "$kafka_home/bin/kafka-storage.sh" || true)"
  local kafka_topics=""
  kafka_topics="$(find_bin "$kafka_home/bin/kafka-topics.sh" || true)"
  if [ -z "$kafka_start" ] || [ -z "$server_props" ]; then
    echo "[run_all] ERROR: Kafka binary not found under infra/kafka/ (need bin/kafka-server-start.sh + config). Skipping Kafka start." >&2
    return 1
  fi
  # KRaft: format storage once (idempotent guard via meta.properties).
  if [ -n "$kafka_storage" ] && [ ! -f "$kafka_home/data/meta.properties" ] && [ ! -f /tmp/kraft-combined-logs/meta.properties ]; then
    local cluster_id
    cluster_id="$("$kafka_storage" random-uuid 2>/dev/null || echo "AAAAAAAAAAAAAAAAAAAAAA")"
    log "Formatting Kafka KRaft storage (cluster $cluster_id) ..."
    "$kafka_storage" format -t "$cluster_id" -c "$server_props" --ignore-formatted >> "$ROOT/logs/kafka.log" 2>&1 || \
      log "KRaft format note: already formatted or custom config — continuing"
  fi
  start_bg "kafka" "kafka.log" "$kafka_start" "$server_props"
  wait_for_port 9092 "Kafka" 90
  # Create topics (idempotent: --if-not-exists where supported).
  if [ -n "$kafka_topics" ]; then
    for topic in inference.requests inference.results retraining.triggers; do
      "$kafka_topics" --bootstrap-server localhost:9092 --create --if-not-exists \
        --topic "$topic" --partitions 3 --replication-factor 1 >> "$ROOT/logs/kafka-topics.log" 2>&1 || true
      log "Topic ensured: $topic"
    done
  else
    log "WARNING: kafka-topics.sh not found — topics must be created manually."
  fi
}

start_prometheus() {
  if (echo > /dev/tcp/127.0.0.1/9090) >/dev/null 2>&1; then log "Prometheus already on :9090, skipping"; return 0; fi
  local prom_bin=""
  prom_bin="$(find_bin "$ROOT/infra/prometheus/prometheus" "$ROOT/infra/prometheus" || true)"
  if [ -z "$prom_bin" ]; then echo "[run_all] ERROR: prometheus binary not found in infra/prometheus/" >&2; return 1; fi
  mkdir -p "$ROOT/infra/prometheus/data"
  start_bg "prometheus" "prometheus.log" "$prom_bin" \
    --config.file="$ROOT/infra/prometheus.yml" \
    --storage.tsdb.path="$ROOT/infra/prometheus/data" \
    --web.listen-address=127.0.0.1:9090
  wait_for_port 9090 "Prometheus" 60
}

start_jaeger() {
  if (echo > /dev/tcp/127.0.0.1/16686) >/dev/null 2>&1; then log "Jaeger already on :16686, skipping"; return 0; fi
  local jaeger_bin=""
  jaeger_bin="$(find_bin "$ROOT/infra/jaeger/jaeger-all-in-one" "$ROOT/infra/jaeger/all-in-one" "$ROOT/infra/jaeger/jaeger" || true)"
  if [ -z "$jaeger_bin" ]; then echo "[run_all] ERROR: jaeger-all-in-one binary not found in infra/jaeger/" >&2; return 1; fi
  # COLLECTOR_OTLP_ENABLED + HTTP on :4318 matches the OTEL exporter config.
  COLLECTOR_OTLP_ENABLED=true SPAN_STORAGE_TYPE=memory \
    nohup "$jaeger_bin" --collector.otlp.enabled=true > "$ROOT/logs/jaeger.log" 2>&1 &
  echo "$! jaeger" >> "$PIDS_FILE"
  log "jaeger pid $! -> logs/jaeger.log"
  wait_for_port 16686 "Jaeger UI" 60
  wait_for_port 4318 "Jaeger OTLP HTTP" 30 || log "WARNING: OTLP :4318 not confirmed — traces may not ingest"
}

start_grafana() {
  if (echo > /dev/tcp/127.0.0.1/3000) >/dev/null 2>&1; then log "Grafana already on :3000, skipping"; return 0; fi
  local grafana_bin=""
  grafana_bin="$(find_bin "$ROOT/infra/grafana/bin/grafana-server" "$ROOT/infra/grafana/grafana-server" "$ROOT/infra/grafana/bin/grafana" || true)"
  if [ -z "$grafana_bin" ]; then echo "[run_all] ERROR: grafana-server binary not found in infra/grafana/" >&2; return 1; fi
  local grafana_home
  grafana_home="$(dirname "$(dirname "$grafana_bin")")"
  [ -d "$grafana_home/public" ] || grafana_home="$ROOT/infra/grafana"
  mkdir -p "$ROOT/infra/grafana/data"
  GF_PATHS_PROVISIONING="$ROOT/infra/grafana-provisioning" \
  GF_PATHS_DATA="$ROOT/infra/grafana/data" \
  GF_AUTH_ANONYMOUS_ENABLED=true GF_AUTH_ANONYMOUS_ORG_ROLE=Admin \
  GF_SECURITY_ALLOW_EMBEDDING=true \
    nohup "$grafana_bin" --homepath "$grafana_home" > "$ROOT/logs/grafana.log" 2>&1 &
  echo "$! grafana" >> "$PIDS_FILE"
  log "grafana pid $! -> logs/grafana.log"
  wait_for_port 3000 "Grafana" 90
}

start_mlflow() {
  if (echo > /dev/tcp/127.0.0.1/5000) >/dev/null 2>&1; then log "MLflow already on :5000, skipping"; return 0; fi
  mkdir -p "$ROOT/data/mlflow-artifacts"
  # SQLite backend store + local artifact root. No cloud, no extra cost.
  start_bg "mlflow" "mlflow.log" "$PY" -m mlflow server \
    --backend-store-uri "sqlite:///$ROOT/data/mlflow.db" \
    --default-artifact-root "$ROOT/data/mlflow-artifacts" \
    --host 127.0.0.1 --port 5000
  wait_for_port 5000 "MLflow" 90
}

# ---------------------------------------------------------------- model
build_and_register_model() {
  if [ ! -f "$ROOT/models/tiny-gpt2/config.json" ]; then
    log "Tiny model missing — building (local BPE + random-init GPT-2, no downloads) ..."
    "$PY" "$ROOT/scripts/make_tiny_model.py" 2>&1 | tee "$ROOT/logs/make_tiny_model.log"
  else
    log "Tiny model present at models/tiny-gpt2/, skipping build"
  fi
  log "Registering model in MLflow as llmops-tiny-gpt2 ..."
  MLFLOW_TRACKING_URI=http://localhost:5000 "$PY" "$ROOT/scripts/register_model.py" \
    2>&1 | tee "$ROOT/logs/register_model.log" || log "WARNING: register_model.py reported an error — see logs/register_model.log"
}

# ---------------------------------------------------------------- app
start_app() {
  export MLFLOW_TRACKING_URI="${MLFLOW_TRACKING_URI:-http://localhost:5000}"
  export OTEL_EXPORTER_OTLP_ENDPOINT="${OTEL_EXPORTER_OTLP_ENDPOINT:-http://localhost:4318}"
  # Consumer first (so results can flow), then gateway, autoscaler, retrain.
  start_bg "consumer" "consumer.log" "$PY" -m app.consumer
  start_bg "gateway" "gateway.log" "$PY" -m app.gateway
  wait_for_port 8000 "Gateway" 60 || log "WARNING: gateway :8000 not confirmed — check logs/gateway.log"
  start_bg "autoscaler" "autoscaler.log" "$PY" -m app.autoscaler
  start_bg "retrain_worker" "retrain.log" "$PY" -m app.retrain_worker
}

start_all() {
  : > "$PIDS_FILE"
  start_kafka
  start_prometheus
  start_jaeger
  start_grafana
  start_mlflow
  build_and_register_model
  start_app
  log "All services started. PIDs: $PIDS_FILE"
  log "Gateway http://localhost:8000/docs | Grafana http://localhost:3000 | Jaeger http://localhost:16686 | MLflow http://localhost:5000 | Prometheus http://localhost:9090"
  log "Stop with: ./run_all.sh stop"
}

# ---------------------------------------------------------------- demo
run_demo() {
  # Start everything if the gateway is not already answering.
  if ! (echo > /dev/tcp/127.0.0.1/8000) >/dev/null 2>&1; then
    start_all
  else
    log "Stack already running — running demo against it"
  fi
  log "=== DEMO 1/4: load test (normal prompts) ==="
  "$PY" "$ROOT/scripts/load_test.py" --n 60 --concurrency 20 2>&1 | tee "$ROOT/logs/load_test_normal.log" || true

  log "=== DEMO 2/4: drift check (reference vs current, expect no / low drift) ==="
  "$PY" -m app.drift 2>&1 | tee "$ROOT/logs/drift_1.log" || log "drift module note: see logs/drift_1.log"

  log "=== DEMO 3/4: load test with --shift (smaller n, long off-topic prompts) ==="
  "$PY" "$ROOT/scripts/load_test.py" --n 24 --concurrency 12 --shift 2>&1 | tee "$ROOT/logs/load_test_shift.log" || true

  log "=== DEMO 4/4: drift check again (expect drift trigger -> retraining.triggers) ==="
  "$PY" -m app.drift 2>&1 | tee "$ROOT/logs/drift_2.log" || log "drift module note: see logs/drift_2.log"

  log "--- tail logs/retrain.log (retraining fires only if drift was detected) ---"
  tail -n 50 "$ROOT/logs/retrain.log" 2>/dev/null || echo "(no retrain.log yet)"
  log "Demo done. Evidence: evidence/load_test_summary.json, evidence/evidently_drift.html, data/drift_score.json"
}

# ---------------------------------------------------------------- main
case "${1:-start}" in
  stop) do_stop ;;
  demo) run_demo ;;
  start) start_all ;;
  *) echo "Usage: $0 [start|demo|stop]" >&2; exit 2 ;;
esac
