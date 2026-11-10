#!/usr/bin/env python3
"""Python orchestrator for the LLMOps reproduction stack (replaces bash glue).

Everything we author in this project is Python; this script is the single
entry point:

    python scripts/run_stack.py start   # infra + mlflow + app services
    python scripts/run_stack.py status  # port / pid status table
    python scripts/run_stack.py stop    # stop everything started here

Vendor servers (Kafka, Prometheus, Grafana, Jaeger) are official open-source
binaries that we *run* but do not re-implement — Kafka topics are created
through kafka-python's AdminClient, all app services are Python processes.
"""
from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VENV_PY = ROOT / ".venv" / "bin" / "python"
PY = str(VENV_PY) if VENV_PY.exists() else sys.executable
JAVA_HOME = ROOT / "infra" / "jre"
LOGS = ROOT / "logs"
PIDFILE = LOGS / "pids.json"
LOGS.mkdir(parents=True, exist_ok=True)

PORTS = {
    "kafka": 19092,
    "zookeeper": 12181,
    "prometheus": 9090,
    "grafana": 3000,
    "jaeger-ui": 16686,
    "mlflow": 5000,
    "gateway": 8000,
    "gateway-metrics": 8001,
    "consumer-metrics": 8002,
    "ray-dashboard": 8265,
}


def env_with_java() -> dict:
    env = dict(os.environ)
    if JAVA_HOME.exists():
        env["JAVA_HOME"] = str(JAVA_HOME)
        env["PATH"] = f"{JAVA_HOME}/bin:" + env.get("PATH", "")
    return env


def port_open(port: int, host: str = "127.0.0.1") -> bool:
    with socket.socket() as s:
        s.settimeout(0.5)
        return s.connect_ex((host, port)) == 0


def wait_port(name: str, port: int, timeout: float = 90.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if port_open(port):
            print(f"[ok] {name} listening on :{port}")
            return True
        time.sleep(1.5)
    print(f"[timeout] {name} did not open :{port} within {timeout}s")
    return False


def load_pids() -> dict:
    if PIDFILE.exists():
        try:
            return json.loads(PIDFILE.read_text())
        except Exception:
            return {}
    return {}


def save_pids(pids: dict) -> None:
    PIDFILE.write_text(json.dumps(pids, indent=2))


def pid_alive(pid: int) -> bool:
    """True only for a genuinely running process.

    os.kill(pid, 0) also succeeds for ZOMBIE (defunct) processes, which
    once made start_kafka() skip launching a dead broker and wait
    forever (issue #14 rebuild hardening; lesson recorded 2026-11-09).
    A zombie's parent never reaps it in this sandbox, so check the
    /proc state field as well.
    """
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
        state = stat.rsplit(")", 1)[1].split()[0]
        return state != "Z"
    except Exception:  # noqa: BLE001 - /proc gone => treat as dead
        return False


def start_bg(name: str, cmd: list[str], env: dict | None = None,
             cwd: Path | None = None) -> int:
    pids = load_pids()
    if name in pids:
        if pid_alive(pids[name]):
            print(f"[skip] {name} already running (pid {pids[name]})")
            return pids[name]
        print(f"[stale] {name} pid {pids[name]} is dead/zombie; "
              "dropping stale entry")
        del pids[name]
        save_pids(pids)
    log = open(LOGS / f"{name}.log", "ab")
    proc = subprocess.Popen(
        cmd, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
        start_new_session=True, env=env or env_with_java(),
        cwd=str(cwd or ROOT),
    )
    pids[name] = proc.pid
    save_pids(pids)
    print(f"[start] {name} pid={proc.pid} -> logs/{name}.log")
    return proc.pid


# --------------------------------------------------------------------------
# Infra (vendor binaries, run as-is)
# --------------------------------------------------------------------------
def start_kafka() -> None:
    """Apache Kafka 3.8 in ZooKeeper mode, bound to IPv6 loopback.

    Why: in this sandbox, IPv4 loopback TCP streams to JVM services get
    mangled by an overlay (source fd8b::/64), which corrupts Kafka's
    protocol framing (broker<->controller NetworkReceive OOM). IPv6
    loopback [::1] bypasses it — verified empirically 2026-11-08.
    KRaft combined mode failed the same way on 3.9.1 and 3.8.1; ZK mode
    on [::1] works. Kafka itself is unchanged (official Apache Kafka).
    """
    kafka = ROOT / "infra" / "kafka38"
    if not port_open(PORTS["zookeeper"]):
        env = env_with_java()
        env["KAFKA_HEAP_OPTS"] = "-Xmx256M -Xms128M"
        start_bg("zookeeper", [str(kafka / "bin" / "zookeeper-server-start.sh"),
                               str(ROOT / "infra" / "zk-local.properties")], env=env)
        wait_port("zookeeper", PORTS["zookeeper"], 60)
    def kafka_answering() -> bool:
        try:
            from kafka.admin import KafkaAdminClient
            adm = KafkaAdminClient(bootstrap_servers="[::1]:19092",
                                   client_id="run-stack-probe",
                                   request_timeout_ms=2500)
            adm.list_topics()
            adm.close()
            return True
        except Exception:
            return False

    if kafka_answering():
        print("[skip] kafka already up on [::1]:19092")
        return
    env = env_with_java()
    env["KAFKA_HEAP_OPTS"] = "-Xmx768M -Xms384M"
    start_bg("kafka", [str(kafka / "bin" / "kafka-server-start.sh"),
                       str(ROOT / "infra" / "broker-local.properties")], env=env)
    # port_open() probes IPv4; probe the IPv6 listener via the admin client
    for _ in range(40):
        try:
            from kafka.admin import KafkaAdminClient
            adm = KafkaAdminClient(bootstrap_servers="[::1]:19092",
                                   client_id="run-stack-probe",
                                   request_timeout_ms=3000)
            adm.list_topics()
            adm.close()
            print("[ok] kafka answering on [::1]:19092")
            return
        except Exception:
            time.sleep(2)
    print("[timeout] kafka did not answer on [::1]:19092")


def create_topics() -> None:
    from kafka.admin import KafkaAdminClient, NewTopic
    admin = KafkaAdminClient(bootstrap_servers="[::1]:19092",
                             client_id="run-stack")
    existing = set(admin.list_topics())
    want = ["inference.requests", "inference.results", "retraining.triggers"]
    new = [NewTopic(t, num_partitions=3, replication_factor=1)
           for t in want if t not in existing]
    if new:
        admin.create_topics(new)
        print(f"[kafka] topics created: {[t.topic for t in new]}")
    else:
        print("[kafka] topics already exist")
    admin.close()


def start_prometheus() -> None:
    if port_open(PORTS["prometheus"]):
        print("[skip] prometheus already up")
        return
    (ROOT / "infra" / "prometheus" / "data").mkdir(parents=True, exist_ok=True)
    start_bg("prometheus", [
        str(ROOT / "infra" / "prometheus" / "prometheus"),
        f"--config.file={ROOT}/infra/prometheus.yml",
        f"--storage.tsdb.path={ROOT}/infra/prometheus/data",
        "--web.listen-address=localhost:9090",
    ])
    wait_port("prometheus", PORTS["prometheus"], 30)


def start_jaeger() -> None:
    if port_open(PORTS["jaeger-ui"]):
        print("[skip] jaeger already up")
        return
    env = env_with_java()
    env["COLLECTOR_OTLP_ENABLED"] = "true"
    start_bg("jaeger", [str(ROOT / "infra" / "jaeger" / "jaeger-all-in-one")], env=env)
    wait_port("jaeger", PORTS["jaeger-ui"], 30)


def start_grafana() -> None:
    if port_open(PORTS["grafana"]):
        print("[skip] grafana already up")
        return
    env = env_with_java()
    env.update({
        "GF_PATHS_PROVISIONING": str(ROOT / "infra" / "grafana-provisioning"),
        "GF_AUTH_ANONYMOUS_ENABLED": "true",
        "GF_AUTH_ANONYMOUS_ORG_ROLE": "Admin",
        "GF_SECURITY_ALLOW_EMBEDDING": "true",
    })
    start_bg("grafana", [str(ROOT / "infra" / "grafana" / "bin" / "grafana-server")],
             env=env, cwd=ROOT / "infra" / "grafana")
    wait_port("grafana", PORTS["grafana"], 90)


# --------------------------------------------------------------------------
# Python services
# --------------------------------------------------------------------------
def start_mlflow() -> None:
    if port_open(PORTS["mlflow"]):
        print("[skip] mlflow already up")
        return
    (ROOT / "data" / "mlflow-artifacts").mkdir(parents=True, exist_ok=True)
    # Slim mode is mandatory on this host: MLflow 3.x otherwise spawns
    # ~10 huey job consumers (~2.4 GB RSS) that starve the vLLM engine
    # (measured 2026-11-08). With these two flags the server is ~200 MB.
    mlflow_env = env_with_java()
    mlflow_env["MLFLOW_SERVER_ENABLE_JOB_EXECUTION"] = "false"
    mlflow_env["MLFLOW_SERVER_JOB_ENABLE_PERIODIC_TASKS"] = "false"
    start_bg("mlflow", [
        PY, "-m", "mlflow", "server",
        "--backend-store-uri", f"sqlite:///{ROOT}/data/mlflow.db",
        "--default-artifact-root", str(ROOT / "data" / "mlflow-artifacts"),
        "--host", "127.0.0.1", "--port", "5000",
    ], env=mlflow_env)
    wait_port("mlflow", PORTS["mlflow"], 90)


def build_model_if_missing() -> None:
    if (ROOT / "models" / "tiny-gpt2" / "config.json").exists():
        print("[skip] tiny model already built")
        return
    print("[model] building tiny GPT-2 locally (no downloads) ...")
    subprocess.run([PY, str(ROOT / "scripts" / "make_tiny_model.py")],
                   cwd=str(ROOT), check=True)


def register_model() -> None:
    print("[mlflow] registering model ...")
    r = subprocess.run([PY, str(ROOT / "scripts" / "register_model.py")],
                       cwd=str(ROOT), capture_output=True, text=True)
    print(r.stdout[-800:])
    if r.returncode != 0:
        print("[mlflow] register_model stderr:", r.stderr[-500:])


def start_ray_head() -> None:
    if port_open(26379):
        print("[skip] ray head already up")
        return
    shim = ROOT / "infra" / "ipv6_shim.so"
    env = {"LD_PRELOAD": str(shim), "RAY_AUTH_MODE": "disabled"}
    start_bg("ray_head", [PY, str(ROOT / "scripts" / "ray_head.py")], env=env)
    for _ in range(45):
        if port_open(26379):
            print("[ok] ray head GCS listening on :26379")
            return
        time.sleep(2)
    print("[timeout] ray head GCS not up; see logs/ray_head.log")


# Serving profile for the issue #19 model upgrade: Qwen2.5-1.5B W8A8
# through the in-process engine (see evidence/issue19_model_upgrade.json
# and REBUILD.md). This is the ONLY configuration of the 1.5B model that
# fits this host's ~6.4 GB shared memory limit.
QWEN_CONSUMER_ENV = {
    "LLMOPS_DTYPE": "bfloat16",
    "LLMOPS_PREFIX_CACHING": "1",
    "LLMOPS_KV_MB": "128",
    "LLMOPS_MAX_NUM_SEQS": "4",
    # Issue #23: align the dispatcher's admission window with the
    # engine's sequence capacity so waiting work stays in the
    # policy-ordered queue (shortest-first + aging, the consumer's
    # default policy) instead of piling up inside vLLM's FCFS queue.
    "LLMOPS_MAX_INFLIGHT": "4",
    # Issue #32: fp8 KV cache — the CPU backend genuinely uses it
    # (actor log: KV capacity 9,344 tokens vs 4,608 bf16 for the same
    # 128 MB) at ~5% TPOT cost; quality spot checks passed. Adopted
    # for the doubled long-context headroom.
    "LLMOPS_KV_CACHE_DTYPE": "fp8",
    # Issue #27: token-budget admission as the second bound. The
    # engine's KV cache holds 9,344 tokens total with fp8 KV (actor
    # startup log); 8192 keeps summed prompt+generation estimates
    # under it with margin, so the engine is not asked to preempt
    # for KV space.
    "LLMOPS_TOKEN_BUDGET": "8192",
    # Issue #22 sweep (256/512/1024 under a mixed long/short workload):
    # 256 was best or tied on every metric — short-request p50 6.0s vs
    # 7.3s (512) and 10.4s (1024), with no cost to long requests.
    "LLMOPS_MAX_NUM_BATCHED_TOKENS": "256",
    "LLMOPS_MAX_MODEL_LEN": "2048",
    "LLMOPS_EXECUTOR_BACKEND": "uni",
    "LLMOPS_ENGINE_MODE": "inproc",
    "OMP_NUM_THREADS": "2",
    "MKL_NUM_THREADS": "2",
}
QWEN_HF_BASE = ROOT / "models" / "qwen2.5-1.5b-instruct"


def start_app_services(profile: str = "smollm2") -> None:
    start_ray_head()
    shim = ROOT / "infra" / "ipv6_shim.so"
    consumer_env = {"LD_PRELOAD": str(shim), "RAY_AUTH_MODE": "disabled",
                    "RAY_ADDRESS": "127.0.0.1:26379"}
    retrain_env = None
    if profile == "qwen":
        base_env = dict(os.environ)
        base_env.update(consumer_env)
        base_env.update(QWEN_CONSUMER_ENV)
        consumer_env = base_env
        retrain_env = dict(os.environ)
        retrain_env["LLMOPS_HF_BASE"] = str(QWEN_HF_BASE)
    start_bg("consumer", [PY, str(ROOT / "app" / "consumer.py")],
             env=consumer_env)
    wait_port("consumer-metrics", PORTS["consumer-metrics"], 600)
    start_bg("gateway", [PY, "-m", "uvicorn", "app.gateway:app",
                         "--host", "127.0.0.1", "--port", "8000"])
    wait_port("gateway", PORTS["gateway"], 60)
    if profile != "qwen":
        # The autoscaler stays off for the 1.5B profile: the engine
        # already sits at the host memory edge (issue #19).
        start_bg("autoscaler", [PY, str(ROOT / "app" / "autoscaler.py")])
    start_bg("retrain_worker", [PY, str(ROOT / "app" / "retrain_worker.py")],
             env=retrain_env)


# --------------------------------------------------------------------------
def cmd_start(profile: str = "smollm2") -> None:
    start_prometheus()
    start_jaeger()
    start_grafana()
    start_kafka()
    create_topics()
    start_mlflow()
    if profile == "qwen":
        print("[qwen] models come from scripts/bootstrap.sh; "
              "skipping tiny-model build and SmolLM2 registration")
    else:
        build_model_if_missing()
        register_model()
    start_app_services(profile)
    cmd_status()


def cmd_status() -> None:
    pids = load_pids()
    print(f"{'service':<18} {'port':<6} {'pid':<8} state")
    by_port = {v: k for k, v in
               [("kafka", "kafka"), ("prometheus", "prometheus"),
                ("grafana", "grafana"), ("jaeger-ui", "jaeger"),
                ("mlflow", "mlflow"), ("gateway", "gateway"),
                ("consumer-metrics", "consumer")]}
    for name, port in PORTS.items():
        proc_name = by_port.get(name, name)
        pid = pids.get(proc_name, "")
        print(f"{name:<18} {port:<6} {str(pid):<8} "
              f"{'UP' if port_open(port) else 'down'}")


def cmd_stop() -> None:
    pids = load_pids()
    for name, pid in pids.items():
        try:
            os.killpg(os.getpgid(pid), signal.SIGTERM)
            print(f"[stop] {name} pid={pid}")
        except Exception as exc:  # noqa: BLE001
            print(f"[stop] {name}: {exc}")
    PIDFILE.unlink(missing_ok=True)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "start"
    if cmd == "start":
        profile = "qwen" if "--profile" in sys.argv and \
            sys.argv[sys.argv.index("--profile") + 1] == "qwen" \
            else "smollm2"
        cmd_start(profile)
    else:
        {"status": cmd_status, "stop": cmd_stop}[cmd]()
