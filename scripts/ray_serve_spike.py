"""Issue #18: Ray Serve comparison spike (time-boxed, no prod changes).

Question: should the serving layer (today: a hand-rolled Ray actor
pool + a FastAPI stream relay inside the consumer) migrate to Ray
Serve? Method: run the SAME workload against both serving layers,
same model, same engine configuration, same sampling, same SSE wire
format — one arm at a time so the two engines never share the box.

    # Arm A (existing path): consumer already running (SmolLM2,
    # in-process engine), stream service on :8003
    .venv/bin/python scripts/ray_serve_spike.py --arm consumer

    # Arm B (Ray Serve): starts a Serve deployment on :8005 against
    # the already-running Ray head, benchmarks it, shuts it down
    LD_PRELOAD=infra/ipv6_shim.so .venv/bin/python \
        scripts/ray_serve_spike.py --arm serve

The Serve replica deliberately mirrors the consumer actor's engine
pattern (issue #19 in-process LLMEngine + a driver thread fanning
deltas out to per-request queues) so the comparison isolates the
SERVING FRAMEWORK (Serve ingress/scheduling vs the hand-rolled pool
and relay), not the engine. Results are printed as JSON; the caller
stores them under evidence/.
"""
import argparse
import asyncio
import json
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

PROMPTS = [
    "What is the capital of France? Answer in one sentence.",
    "Explain what a queue is in computer science, in two sentences.",
    "Give one tip for staying healthy while working at a desk.",
    "What does a database index do? Answer briefly.",
    "Summarize why the sky is blue in one or two sentences.",
    "Name three primary colors and one fact about each.",
    "What is the difference between a virus and a bacterium?",
    "Describe how a bicycle stays upright, in two sentences.",
]
MAX_TOKENS = 48


def _pct(values, pct):
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, int(round((pct / 100.0) * (len(ordered) - 1))))
    return ordered[idx]


# ---------------------------------------------------------------------------
# Benchmark client (identical for both arms: POST /stream, SSE deltas)
# ---------------------------------------------------------------------------
async def _one_request(client, url, prompt):
    import httpx

    started = time.perf_counter()
    first_token_at = None
    tokens = 0
    stats = {}
    async with client.stream(
            "POST", url, json={"prompt": prompt,
                               "max_tokens": MAX_TOKENS}) as resp:
        resp.raise_for_status()
        async for line in resp.aiter_lines():
            if not line.startswith("data: "):
                continue
            payload = json.loads(line[6:])
            if "token" in payload:
                if first_token_at is None:
                    first_token_at = time.perf_counter()
                tokens += 1
            elif payload.get("done"):
                stats = payload.get("stats") or {}
    ended = time.perf_counter()
    return {
        "latency_s": ended - started,
        "ttft_s": (first_token_at - started) if first_token_at else 0.0,
        "output_tokens": int(stats.get("output_tokens", tokens)),
    }


async def _run_level(url, concurrency, n):
    import httpx

    sem = asyncio.Semaphore(concurrency)

    async with httpx.AsyncClient(timeout=httpx.Timeout(600.0),
                                 trust_env=False) as client:
        async def guarded(i):
            async with sem:
                return await _one_request(
                    client, url, PROMPTS[i % len(PROMPTS)])

        t0 = time.perf_counter()
        rows = await asyncio.gather(*(guarded(i) for i in range(n)))
        wall = time.perf_counter() - t0
    total_tokens = sum(r["output_tokens"] for r in rows)
    return {
        "concurrency": concurrency,
        "n": n,
        "wall_s": round(wall, 3),
        "req_per_s": round(n / wall, 3),
        "tokens_per_s": round(total_tokens / wall, 2),
        "latency_p50_s": round(_pct([r["latency_s"] for r in rows], 50), 3),
        "latency_p95_s": round(_pct([r["latency_s"] for r in rows], 95), 3),
        "ttft_p50_s": round(_pct([r["ttft_s"] for r in rows], 50), 3),
    }


def benchmark(url, levels=(1, 4), n=12, rounds=2):
    report = {"url": url, "levels": {}}
    for level in levels:
        per_round = []
        for r in range(rounds):
            per_round.append(asyncio.run(_run_level(url, level, n)))
            print(f"[spike] level={level} round={r + 1}: {per_round[-1]}",
                  flush=True)
        med = {}
        for key in per_round[0]:
            if isinstance(per_round[0][key], (int, float)):
                med[key] = round(statistics.median(
                    [row[key] for row in per_round]), 3)
        med["concurrency"] = level
        med["n"] = n
        report["levels"][str(level)] = med
    return report


# ---------------------------------------------------------------------------
# Arm B: the Ray Serve deployment (in-process engine, consumer pattern)
# ---------------------------------------------------------------------------
def run_serve_arm(model_path: str, port: int) -> dict:
    import threading
    import uuid

    import ray
    from fastapi import FastAPI
    from ray import serve
    from starlette.requests import Request
    from starlette.responses import StreamingResponse

    try:
        import ray._private.services as _ray_services

        _ray_services.get_node_ip_address = lambda address=None: "::1"
    except Exception:
        pass
    ray.init(address=os.environ.get("RAY_ADDRESS", "127.0.0.1:26379"),
             ignore_reinit_error=True)

    app = FastAPI()

    @serve.deployment(num_replicas=1)
    @serve.ingress(app)
    class SpikeLLM:
        def __init__(self, model_path: str):
            import queue as _queue

            from vllm import SamplingParams
            from vllm.engine.arg_utils import EngineArgs
            from vllm.v1.engine.llm_engine import LLMEngine

            self._sp = SamplingParams
            self._requests = {}          # rid -> dict(outputs, done, text)
            self._lock = threading.Lock()
            self._add_queue = _queue.Queue()
            os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
            try:
                args = EngineArgs(
                    model=model_path, dtype="bfloat16",
                    enable_prefix_caching=True,
                    kv_cache_memory_bytes=64 * 1024 * 1024,
                    max_num_seqs=4, enforce_eager=True,
                    # The model's native 8192 context needs 0.18 GiB
                    # of KV for a single full-length sequence — more
                    # than the 64 MiB budget — and vLLM refuses to
                    # build. 2048 fits (est. max 2688) and is far above
                    # anything this workload sends (< 150 tokens).
                    max_model_len=2048,
                    distributed_executor_backend="uni",
                )
                self._llm = LLMEngine.from_engine_args(args)
            finally:
                os.environ.pop("VLLM_ENABLE_V1_MULTIPROCESSING", None)
            from transformers import AutoTokenizer

            self._tok = AutoTokenizer.from_pretrained(model_path)
            # Warmup probe (synchronously, before the driver thread
            # starts) so "ready" means the engine can generate.
            self._llm.add_request(
                "warmup", self._format("Hello"),
                self._sp(max_tokens=1, temperature=0.0))
            while True:
                outs = self._llm.step()
                if outs and outs[0].finished:
                    break
            self._driver = threading.Thread(target=self._drive,
                                            name="spike-driver",
                                            daemon=True)
            self._driver.start()

        def _format(self, prompt: str) -> str:
            tok = self._tok
            if tok is None or not getattr(tok, "chat_template", None):
                return prompt
            try:
                return tok.apply_chat_template(
                    [{"role": "user", "content": prompt}],
                    tokenize=False, add_generation_prompt=True)
            except Exception:  # noqa: BLE001
                return prompt

        def _drive(self):
            import queue as _queue_mod

            while True:
                # Non-blocking add poll: a blocking get here (the first
                # version used timeout=0.05) throttles the engine step
                # rate to ~20/s and roughly doubles per-token latency —
                # measured, then fixed; see evidence/issue18_ray_serve.
                try:
                    while True:
                        rid, prompt, max_tokens = self._add_queue.get_nowait()
                        self._llm.add_request(
                            rid, self._format(prompt),
                            self._sp(max_tokens=max_tokens,
                                     temperature=0.0))
                except _queue_mod.Empty:
                    pass
                with self._lock:
                    active = [r for r, s in self._requests.items()
                              if not s["done"]]
                if not active:
                    time.sleep(0.005)
                    continue
                try:
                    outputs = self._llm.step()
                except Exception as exc:  # noqa: BLE001
                    with self._lock:
                        for rid in active:
                            state = self._requests[rid]
                            state["error"] = f"{type(exc).__name__}: {exc}"
                            state["done"] = True
                            state["loop"].call_soon_threadsafe(
                                state["event"].set)
                    continue
                for out in outputs:
                    with self._lock:
                        state = self._requests.get(out.request_id)
                        if state is None:
                            continue
                        text = out.outputs[0].text if out.outputs else ""
                        new = text[len(state["text"]):]
                        state["text"] = text
                        if new:
                            state["deltas"].append(new)
                        if out.finished:
                            state["done"] = True
                            state["output_tokens"] = len(
                                out.outputs[0].token_ids) if out.outputs else 0
                        state["loop"].call_soon_threadsafe(
                            state["event"].set)

        async def _generate(self, rid, prompt, max_tokens):
            import asyncio as _aio

            loop = _aio.get_running_loop()
            event = _aio.Event()
            state = {"deltas": [], "done": False, "text": "",
                     "output_tokens": 0, "error": None, "event": event,
                     "loop": loop}
            with self._lock:
                self._requests[rid] = state
            self._add_queue.put((rid, prompt, max_tokens))
            seen = 0
            started = time.perf_counter()
            first_at = None
            while True:
                await event.wait()
                event.clear()
                with self._lock:
                    fresh = state["deltas"][seen:]
                    seen = len(state["deltas"])
                    done = state["done"]
                for delta in fresh:
                    if first_at is None:
                        first_at = time.perf_counter()
                    yield delta
                if done:
                    break
            gen_s = time.perf_counter() - started
            stats = {
                "text": state["text"],
                "output_tokens": state["output_tokens"],
                "gen_seconds": round(gen_s, 3),
                "ttft_seconds": round(
                    (first_at - started) if first_at else 0.0, 3),
                "tpot_seconds": 0.0,
            }
            if state["error"]:
                stats["error"] = state["error"]
            with self._lock:
                self._requests.pop(rid, None)
            yield {"__stats__": stats}

        @app.post("/stream")
        async def stream(self, request: Request):
            payload = await request.json()
            prompt = str(payload.get("prompt", "")).strip()
            max_toks = max(1, min(512, int(payload.get("max_tokens") or 128)))
            rid = "spike-" + uuid.uuid4().hex

            async def body():
                stats = {}
                async for item in self._generate(rid, prompt, max_toks):
                    if isinstance(item, dict):
                        stats = item["__stats__"]
                    else:
                        yield f"data: {json.dumps({'token': item})}\n\n"
                yield f"data: {json.dumps({'done': True, 'stats': stats})}\n\n"

            return StreamingResponse(body(), media_type="text/event-stream")

    t0 = time.perf_counter()
    serve.start(http_options={"host": "127.0.0.1", "port": port})
    serve.run(SpikeLLM.bind(model_path), name="spike",
              route_prefix="/", blocking=False)
    # Readiness via the Serve status API, NOT an HTTP health check:
    # this process runs under the IPv6 LD_PRELOAD shim (needed for
    # Ray's gRPC), and under the shim its IPv4 loopback connects to
    # the Serve proxy hang — the sandbox's IPv4-overlay disease. The
    # benchmark client therefore runs as a subprocess WITHOUT the
    # shim, exactly like the Arm A client process.
    deadline = time.time() + 600
    while time.time() < deadline:
        try:
            app_status = serve.status().applications["spike"].status
        except Exception:  # noqa: BLE001 - not registered yet
            app_status = None
        if str(app_status) in ("RUNNING", "ApplicationStatus.RUNNING"):
            break
        time.sleep(3)
    else:
        raise TimeoutError("Ray Serve app did not reach RUNNING")
    ready_s = time.perf_counter() - t0
    print(f"[spike] serve deployment ready in {ready_s:.1f}s", flush=True)
    try:
        import subprocess

        env = {k: v for k, v in os.environ.items() if k != "LD_PRELOAD"}
        proc = subprocess.run(
            [sys.executable, os.path.abspath(__file__), "--arm", "client",
             "--url", f"http://127.0.0.1:{port}/stream"],
            capture_output=True, text=True, env=env, timeout=1200)
        sys.stdout.write(proc.stdout)
        sys.stderr.write(proc.stderr)
        if proc.returncode != 0:
            raise RuntimeError(f"benchmark client failed rc={proc.returncode}")
        report = json.loads(proc.stdout[proc.stdout.index("{"):])
    finally:
        serve.shutdown()
    report["arm"] = "ray-serve"
    report["deploy_ready_seconds"] = round(ready_s, 1)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=["consumer", "serve", "client"],
                        required=True)
    parser.add_argument("--model",
                        default="models/smollm2-135m-instruct-v6")
    parser.add_argument("--port", type=int, default=8005)
    parser.add_argument("--url", default=None,
                        help="client arm: stream endpoint to benchmark")
    args = parser.parse_args()
    if args.arm == "client":
        report = benchmark(args.url)
        print(json.dumps(report, indent=2), flush=True)
        return 0
    if args.arm == "consumer":
        report = benchmark("http://127.0.0.1:8003/stream")
        report["arm"] = "consumer-stream"
    else:
        model_path = os.path.abspath(args.model)
        report = run_serve_arm(model_path, args.port)
    print(json.dumps(report, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
