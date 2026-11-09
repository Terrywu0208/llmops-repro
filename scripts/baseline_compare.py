"""Three-way inference baseline on identical work (phase 3).

Same model (SmolLM2-135M-Instruct base), same 8 prompts, chat template
applied, greedy decoding, max 64 new tokens, sequential batch=1 — the
only variable is the inference engine:

  1. transformers  (the naive path: AutoModelForCausalLM.generate)
  2. vLLM          (this project's serving engine, offline LLM API)
  3. llama.cpp     (GGUF F16 via llama-cpp-python, if available)

Reports load time, per-prompt latency, total wall and tokens/sec so
the report can state what vLLM actually buys over the naive path.

Usage: python scripts/baseline_compare.py [--skip-llama] [--skip-vllm]
Must run under `if __name__ == "__main__"` (vLLM multiprocessing).
Writes evidence/baseline_results.json.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EVIDENCE = PROJECT_ROOT / "evidence"
MODEL = PROJECT_ROOT / "models" / "smollm2-135m-instruct"
GGUF = PROJECT_ROOT / "models" / "smollm2-135m-instruct-f16.gguf"
MAX_TOKENS = 64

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


def _median(values: list[float]) -> float:
    return round(statistics.median(values), 3) if values else 0.0


def run_transformers() -> dict:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(str(MODEL))
    model = AutoModelForCausalLM.from_pretrained(str(MODEL), torch_dtype=torch.float32)
    model.eval()
    load_s = time.perf_counter() - t0

    latencies, tokens = [], 0
    with torch.no_grad():
        for prompt in PROMPTS:
            text = tok.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False, add_generation_prompt=True,
            )
            enc = tok(text, return_tensors="pt")
            started = time.perf_counter()
            out = model.generate(
                **enc, max_new_tokens=MAX_TOKENS, do_sample=False,
                pad_token_id=tok.eos_token_id,
            )
            latencies.append(time.perf_counter() - started)
            tokens += int(out.shape[1] - enc["input_ids"].shape[1])
    return {
        "engine": "transformers (fp32, greedy)",
        "load_s": round(load_s, 2),
        "prompts": len(PROMPTS),
        "total_tokens": tokens,
        "wall_s": round(sum(latencies), 2),
        "tokens_per_s": round(tokens / sum(latencies), 2),
        "latency_p50_s": _median(latencies),
    }


def run_vllm() -> dict:
    import os

    os.environ.setdefault("VLLM_TARGET_DEVICE", "cpu")
    from vllm import LLM, SamplingParams
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(MODEL))
    t0 = time.perf_counter()
    llm = LLM(
        model=str(MODEL), enforce_eager=True, max_model_len=512,
        max_num_seqs=4, dtype="float32", kv_cache_memory_bytes=256 * 1024 * 1024,
    )
    load_s = time.perf_counter() - t0
    formatted = [
        tok.apply_chat_template(
            [{"role": "user", "content": p}], tokenize=False,
            add_generation_prompt=True,
        )
        for p in PROMPTS
    ]
    params = SamplingParams(max_tokens=MAX_TOKENS, temperature=0.0)
    latencies, tokens = [], 0
    for prompt in formatted:  # sequential: one request at a time
        started = time.perf_counter()
        outs = llm.generate([prompt], params)
        latencies.append(time.perf_counter() - started)
        tokens += len(outs[0].outputs[0].token_ids)
    return {
        "engine": "vLLM 0.33 CPU (fp32, offline, batch=1)",
        "load_s": round(load_s, 2),
        "prompts": len(PROMPTS),
        "total_tokens": tokens,
        "wall_s": round(sum(latencies), 2),
        "tokens_per_s": round(tokens / sum(latencies), 2),
        "latency_p50_s": _median(latencies),
    }


def run_llama() -> dict:
    from llama_cpp import Llama
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(MODEL))
    t0 = time.perf_counter()
    llm = Llama(model_path=str(GGUF), n_ctx=512, verbose=False)
    load_s = time.perf_counter() - t0
    latencies, tokens = [], 0
    for prompt in PROMPTS:
        text = tok.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False, add_generation_prompt=True,
        )
        started = time.perf_counter()
        out = llm(text, max_tokens=MAX_TOKENS, temperature=0.0)
        latencies.append(time.perf_counter() - started)
        tokens += int(out["usage"]["completion_tokens"])
    return {
        "engine": "llama.cpp (GGUF F16, greedy)",
        "load_s": round(load_s, 2),
        "prompts": len(PROMPTS),
        "total_tokens": tokens,
        "wall_s": round(sum(latencies), 2),
        "tokens_per_s": round(tokens / sum(latencies), 2),
        "latency_p50_s": _median(latencies),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-llama", action="store_true")
    parser.add_argument("--skip-vllm", action="store_true")
    parser.add_argument("--skip-transformers", action="store_true")
    args = parser.parse_args()

    results = []
    if not args.skip_transformers:
        print("== transformers ==", flush=True)
        results.append(run_transformers())
        print(json.dumps(results[-1]), flush=True)
    if not args.skip_vllm:
        print("== vLLM ==", flush=True)
        results.append(run_vllm())
        print(json.dumps(results[-1]), flush=True)
    if not args.skip_llama:
        if GGUF.exists():
            print("== llama.cpp ==", flush=True)
            try:
                results.append(run_llama())
                print(json.dumps(results[-1]), flush=True)
            except Exception as exc:  # noqa: BLE001
                print(f"llama.cpp failed: {type(exc).__name__}: {exc}", flush=True)
        else:
            print(f"llama.cpp skipped: {GGUF} not found", flush=True)

    EVIDENCE.mkdir(parents=True, exist_ok=True)
    out_path = EVIDENCE / "baseline_results.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nwrote {out_path}")
    print("\n| engine | load s | tok/s | p50 latency s |")
    print("|---|---|---|---|")
    for r in results:
        print(f"| {r['engine']} | {r['load_s']} | {r['tokens_per_s']} | {r['latency_p50_s']} |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
