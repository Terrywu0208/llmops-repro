"""Phase-4 station 14: quantization experiment.

Same base model (SmolLM2-135M-Instruct), same 8 prompts and greedy
64-token decoding as the Phase-3 baseline, batch=1:
  - llama.cpp GGUF F16   (Phase-3 reference leg)
  - llama.cpp GGUF Q8_0  (INT8 weights)
  - llama.cpp GGUF Q4_K_M (INT4 weights)
  - vLLM offline bf16    (the production dtype, for contrast)
Quality is reported as agreement with the F16 outputs (exact matches
out of 8 + mean word-overlap) — a proxy, not a benchmark suite.
Quantized GGUFs are produced with llama.cpp's own quantize routine
through the llama-cpp-python C bindings.
"""
from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
from baseline_compare import MODEL, PROMPTS, MAX_TOKENS  # noqa: E402

F16 = PROJECT_ROOT / "models" / "smollm2-135m-instruct-f16.gguf"
Q8 = PROJECT_ROOT / "models" / "smollm2-135m-instruct-q8_0.gguf"
Q4 = PROJECT_ROOT / "models" / "smollm2-135m-instruct-q4_k_m.gguf"


def _median(xs):
    return round(statistics.median(xs), 3)


def quantize() -> None:
    import llama_cpp

    for src, dst, ftype, label in [
        (F16, Q8, llama_cpp.LLAMA_FTYPE_MOSTLY_Q8_0, "Q8_0"),
        (F16, Q4, llama_cpp.LLAMA_FTYPE_MOSTLY_Q4_K_M, "Q4_K_M"),
    ]:
        if dst.exists():
            print(f"{label}: already exists, skipping", flush=True)
            continue
        params = llama_cpp.llama_model_quantize_default_params()
        params.ftype = ftype
        rc = llama_cpp.llama_model_quantize(
            str(src).encode(), str(dst).encode(),
            llama_cpp.byref(params)
            if hasattr(llama_cpp, "byref") else params)
        print(f"{label}: quantize rc={rc} -> {dst} "
              f"({dst.stat().st_size if dst.exists() else 0} bytes)",
              flush=True)


def run_llama_leg(path: Path, label: str, tok) -> dict:
    from llama_cpp import Llama

    t0 = time.perf_counter()
    llm = Llama(model_path=str(path), n_ctx=512, verbose=False)
    load_s = time.perf_counter() - t0
    latencies, tokens, outputs = [], 0, []
    for prompt in PROMPTS:
        text = tok.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False, add_generation_prompt=True)
        started = time.perf_counter()
        out = llm(text, max_tokens=MAX_TOKENS, temperature=0.0)
        latencies.append(time.perf_counter() - started)
        tokens += int(out["usage"]["completion_tokens"])
        outputs.append(out["choices"][0]["text"])
    del llm
    return {
        "engine": label, "load_s": round(load_s, 2),
        "size_mb": round(path.stat().st_size / 1e6, 1),
        "total_tokens": tokens,
        "tokens_per_s": round(tokens / sum(latencies), 2),
        "latency_p50_s": _median(latencies),
        "outputs": outputs,
    }


def run_vllm_bf16(tok) -> dict:
    import os
    os.environ.setdefault("VLLM_TARGET_DEVICE", "cpu")
    from vllm import LLM, SamplingParams

    t0 = time.perf_counter()
    llm = LLM(model=str(MODEL), dtype="bfloat16", enforce_eager=True,
              max_model_len=512, seed=0,
              kv_cache_memory_bytes=256 * 1024 * 1024)
    load_s = time.perf_counter() - t0
    texts = [
        tok.apply_chat_template(
            [{"role": "user", "content": p}],
            tokenize=False, add_generation_prompt=True)
        for p in PROMPTS
    ]
    sp = SamplingParams(temperature=0.0, max_tokens=MAX_TOKENS)
    latencies, tokens, outputs = [], 0, []
    for text in texts:
        started = time.perf_counter()
        out = llm.generate([text], sp)
        latencies.append(time.perf_counter() - started)
        gen = out[0].outputs[0]
        tokens += len(gen.token_ids)
        outputs.append(gen.text)
    return {
        "engine": "vLLM 0.33 CPU (bf16, offline, batch=1)",
        "load_s": round(load_s, 2), "size_mb": 270.9,
        "total_tokens": tokens,
        "tokens_per_s": round(tokens / sum(latencies), 2),
        "latency_p50_s": _median(latencies),
        "outputs": outputs,
    }


def agreement(ref: list[str], cand: list[str]) -> dict:
    exact = sum(1 for a, b in zip(ref, cand) if a.strip() == b.strip())
    overlaps = []
    for a, b in zip(ref, cand):
        wa, wb = set(a.split()), set(b.split())
        overlaps.append(len(wa & wb) / max(1, len(wa | wb)))
    return {"exact_matches_of_8": exact,
            "mean_word_overlap": round(statistics.mean(overlaps), 3)}


def main() -> int:
    from transformers import AutoTokenizer

    quantize()
    tok = AutoTokenizer.from_pretrained(str(MODEL))
    results = []
    ref_outputs = None
    for path, label in [
        (F16, "llama.cpp (GGUF F16, greedy)"),
        (Q8, "llama.cpp (GGUF Q8_0, greedy)"),
        (Q4, "llama.cpp (GGUF Q4_K_M, greedy)"),
    ]:
        if not path.exists():
            print(f"== {label} == MISSING, skipped", flush=True)
            continue
        print(f"== {label} ==", flush=True)
        leg = run_llama_leg(path, label, tok)
        if ref_outputs is None:
            ref_outputs = leg["outputs"]
            leg["agreement_vs_f16"] = {"exact_matches_of_8": 8,
                                       "mean_word_overlap": 1.0}
        else:
            leg["agreement_vs_f16"] = agreement(ref_outputs,
                                                leg["outputs"])
        results.append(leg)
        print(json.dumps({k: v for k, v in leg.items()
                          if k != "outputs"}), flush=True)
    print("== vLLM bf16 ==", flush=True)
    results.append(run_vllm_bf16(tok))
    print(json.dumps({k: v for k, v in results[-1].items()
                      if k != "outputs"}), flush=True)

    out = PROJECT_ROOT / "evidence" / "p4_quant_results.json"
    out.write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print(f"\nwrote {out}\n")
    print("| engine | size MB | load s | tok/s | p50 s | agree vs F16 |")
    print("|---|---|---|---|---|---|")
    for r in results:
        ag = r.get("agreement_vs_f16", {})
        ags = (f"{ag.get('exact_matches_of_8', '-')}/8 exact, "
               f"overlap {ag.get('mean_word_overlap', '-')}"
               if ag else "n/a (different engine)")
        print(f"| {r['engine']} | {r['size_mb']} | {r['load_s']} | "
              f"{r['tokens_per_s']} | {r['latency_p50_s']} | {ags} |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
