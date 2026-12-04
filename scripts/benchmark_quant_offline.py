"""Measure a local vLLM model with fixed prompts and save raw outputs.

Run each model in a separate process with the same CPU and engine settings.
This is an offline engine test, not an end-to-end gateway benchmark.
"""
import argparse
import json
import statistics
import time
from pathlib import Path

from vllm import LLM, SamplingParams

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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=3)
    args = parser.parse_args()
    engine = LLM(model=args.model, dtype="float32", max_model_len=128,
                 max_num_seqs=4, max_num_batched_tokens=128,
                 kv_cache_memory_bytes=128 * 1024 * 1024,
                 enforce_eager=True, distributed_executor_backend="uni",
                 enable_prefix_caching=False)
    # Fixed output work avoids comparing different token counts when one
    # quantized model happens to emit EOS earlier than the other.
    params = SamplingParams(temperature=0, max_tokens=32, ignore_eos=True)
    engine.generate([PROMPTS[0]], params, use_tqdm=False)
    rounds = []
    for number in range(1, args.rounds + 1):
        start = time.perf_counter()
        outputs = engine.generate(PROMPTS, params, use_tqdm=False)
        seconds = time.perf_counter() - start
        generated = [output.outputs[0] for output in outputs]
        tokens = sum(len(output.token_ids) for output in generated)
        row = {"round": number, "seconds": seconds, "output_tokens": tokens,
               "tokens_per_second": tokens / seconds,
               "texts": [output.text for output in generated]}
        rounds.append(row)
        print(json.dumps({k: v for k, v in row.items() if k != "texts"}), flush=True)
    data = {"label": args.label, "model": args.model, "max_tokens": 32, "ignore_eos": True,
            "max_num_seqs": 4, "prompt_count": len(PROMPTS), "rounds": rounds,
            "median_tokens_per_second": statistics.median(r["tokens_per_second"] for r in rounds)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
