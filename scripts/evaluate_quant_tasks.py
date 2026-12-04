"""Evaluate one vLLM model against the repository's deterministic task suite."""
import argparse
import json
from pathlib import Path

from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

from app.task_eval import load_tasks, score_task


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    tasks = load_tasks(args.tasks)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    prompts = [tokenizer.apply_chat_template([{"role": "user", "content": task["prompt"]}],
                                            tokenize=False, add_generation_prompt=True)
               if tokenizer.chat_template else task["prompt"] for task in tasks]
    params = [SamplingParams(temperature=0, max_tokens=int(task.get("max_new_tokens", 64)))
              for task in tasks]
    engine = LLM(model=args.model, dtype="float32", max_model_len=512,
                 max_num_seqs=4, max_num_batched_tokens=512,
                 kv_cache_memory_bytes=128 * 1024 * 1024, enforce_eager=True,
                 distributed_executor_backend="uni", enable_prefix_caching=False)
    outputs = engine.generate(prompts, params, use_tqdm=False)
    rows = [{"id": task.get("id"), "passed": score_task(task, output.outputs[0].text),
             "output": output.outputs[0].text} for task, output in zip(tasks, outputs)]
    report = {"label": args.label, "passed": sum(row["passed"] for row in rows),
              "total": len(rows), "tasks": rows}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "tasks"}), flush=True)


if __name__ == "__main__":
    main()
