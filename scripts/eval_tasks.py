"""Run the issue #17 task-level eval suite against a local model dir.

    .venv/bin/python scripts/eval_tasks.py --model models/qwen2.5-1.5b-instruct
    .venv/bin/python scripts/eval_tasks.py --model models/smollm2-135m-instruct --out evidence/tasks_smollm2.json

Greedy decoding, deterministic scorers (app/task_eval.py). Prints a
per-task table and the pass rate; optionally writes the full result
(per-task outputs included) as JSON.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.task_eval import load_tasks, run_suite  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True,
                        help="local model directory to evaluate")
    parser.add_argument("--tasks",
                        default=os.path.join(ROOT, "data", "eval_tasks.jsonl"))
    parser.add_argument("--out", default=None,
                        help="optional JSON file for the full result")
    args = parser.parse_args()

    tasks = load_tasks(args.tasks)
    result = run_suite(args.model, tasks)
    print(f"\n[task-eval] {result['model']}: "
          f"{result['passed']}/{result['total']} passed "
          f"({result['pass_rate']:.1%})")
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(result, fh, indent=2)
        print(f"[task-eval] wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
