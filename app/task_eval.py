"""Issue #17: task-level evaluation for the promotion gate.

Perplexity (the issue #1/#11 gate) measures how surprised a model is
by held-out text. It does NOT measure whether the model can still DO
anything: follow an instruction, emit valid JSON, answer a factual
question, produce a list of the right length. A LoRA candidate can
improve held-out perplexity while quietly losing those abilities —
the classic silent-regression shape a promotion gate exists to catch.

This module adds a small, fixed suite of tasks with DETERMINISTIC
scorers (no LLM judge, no sampling: greedy decoding, pure string
checks) across three scorer types:

- ``contains``: a normalized expected answer (any of several accepted
  alternatives) appears in the output. Short alphanumeric answers
  (<= 3 chars, or pure numbers like "42") must match on a token
  boundary, so "no" does not pass inside "know" and "42" not in "420".
- ``json``: the output contains a JSON object; it must parse and every
  expected key/value must match (values compared normalized).
- ``count``: the output is a list (one item per line, bullets and
  numbering stripped; comma-separated as a fallback) with exactly the
  expected number of items.

The gate rule mirrors the perplexity forgetting check: the candidate
may fail at most ``max_regression`` MORE tasks than the base model
(default 1). Scorers and the rule are pure stdlib and unit-tested;
only ``run_suite`` needs torch/transformers, and it loads one model at
a time and frees it before returning.
"""
from __future__ import annotations

import gc
import json
import re
from pathlib import Path


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", str(text).strip().lower())


def _matches_alternative(output: str, alternative: str) -> bool:
    norm_out = _normalize(output)
    norm_alt = _normalize(alternative)
    if not norm_alt:
        return False
    if norm_alt.isdigit() or re.fullmatch(r"[a-z0-9]{1,3}", norm_alt):
        return re.search(
            rf"(?<![a-z0-9]){re.escape(norm_alt)}(?![a-z0-9])",
            norm_out) is not None
    return norm_alt in norm_out


def score_contains(output: str, expected) -> bool:
    alternatives = expected if isinstance(expected, list) else [expected]
    return any(_matches_alternative(output, alt) for alt in alternatives)


def _extract_json(output: str):
    text = str(output)
    start, end = text.find("{"), text.rfind("}")
    candidates = []
    if 0 <= start < end:
        candidates.append(text[start:end + 1])
    candidates.append(text.strip())
    for cand in candidates:
        try:
            return json.loads(cand)
        except (ValueError, TypeError):
            continue
    return None


def score_json(output: str, expected) -> bool:
    obj = _extract_json(output)
    if not isinstance(obj, dict):
        return False
    for key, value in (expected or {}).items():
        if key not in obj:
            return False
        if _normalize(obj[key]) != _normalize(value):
            return False
    return True


def _segment_items(output: str) -> list:
    text = re.sub(r"```[a-zA-Z]*", " ", str(output))
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if len(lines) > 1 and lines[0].endswith(":"):
        lines = lines[1:]  # an intro line like "The four seasons are:"
    items = []
    for ln in lines:
        ln = re.sub(r"^(?:[-*•]|\d{1,2}[.)])\s*", "", ln).strip()
        if ln:
            items.append(ln)
    if len(items) <= 1 and "," in text:
        body = text.split(":", 1)[-1] if ":" in text else text
        items = [p.strip() for p in body.split(",") if p.strip()]
    return items


def score_count(output: str, expected_count) -> bool:
    return len(_segment_items(output)) == int(expected_count)


def score_task(task: dict, output: str) -> bool:
    kind = task.get("type")
    if kind == "contains":
        return score_contains(output, task.get("expected"))
    if kind == "json":
        return score_json(output, task.get("expected"))
    if kind == "count":
        return score_count(output, task.get("expected_count"))
    raise ValueError(f"unknown task type: {kind!r}")


def task_gate_ok(candidate_passed: int, base_passed: int,
                 max_regression: int = 1) -> bool:
    """The candidate may fail at most `max_regression` more tasks
    than the base model failed."""
    return candidate_passed >= base_passed - max_regression


def load_tasks(path) -> list:
    tasks = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                tasks.append(json.loads(line))
    return tasks


def run_suite(model_path, tasks: list, log=print) -> dict:
    """Greedy-generate every task on one model and score the outputs.

    Loads the model (bf16) itself and frees it before returning, so
    callers can evaluate several models sequentially in one process.
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_path = str(model_path)
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_path, torch_dtype=torch.bfloat16)
    model.eval()
    per_task = []
    try:
        for task in tasks:
            if getattr(tokenizer, "chat_template", None):
                prompt_text = tokenizer.apply_chat_template(
                    [{"role": "user", "content": task["prompt"]}],
                    tokenize=False, add_generation_prompt=True)
            else:
                prompt_text = task["prompt"]
            inputs = tokenizer(prompt_text, return_tensors="pt")
            with torch.no_grad():
                out = model.generate(
                    **inputs,
                    max_new_tokens=int(task.get("max_new_tokens", 64)),
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                )
            text = tokenizer.decode(
                out[0][inputs["input_ids"].shape[1]:],
                skip_special_tokens=True)
            passed = score_task(task, text)
            per_task.append({
                "id": task.get("id"),
                "type": task.get("type"),
                "passed": passed,
                "output_excerpt": text.strip()[:160],
            })
            log(f"[task-eval] {task.get('id')}: "
                f"{'PASS' if passed else 'FAIL'} - {text.strip()[:80]!r}")
    finally:
        del model
        gc.collect()
    passed_count = sum(1 for t in per_task if t["passed"])
    return {
        "model": Path(model_path).name,
        "total": len(per_task),
        "passed": passed_count,
        "pass_rate": passed_count / len(per_task) if per_task else 0.0,
        "per_task": per_task,
    }
