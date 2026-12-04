"""Trigger-based retraining worker for the local LLMOps reproduction.

Pipeline position: the last stage of the MLOps loop. Consumes Kafka
topic ``retraining.triggers`` (published by app/drift.py when Evidently
detects drift) and retrains the production model on the shifted-domain
corpus (data/corpus_shifted.txt).

Phase 2 behaviour:
- Base model: the Hugging Face model in models/smollm2-135m-instruct
  (falls back to the locally built tiny GPT-2 if that dir is absent).
- Method: LoRA fine-tuning (peft, r=8, alpha=16, target q/v proj) for
  the 135M model — the standard cheap-adaptation method; full
  fine-tuning for the tiny fallback model.
- Training performance monitoring: every step logs loss, step time,
  tokens/sec and process RSS to MLflow (experiment
  "llmops-retraining"), so the training run has a real loss curve and
  throughput numbers, not just a final scalar.
- Evaluation gate (the promotion rule, phase 3: DUAL gate): perplexity
  is measured BEFORE and AFTER training on TWO held-out sets:
  (a) 12 held-out lines of the shifted corpus (the new domain) — the
      retrained model must IMPROVE here, proving it adapted;
  (b) 12 lines of the ORIGINAL corpus (data/corpus.txt, never trained
      on in this run) — the retrained model must not regress by more
      than FORGET_TOLERANCE (20%), proving adaptation did not cause
      catastrophic forgetting of the original domain.
  The new model is registered in the MLflow registry and hot-swapped
  into serving ONLY if BOTH gates pass; otherwise the run is logged
  as rejected and production keeps the old model.
- On promotion: writes the new model path to data/active_model.txt and
  touches data/reload_model.flag so the consumer rebuilds its Ray
  actor pool on the new version.

Usage:
    python app/retrain_worker.py          # block, consuming Kafka
    python app/retrain_worker.py --once   # one training run, no Kafka

Local only, CPU only, zero cost.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
from pathlib import Path

# Gate arithmetic lives in gate_policy (pure stdlib, unit-tested —
# issue #11); this worker only measures perplexities and calls it.
try:
    from app.gate_policy import evaluate_gate
except Exception:  # noqa: BLE001
    from gate_policy import evaluate_gate  # type: ignore[no-redef]

# Issue #17: task-level gate (deterministic task suite, app/task_eval.py).
try:
    from app.task_eval import load_tasks, run_suite, task_gate_ok
except Exception:  # noqa: BLE001
    from task_eval import load_tasks, run_suite, task_gate_ok  # type: ignore[no-redef]

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "data"
LOGS_DIR = BASE_DIR / "logs"
HF_BASE_MODEL = Path(
    os.environ.get("LLMOPS_HF_BASE") or (MODELS_DIR / "smollm2-135m-instruct"))
TINY_BASE_MODEL = MODELS_DIR / "tiny-gpt2"
CORPUS_CANDIDATES = [DATA_DIR / "corpus_shifted.txt", DATA_DIR / "corpus.txt"]
ACTIVE_MODEL_FILE = DATA_DIR / "active_model.txt"
RELOAD_FLAG = DATA_DIR / "reload_model.flag"
RETRAIN_LOG = LOGS_DIR / "retrain.log"

KAFKA_BOOTSTRAP = os.environ.get("KAFKA_BOOTSTRAP_SERVERS", "[::1]:19092")
RETRAIN_TOPIC = os.environ.get("LLMOPS_RETRAIN_TOPIC", "retraining.triggers")
CONSUMER_GROUP = os.environ.get("LLMOPS_RETRAIN_GROUP", "retrain-worker")
MLFLOW_TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000")
MLFLOW_EXPERIMENT = os.environ.get("LLMOPS_MLFLOW_EXPERIMENT", "llmops-retraining")

TRAIN_STEPS = 30
BATCH_LINES = 4
MAX_LEN = 128
EVAL_HOLDOUT_LINES = 32
ORIG_EVAL_LINES = 40
FORGET_TOLERANCE = 1.20  # original-domain perplexity may grow at most 20%
# Phase-4 station 19: the candidate must also not lose to the model
# currently in production (the incumbent). Beating the base model is
# not enough once a good version is already serving — a candidate
# that is worse than the incumbent would regress production.
#
# Issue #1 policy (decided from measurement, not by feel): the gate
# scores candidate and incumbent on the SAME lines, so the noise
# that matters is the standard error of the paired per-line loss
# difference. A paired bootstrap over the actual v3/v4 gate pair
# (scripts/issue1_eval_noise.py, evidence/issue1_eval_noise.json)
# measured the 95% CI half-width of that difference at +/-1.86%
# (shifted) and +/-2.24% (original) with the old 12-line sets, and
# +/-1.11% / +/-1.24% at the enlarged 32/40-line sets above. The
# tolerances below are ~1.4-2x those enlarged-set half-widths:
# strict (tolerance 1.00) would falsely reject a truly-equal
# candidate about half the time, while the old 2%/5% values were
# looser than the noise requires. Re-measure before changing the
# eval sizes again.
INCUMBENT_TOLERANCE = 1.015       # new-domain vs incumbent: 1.5%
INCUMBENT_FORGET_TOLERANCE = 1.025  # original-domain vs incumbent: 2.5%
# Issue #17: perplexity alone cannot see a candidate that lost the
# ability to follow instructions, emit JSON or answer facts. The task
# gate runs the fixed deterministic suite in data/eval_tasks.jsonl on
# base and candidate; the candidate may fail at most
# TASK_EVAL_MAX_REGRESSION more tasks than the base. Disable with
# LLMOPS_TASK_EVAL=0. If the suite file is absent the gate is skipped;
# if the suite exists but evaluation errors, the gate fails closed —
# a gate that cannot run must not promote.
TASK_EVAL_ENABLED = os.environ.get("LLMOPS_TASK_EVAL", "1") != "0"
TASK_EVAL_MAX_REGRESSION = int(
    os.environ.get("LLMOPS_TASK_EVAL_MAX_REGRESSION", "1"))
TASKS_FILE = DATA_DIR / "eval_tasks.jsonl"
ORIG_CORPUS = DATA_DIR / "corpus.txt"
LORA_R = 8
LORA_ALPHA = 16
LORA_LR = 1e-4
FULLFT_LR = 5e-4


def log(msg: str) -> None:
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    try:
        LOGS_DIR.mkdir(parents=True, exist_ok=True)
        with RETRAIN_LOG.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")
    except Exception:
        pass


def pick_base_model() -> Path:
    return HF_BASE_MODEL if HF_BASE_MODEL.exists() else TINY_BASE_MODEL


def next_version_dir(base: Path) -> Path:
    """models/<base-name>-v{N}, N starting at 2 and incrementing."""
    pattern = re.compile(re.escape(base.name) + r"-v(\d+)$")
    existing = []
    if MODELS_DIR.exists():
        for p in MODELS_DIR.iterdir():
            m = pattern.match(p.name)
            if p.is_dir() and m:
                existing.append(int(m.group(1)))
    n = (max(existing) + 1) if existing else 2
    candidate = MODELS_DIR / f"{base.name}-v{n}"
    while candidate.exists():
        n += 1
        candidate = MODELS_DIR / f"{base.name}-v{n}"
    return candidate


def _load_corpus_lines() -> list[str]:
    for path in CORPUS_CANDIDATES:
        if path.exists():
            lines = [
                ln.strip()
                for ln in path.read_text(encoding="utf-8", errors="ignore").splitlines()
                if ln.strip()
            ]
            if lines:
                log(f"corpus: {path} ({len(lines)} lines)")
                return lines
    log("corpus: no corpus file found, using built-in fallback lines")
    return [
        "the inference server batches requests in memory",
        "kafka decouples ingestion from slow model inference",
        "prometheus scrapes metrics and grafana shows dashboards",
        "data drift triggers retraining of the model",
        "opentelemetry traces flow into jaeger for inspection",
        "ray actors scale replicas when the queue grows deep",
    ] * 4


def _load_orig_eval_lines() -> list[str]:
    """Deterministic spread sample of the ORIGINAL-domain corpus for
    the forgetting check (never part of this run's training data)."""
    if not ORIG_CORPUS.exists():
        return []
    lines = [
        ln.strip()
        for ln in ORIG_CORPUS.read_text(encoding="utf-8", errors="ignore").splitlines()
        if ln.strip()
    ]
    if len(lines) <= ORIG_EVAL_LINES:
        return lines
    stride = max(1, len(lines) // ORIG_EVAL_LINES)
    return lines[::stride][:ORIG_EVAL_LINES]


def _perplexity(model, tokenizer, lines: list[str], device) -> float:
    """Mean-loss perplexity of `model` on `lines` (lower is better)."""
    import torch

    model.eval()
    losses = []
    with torch.no_grad():
        for line in lines:
            enc = tokenizer(
                line, return_tensors="pt", truncation=True, max_length=MAX_LEN
            )
            input_ids = enc["input_ids"].to(device)
            out = model(input_ids=input_ids, labels=input_ids)
            losses.append(float(out.loss.item()))
    return math.exp(sum(losses) / max(1, len(losses)))


def _rss_mb() -> float:
    try:
        import psutil

        return psutil.Process().memory_info().rss / 1e6
    except Exception:
        return 0.0


def _mlflow_finish(
    params: dict,
    step_series: dict[str, list[float]],
    summary: dict,
    model_dir: Path,
    artifact_name: str,
    registry_name: str,
    promote: bool,
) -> None:
    """Log the run (per-step metrics + summary + artifacts) to MLflow;
    register a registry version only when the eval gate promoted the
    model. Fully try/except wrapped: MLflow being down never loses the
    training result."""
    try:
        import mlflow

        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        mlflow.set_experiment(MLFLOW_EXPERIMENT)
        with mlflow.start_run(run_name=f"retrain-{model_dir.name}"):
            mlflow.log_params(params)
            for metric_name, values in step_series.items():
                for i, value in enumerate(values):
                    mlflow.log_metric(metric_name, value, step=i + 1)
            mlflow.log_metrics(summary)
            mlflow.log_param("model_path", str(model_dir))
            try:
                mlflow.log_artifacts(str(model_dir), artifact_path=artifact_name)
            except Exception as art_exc:
                log(f"mlflow: artifact log skipped ({art_exc})")
            run_id = mlflow.active_run().info.run_id if mlflow.active_run() else None
        log(f"mlflow: logged run {run_id} to {MLFLOW_TRACKING_URI}")
        if not promote:
            log("mlflow: gate rejected the model; not registering")
            return
        try:
            from mlflow.tracking import MlflowClient

            client = MlflowClient(tracking_uri=MLFLOW_TRACKING_URI)
            try:
                client.create_registered_model(registry_name)
            except Exception:
                pass  # already exists
            mv = client.create_model_version(
                name=registry_name,
                source=f"runs:/{run_id}/{artifact_name}",
                run_id=run_id,
            )
            log(f"mlflow: registered {registry_name} version {mv.version}")
        except Exception as reg_exc:
            log(f"mlflow: registry skipped ({reg_exc})")
    except Exception as exc:
        log(f"mlflow: server unavailable, training result kept local ({exc})")


def run_training(trigger: dict | None = None) -> Path:
    """Run one real CPU training pass with an eval gate.

    Returns the candidate model dir (promoted or not — check the log /
    MLflow `gate_passed` metric for the decision)."""
    if os.environ.get("LLMOPS_REQUIRE_EVAL_CORPORA", "0") == "1":
        try:
            from app.retrain_data import validate_retraining_corpora
        except ImportError:
            from retrain_data import validate_retraining_corpora
        validate_retraining_corpora(ORIG_CORPUS, CORPUS_CANDIDATES[0], EVAL_HOLDOUT_LINES)

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    base = pick_base_model()
    if not base.exists():
        raise FileNotFoundError(f"base model not found at {base}")
    use_lora = base == HF_BASE_MODEL
    method = "lora" if use_lora else "full"
    lr = LORA_LR if use_lora else FULLFT_LR
    if not use_lora:
        registry_name = "llmops-tiny-gpt2"
    else:
        # Issue #19: the registry lineage follows the base model
        # (env override wins; known bases keep their established
        # registry names).
        registry_name = os.environ.get("LLMOPS_REGISTRY_NAME") or {
            "smollm2-135m-instruct": "llmops-smollm2",
            "qwen2.5-1.5b-instruct": "llmops-qwen25",
        }.get(base.name, "llmops-" + base.name)

    device = torch.device("cpu")
    log(f"training start trigger={trigger} base={base} method={method} device=cpu")
    tokenizer = AutoTokenizer.from_pretrained(str(base))
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(str(base))
    model.to(device)

    lines = _load_corpus_lines()
    eval_lines = lines[-EVAL_HOLDOUT_LINES:]
    train_lines = lines[:-EVAL_HOLDOUT_LINES] or lines
    orig_eval_lines = _load_orig_eval_lines()

    # --- dual eval gate, part 1: base model on both held-out sets -----
    ppl_before = _perplexity(model, tokenizer, eval_lines, device)
    log(f"eval: base perplexity on held-out shifted lines = {ppl_before:.2f}")
    ppl_orig_before = (
        _perplexity(model, tokenizer, orig_eval_lines, device)
        if orig_eval_lines
        else float("nan")
    )
    log(f"eval: base perplexity on original-domain lines = {ppl_orig_before:.2f}")

    # --- training ------------------------------------------------------
    if use_lora:
        from peft import LoraConfig, get_peft_model

        lora_cfg = LoraConfig(
            r=LORA_R,
            lora_alpha=LORA_ALPHA,
            lora_dropout=0.0,
            target_modules=["q_proj", "v_proj"],
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora_cfg)
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        log(f"lora: trainable params = {trainable:,}")
    model.train()
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=lr
    )

    step_series: dict[str, list[float]] = {
        "train_loss": [],
        "step_time_s": [],
        "train_tokens_per_second": [],
        "train_rss_mb": [],
    }
    train_started = time.perf_counter()
    idx = 0
    for step in range(1, TRAIN_STEPS + 1):
        batch_lines = [train_lines[(idx + i) % len(train_lines)] for i in range(BATCH_LINES)]
        idx += BATCH_LINES
        enc = tokenizer(
            batch_lines,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=MAX_LEN,
        )
        input_ids = enc["input_ids"].to(device)
        attention_mask = enc.get("attention_mask")
        if attention_mask is not None:
            attention_mask = attention_mask.to(device)
        step_started = time.perf_counter()
        out = model(input_ids=input_ids, attention_mask=attention_mask, labels=input_ids)
        out.loss.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        step_s = time.perf_counter() - step_started
        n_tokens = int(input_ids.numel())
        step_series["train_loss"].append(float(out.loss.item()))
        step_series["step_time_s"].append(round(step_s, 4))
        step_series["train_tokens_per_second"].append(round(n_tokens / max(step_s, 1e-9), 1))
        step_series["train_rss_mb"].append(round(_rss_mb(), 1))
        log(
            f"step {step}/{TRAIN_STEPS} loss={out.loss.item():.4f} "
            f"step_s={step_s:.2f} tok/s={n_tokens / max(step_s, 1e-9):.0f} "
            f"rss_mb={_rss_mb():.0f}"
        )
    train_total_s = time.perf_counter() - train_started

    # Merge LoRA into the base weights so serving needs no peft at
    # inference time; the artifact is a plain model directory.
    if use_lora:
        model = model.merge_and_unload()
    out_dir = next_version_dir(base)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))

    # --- dual eval gate, part 2: retrained model, same held-out sets ---
    ppl_after = _perplexity(model, tokenizer, eval_lines, device)
    ppl_orig_after = (
        _perplexity(model, tokenizer, orig_eval_lines, device)
        if orig_eval_lines
        else float("nan")
    )
    _verdict = evaluate_gate(
        candidate_new=ppl_after,
        base_new=ppl_before,
        candidate_orig=ppl_orig_after,
        base_orig=ppl_orig_before,
        has_orig_eval=bool(orig_eval_lines),
        forget_tolerance=FORGET_TOLERANCE,
    )
    adapt_ok = _verdict.adaptation_ok
    forget_ok = _verdict.forgetting_ok
    gate_passed = _verdict.passed
    log(
        f"eval: retrained perplexity new-domain = {ppl_after:.2f} "
        f"(base {ppl_before:.2f}) -> adaptation {'OK' if adapt_ok else 'FAIL'}"
    )
    log(
        f"eval: retrained perplexity original-domain = {ppl_orig_after:.2f} "
        f"(base {ppl_orig_before:.2f}, limit {ppl_orig_before * FORGET_TOLERANCE:.2f}) "
        f"-> forgetting {'OK' if forget_ok else 'FAIL'}"
    )
    log(f"eval: dual gate {'PASSED' if gate_passed else 'REJECTED'}")

    # --- gate 3 (phase 4): candidate vs the incumbent in production --
    ppl_inc_new = float("nan")
    ppl_inc_orig = float("nan")
    inc_adapt_ok = True
    inc_forget_ok = True
    incumbent_path = None
    try:
        if ACTIVE_MODEL_FILE.exists():
            incumbent_path = Path(
                ACTIVE_MODEL_FILE.read_text(encoding="utf-8").strip())
    except Exception:  # noqa: BLE001
        incumbent_path = None
    same_lineage = (
        incumbent_path is not None
        and (incumbent_path == base
             or incumbent_path.name.startswith(base.name + "-v"))
    )
    if incumbent_path is not None and incumbent_path.exists() \
            and incumbent_path != out_dir and not same_lineage:
        # Issue #19: perplexity is only comparable within one model
        # lineage — a different tokenizer tokenizes the eval lines
        # differently, so a cross-lineage incumbent comparison would
        # be meaningless. The dual gate vs the base decides.
        log(
            f"eval: incumbent gate SKIPPED — incumbent "
            f"({incumbent_path.name}) is a different lineage than "
            f"base ({base.name}); cross-tokenizer perplexity is not "
            "comparable"
        )
    if incumbent_path is not None and incumbent_path.exists() \
            and incumbent_path != out_dir and same_lineage:
        del model  # free the candidate before loading the incumbent
        inc_loaded = False
        try:
            inc_model = AutoModelForCausalLM.from_pretrained(
                str(incumbent_path))
            inc_model.to(device)
            inc_tok = AutoTokenizer.from_pretrained(str(incumbent_path))
            if inc_tok.pad_token is None:
                inc_tok.pad_token = inc_tok.eos_token
            ppl_inc_new = _perplexity(inc_model, inc_tok, eval_lines, device)
            ppl_inc_orig = (
                _perplexity(inc_model, inc_tok, orig_eval_lines, device)
                if orig_eval_lines else float("nan")
            )
            del inc_model
            inc_loaded = True
        except Exception as inc_exc:  # noqa: BLE001
            # Issue #17 hardening: an incumbent that cannot be loaded
            # for evaluation (e.g. a quantized serving artifact whose
            # format this transformers build cannot read) must not
            # crash the whole training run. Skip the incumbent gate
            # with a loud log; the dual gate vs the base still decides.
            log(
                f"eval: incumbent gate SKIPPED — incumbent "
                f"({incumbent_path.name}) could not be evaluated "
                f"({type(inc_exc).__name__}: {inc_exc}); the dual "
                "gate vs the base decides"
            )
        if inc_loaded:
            _verdict = evaluate_gate(
                candidate_new=ppl_after,
                base_new=ppl_before,
                candidate_orig=ppl_orig_after,
                base_orig=ppl_orig_before,
                incumbent_new=ppl_inc_new,
                incumbent_orig=ppl_inc_orig,
                has_orig_eval=bool(orig_eval_lines),
                forget_tolerance=FORGET_TOLERANCE,
                incumbent_tolerance=INCUMBENT_TOLERANCE,
                incumbent_forget_tolerance=INCUMBENT_FORGET_TOLERANCE,
            )
            inc_adapt_ok = bool(_verdict.incumbent_adaptation_ok)
            inc_forget_ok = bool(_verdict.incumbent_forgetting_ok)
            log(
                f"eval: incumbent ({incumbent_path.name}) perplexity "
                f"new-domain = {ppl_inc_new:.2f}, original = {ppl_inc_orig:.2f}"
            )
            log(
                f"eval: candidate vs incumbent -> adaptation "
                f"{'OK' if inc_adapt_ok else 'FAIL'} "
                f"(candidate {ppl_after:.2f}, limit "
                f"{ppl_inc_new * INCUMBENT_TOLERANCE:.2f}), forgetting "
                f"{'OK' if inc_forget_ok else 'FAIL'}"
            )
            gate_passed = _verdict.passed
            log(f"eval: full gate (dual + incumbent) "
                f"{'PASSED' if gate_passed else 'REJECTED'}")

    # --- gate 4 (issue #17): task-level eval, candidate vs base -------
    task_base_passed = -1
    task_cand_passed = -1
    task_total = 0
    task_ok = True
    if TASK_EVAL_ENABLED and TASKS_FILE.exists():
        try:
            del model  # candidate is saved in out_dir; free the RAM
        except Exception:  # noqa: BLE001 - already freed by gate 3
            pass
        import gc as _gc

        _gc.collect()
        try:
            _tasks = load_tasks(TASKS_FILE)
            task_total = len(_tasks)
            _cand_suite = run_suite(out_dir, _tasks, log=log)
            _base_suite = run_suite(base, _tasks, log=log)
            task_cand_passed = _cand_suite["passed"]
            task_base_passed = _base_suite["passed"]
            task_ok = task_gate_ok(
                task_cand_passed, task_base_passed,
                TASK_EVAL_MAX_REGRESSION)
            log(
                f"eval: task suite candidate {task_cand_passed}/"
                f"{task_total} vs base {task_base_passed}/{task_total} "
                f"(allowed regression {TASK_EVAL_MAX_REGRESSION}) "
                f"-> task gate {'OK' if task_ok else 'FAIL'}"
            )
            gate_passed = gate_passed and task_ok
        except Exception as task_exc:  # noqa: BLE001
            task_ok = False
            gate_passed = False
            log(
                f"eval: task gate ERROR ({type(task_exc).__name__}: "
                f"{task_exc}); failing closed — no promotion"
            )
    elif TASK_EVAL_ENABLED:
        log("eval: task gate skipped — no suite file at "
            "data/eval_tasks.jsonl")

    losses = step_series["train_loss"]
    params = {
        "base_model": str(base),
        "method": method,
        "lora_r": LORA_R if use_lora else 0,
        "lora_alpha": LORA_ALPHA if use_lora else 0,
        "steps": TRAIN_STEPS,
        "lr": lr,
        "max_len": MAX_LEN,
        "batch_lines": BATCH_LINES,
        "corpus_lines": len(lines),
        "eval_holdout_lines": len(eval_lines),
        "orig_eval_lines": len(orig_eval_lines),
        "forget_tolerance": FORGET_TOLERANCE,
        "device": "cpu",
        "trigger": json.dumps(trigger or {}),
    }
    summary = {
        "train_loss_first": losses[0] if losses else float("nan"),
        "train_loss_last": losses[-1] if losses else float("nan"),
        "train_total_seconds": round(train_total_s, 2),
        "train_peak_rss_mb": max(step_series["train_rss_mb"] or [0.0]),
        "ppl_before": round(ppl_before, 3),
        "ppl_after": round(ppl_after, 3),
        "ppl_orig_before": round(ppl_orig_before, 3),
        "ppl_orig_after": round(ppl_orig_after, 3),
        "gate_adaptation_ok": 1.0 if adapt_ok else 0.0,
        "gate_forgetting_ok": 1.0 if forget_ok else 0.0,
        "ppl_incumbent_new": round(ppl_inc_new, 3),
        "ppl_incumbent_orig": round(ppl_inc_orig, 3),
        "gate_incumbent_adaptation_ok": 1.0 if inc_adapt_ok else 0.0,
        "gate_incumbent_forgetting_ok": 1.0 if inc_forget_ok else 0.0,
        "task_base_passed": float(task_base_passed),
        "task_candidate_passed": float(task_cand_passed),
        "task_total": float(task_total),
        "gate_task_ok": 1.0 if task_ok else 0.0,
        "gate_passed": 1.0 if gate_passed else 0.0,
    }
    _mlflow_finish(
        params,
        step_series,
        summary,
        out_dir,
        artifact_name="model",
        registry_name=registry_name,
        promote=gate_passed,
    )

    if gate_passed:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        ACTIVE_MODEL_FILE.write_text(str(out_dir), encoding="utf-8")
        RELOAD_FLAG.touch()
        log(f"training done -> {out_dir} PROMOTED; active_model updated, reload flag touched")
    else:
        log(f"training done -> {out_dir} kept as candidate only; production model unchanged")
    return out_dir


def consume_forever() -> None:
    from kafka import KafkaConsumer

    log(f"consuming {RETRAIN_TOPIC} on {KAFKA_BOOTSTRAP} group={CONSUMER_GROUP}")
    consumer = KafkaConsumer(
        RETRAIN_TOPIC,
        bootstrap_servers=KAFKA_BOOTSTRAP,
        group_id=CONSUMER_GROUP,
        value_deserializer=lambda v: json.loads(v.decode("utf-8")) if v else {},
        auto_offset_reset="latest",
        enable_auto_commit=True,
    )
    for message in consumer:
        trigger = message.value if isinstance(message.value, dict) else {}
        log(f"trigger received: {trigger}")
        try:
            run_training(trigger=trigger)
        except Exception as exc:
            log(f"training FAILED: {exc}")


def main() -> int:
    parser = argparse.ArgumentParser(description="LLMOps retraining worker")
    parser.add_argument(
        "--once",
        action="store_true",
        help="run one training immediately without Kafka (for testing)",
    )
    args = parser.parse_args()
    if args.once:
        try:
            out = run_training(trigger={"source": "--once"})
            print(f"[retrain] done: {out}")
            return 0
        except Exception as exc:
            log(f"--once training FAILED: {exc}")
            print(f"[retrain] failed: {exc}", file=sys.stderr)
            return 1
    consume_forever()
    return 0


if __name__ == "__main__":
    sys.exit(main())
