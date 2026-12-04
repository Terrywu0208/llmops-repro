"""Quantize a bf16 checkpoint into the W8A8 serving artifact (issue #14).

Why: the bf16 Qwen2.5-1.5B checkpoint (2.88 GiB) cannot finish a vLLM
engine build on this host — the worker is OOM-killed during the
post-load profiling transient (measured standalone, issue #19). W8A8
quantization brings the weights to ~1.79 GB with the same architecture
and tokenizer, which is what makes the full stack fit. W8A16 was tried
first and is a dead end: vLLM's CPU backend has no WNA16 kernel.

Production pattern: train/evaluate in bf16, quantize for serving.
Calibration uses the project's own corpus lines (no new downloads).
Run this with the QUANT venv (.venv-quant, requirements-quant.txt) —
llmcompressor must never be installed into the serving venv because
it moves torch/transformers versions (that broke serving once, #19).

    LLMOPS_QUANT_SRC=models/qwen2.5-1.5b-instruct \
    LLMOPS_QUANT_DST=models/qwen2.5-1.5b-instruct-w8a8 \
        .venv-quant/bin/python scripts/quantize_model.py
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.environ.get(
    "LLMOPS_QUANT_SRC",
    os.path.join(ROOT, "models", "qwen2.5-1.5b-instruct"))
DST = os.environ.get(
    "LLMOPS_QUANT_DST",
    os.path.join(ROOT, "models", "qwen2.5-1.5b-instruct-w8a8"))
SCHEME = os.environ.get("LLMOPS_QUANT_SCHEME", "W8A8")
CORPUS = os.environ.get("LLMOPS_QUANT_CORPUS", os.path.join(ROOT, "data", "corpus.txt"))
NUM_SAMPLES = 64
MAX_LEN = 256


def main() -> int:
    import torch
    from datasets import Dataset
    from llmcompressor import oneshot
    from llmcompressor.modifiers.quantization import QuantizationModifier
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(SRC)
    model = AutoModelForCausalLM.from_pretrained(
        SRC, torch_dtype=torch.bfloat16)

    with open(CORPUS, encoding="utf-8") as fh:
        lines = [ln.strip() for ln in fh if len(ln.strip()) > 40]
    if not lines:
        raise ValueError(f"No calibration lines longer than 40 characters in {CORPUS}")
    samples = (lines * ((NUM_SAMPLES // max(1, len(lines))) + 1))[:NUM_SAMPLES]
    ds = Dataset.from_dict({"text": samples})

    def preprocess(example):
        return tokenizer(
            example["text"], truncation=True, max_length=MAX_LEN)

    ds = ds.map(preprocess, remove_columns=ds.column_names)

    recipe = QuantizationModifier(
        targets="Linear", scheme=SCHEME, ignore=["lm_head"])
    oneshot(
        model=model,
        dataset=ds,
        recipe=recipe,
        max_seq_length=MAX_LEN,
        num_calibration_samples=len(samples),
    )
    model.save_pretrained(DST, safe_serialization=True)
    tokenizer.save_pretrained(DST)
    total = sum(
        os.path.getsize(os.path.join(DST, f))
        for f in os.listdir(DST) if os.path.isfile(os.path.join(DST, f)))
    print(f"[quantize] DONE scheme={SCHEME} -> {DST} bytes={total}",
          flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
