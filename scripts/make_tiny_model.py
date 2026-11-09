#!/usr/bin/env python3
"""Build the tiny GPT-2 model locally with ZERO downloads.

Trains a BPE tokenizer (tokenizers lib, vocab_size=1000) on data/corpus.txt,
wraps it in PreTrainedTokenizerFast, creates a tiny GPT2Config /
GPT2LMHeadModel with random init, and saves model+tokenizer to
models/tiny-gpt2/.

Runnable:  python scripts/make_tiny_model.py
Constraints: local only, CPU only, $0, no network.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

# Resolve paths relative to repo root (parent of scripts/), regardless of CWD.
REPO_ROOT = Path(__file__).resolve().parent.parent
CORPUS = REPO_ROOT / "data" / "corpus.txt"
OUT_DIR = REPO_ROOT / "models" / "tiny-gpt2"

VOCAB_SIZE = 1000
MODEL_MAX_LENGTH = 128


def main() -> int:
    if not CORPUS.exists():
        print(f"ERROR: corpus not found: {CORPUS}", file=sys.stderr)
        return 1

    # --- imports here so --help / missing-dep errors are clear ---
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers
    from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1) Train BPE tokenizer from scratch on the local corpus (no downloads).
    print(f"[1/3] Training BPE tokenizer on {CORPUS} (vocab_size={VOCAB_SIZE}) ...")
    tokenizer_obj = Tokenizer(models.BPE(unk_token="[UNK]"))
    tokenizer_obj.pre_tokenizer = pre_tokenizers.Whitespace()
    trainer = trainers.BpeTrainer(
        vocab_size=VOCAB_SIZE,
        special_tokens=["[UNK]", "[BOS]", "[EOS]", "[PAD]"],
        show_progress=True,
    )
    tokenizer_obj.train(files=[str(CORPUS)], trainer=trainer)

    # 2) Wrap in PreTrainedTokenizerFast with the tokens the spec requires.
    print("[2/3] Wrapping tokenizer + building tiny GPT-2 config ...")
    fast_tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer_obj,
        bos_token="[BOS]",
        eos_token="[EOS]",
        pad_token="[PAD]",
        unk_token="[UNK]",
        model_max_length=MODEL_MAX_LENGTH,
    )
    # Ensure attrs are set even if constructor kwargs evolve across versions.
    fast_tokenizer.model_max_length = MODEL_MAX_LENGTH

    vocab_size = len(fast_tokenizer)
    print(f"      tokenizer vocab size (incl. special tokens): {vocab_size}")

    config = GPT2Config(
        vocab_size=vocab_size,
        n_layer=2,
        n_head=4,
        n_embd=128,
        n_positions=MODEL_MAX_LENGTH,
        bos_token_id=fast_tokenizer.bos_token_id,
        eos_token_id=fast_tokenizer.eos_token_id,
        pad_token_id=fast_tokenizer.pad_token_id,
    )

    # 3) Random-init model (local weights, no pretrained download) + save.
    print("[3/3] Creating GPT2LMHeadModel (random init) and saving ...")
    # Keep CPU-only / deterministic-ish for reproducibility.
    import torch

    torch.manual_seed(42)
    model = GPT2LMHeadModel(config)
    # GPT-2 ties embeddings by default; resize is a no-op here but harmless
    # if tokenizer vocab ever diverges from config vocab.
    try:
        model.resize_token_embeddings(vocab_size)
    except Exception as exc:  # pragma: no cover - defensive
        print(f"      resize_token_embeddings skipped: {exc}")

    model.save_pretrained(str(OUT_DIR))
    fast_tokenizer.save_pretrained(str(OUT_DIR))

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Saved model + tokenizer to: {OUT_DIR}")
    print(f"Parameter count: {n_params:,} ({n_params / 1e6:.3f}M)")
    print(f"Config: n_layer=2 n_head=4 n_embd=128 n_positions={MODEL_MAX_LENGTH} vocab_size={vocab_size}")
    print("Files:", ", ".join(sorted(p.name for p in OUT_DIR.iterdir())))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
