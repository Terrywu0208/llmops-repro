"""Validate corpora before using held-out data to promote a model."""
from pathlib import Path


def validate_retraining_corpora(original: Path, shifted: Path, holdout_size: int) -> None:
    if not original.is_file() or not shifted.is_file():
        raise ValueError("retraining requires data/corpus.txt and data/corpus_shifted.txt")
    original_lines = [line.strip() for line in original.read_text(encoding="utf-8").splitlines() if line.strip()]
    shifted_lines = [line.strip() for line in shifted.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not original_lines or len(shifted_lines) <= holdout_size:
        raise ValueError("retraining requires original-domain lines and separate shifted training and holdout lines")
    if set(shifted_lines[:-holdout_size]) & set(shifted_lines[-holdout_size:]):
        raise ValueError("shifted training and holdout lines overlap")
    if set(shifted_lines[:-holdout_size]) & set(original_lines):
        raise ValueError("shifted training and original-domain evaluation lines overlap")
