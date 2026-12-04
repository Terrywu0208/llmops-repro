import pytest

from app.retrain_data import validate_retraining_corpora


def test_missing_or_overlapping_corpora_rejected(tmp_path):
    original, shifted = tmp_path / "original", tmp_path / "shifted"
    with pytest.raises(ValueError, match="requires"):
        validate_retraining_corpora(original, shifted, 2)
    original.write_text("old domain\n", encoding="utf-8")
    shifted.write_text("repeat\nheld out\nrepeat\n", encoding="utf-8")
    with pytest.raises(ValueError, match="overlap"):
        validate_retraining_corpora(original, shifted, 2)
    shifted.write_text("old domain\nholdout 1\nholdout 2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="original-domain"):
        validate_retraining_corpora(original, shifted, 2)


def test_separate_corpora_accepted(tmp_path):
    original, shifted = tmp_path / "original", tmp_path / "shifted"
    original.write_text("old domain\n", encoding="utf-8")
    shifted.write_text("train\nholdout 1\nholdout 2\n", encoding="utf-8")
    validate_retraining_corpora(original, shifted, 2)
