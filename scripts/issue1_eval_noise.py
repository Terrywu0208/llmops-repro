"""Issue #1: measure the eval gate's noise floor before setting policy.

Candidate and incumbent are scored on the SAME held-out lines, so the
noise that matters is the standard error of the PAIRED per-line loss
difference, not the (much larger) unpaired perplexity noise. This
script computes per-line losses for the actual Phase-4 gate pair
(incumbent v3, candidate-turned-incumbent v4) on enlarged eval sets
and bootstraps the paired delta at n=12 (old size) and n=32/40
(enlarged size), so the tolerance can be set from measurement.

Output: evidence/issue1_eval_noise.json
Run: .venv/bin/python scripts/issue1_eval_noise.py
"""
import json
import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "app"))

MODELS = {
    "v3": ROOT / "models" / "smollm2-135m-instruct-v3",
    "v4": ROOT / "models" / "smollm2-135m-instruct-v4",
}
random.seed(20261108)


def per_line_losses(model_dir: Path, lines: list[str]):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(model_dir))
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(str(model_dir))
    model.eval()
    losses = []
    with torch.no_grad():
        for line in lines:
            enc = tok(line, return_tensors="pt", truncation=True,
                      max_length=256)
            out = model(input_ids=enc["input_ids"],
                        labels=enc["input_ids"])
            losses.append(float(out.loss.item()))
    del model
    return losses


def boot_paired(diffs: list[float], n: int, reps: int = 4000):
    """Bootstrap SE / 95% CI half-width of the mean paired difference
    when evaluating on n lines drawn from the measured pool."""
    k = len(diffs)
    means = []
    for _ in range(reps):
        s = sum(diffs[random.randrange(k)] for _ in range(n)) / n
        means.append(s)
    means.sort()
    mean = sum(means) / reps
    var = sum((m - mean) ** 2 for m in means) / reps
    lo = means[int(0.025 * reps)]
    hi = means[int(0.975 * reps)]
    return {"se_log": round(math.sqrt(var), 5),
            "ci95_halfwidth_log": round((hi - lo) / 2, 5),
            "ci95_halfwidth_ratio_pct": round(
                (math.exp((hi - lo) / 2) - 1) * 100, 2)}


def main() -> int:
    import retrain_worker as rw

    shifted = rw._load_corpus_lines()
    holdout32 = shifted[-32:]
    orig_all = rw._load_orig_eval_lines.__wrapped__() if hasattr(
        rw._load_orig_eval_lines, "__wrapped__") else None
    # original-domain enlarged set: strided spread of 40 over corpus.txt
    orig_lines_raw = [
        ln.strip() for ln in rw.ORIG_CORPUS.read_text(
            encoding="utf-8", errors="ignore").splitlines() if ln.strip()
    ]
    stride = max(1, len(orig_lines_raw) // 40)
    orig40 = orig_lines_raw[::stride][:40]

    result = {"sets": {"shifted_holdout_n": len(holdout32),
                       "orig_spread_n": len(orig40)}}
    losses = {}
    for name, mdir in MODELS.items():
        losses[name] = {
            "shifted": per_line_losses(mdir, holdout32),
            "orig": per_line_losses(mdir, orig40),
        }
        print(f"{name}: losses computed")

    for set_name, n_new in (("shifted", 32), ("orig", 40)):
        d = [a - b for a, b in zip(losses["v4"][set_name],
                                   losses["v3"][set_name])]
        full_ratio = math.exp(sum(d) / len(d))
        result[set_name] = {
            "paired_delta_full_pool_ratio": round(full_ratio, 4),
            "at_n12": boot_paired(d, 12),
            "at_enlarged_n": boot_paired(d, n_new),
        }
        print(set_name, json.dumps(result[set_name], indent=1))

    out = ROOT / "evidence" / "issue1_eval_noise.json"
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
