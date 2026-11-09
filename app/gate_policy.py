"""Promotion gate policy for retrained models (pure, stdlib only).

Extracted from app/retrain_worker.py for issue #11 so the gate
arithmetic — the part of the retraining pipeline that can silently
promote a worse model — is unit-testable without torch, MLflow or a
corpus. The worker calls evaluate_gate() with the same constants it
always used; behavior is unchanged.

Gate semantics (all perplexities, lower is better):

- adaptation: the candidate must be at least as good as the BASE
  model on the new-domain holdout (candidate_new <= base_new, no
  tolerance — it trained on this domain).
- forgetting: on the original-domain eval set the candidate may be
  at most FORGET_TOLERANCE worse than the base. Skipped when there
  is no original-domain eval set.
- incumbent (when one is in production): the candidate may be at
  most INCUMBENT_TOLERANCE worse than the incumbent on the new
  domain and INCUMBENT_FORGET_TOLERANCE worse on the original
  domain. The tolerances exist because perplexity differences on
  small eval sets are mostly measurement noise: the paired
  bootstrap in issue #1 measured 95% CI half-widths of +/-1.1-1.2%
  at the current eval sizes (32/40 lines), so a strict <= rule
  would false-reject a truly-equal candidate about half the time.
"""

from __future__ import annotations

from dataclasses import dataclass

FORGET_TOLERANCE = 1.20
INCUMBENT_TOLERANCE = 1.015
INCUMBENT_FORGET_TOLERANCE = 1.025


@dataclass(frozen=True)
class GateVerdict:
    adaptation_ok: bool
    forgetting_ok: bool
    # None when no incumbent was evaluated.
    incumbent_adaptation_ok: bool | None
    incumbent_forgetting_ok: bool | None
    passed: bool


def evaluate_gate(
    *,
    candidate_new: float,
    base_new: float,
    candidate_orig: float | None = None,
    base_orig: float | None = None,
    incumbent_new: float | None = None,
    incumbent_orig: float | None = None,
    has_orig_eval: bool = True,
    forget_tolerance: float = FORGET_TOLERANCE,
    incumbent_tolerance: float = INCUMBENT_TOLERANCE,
    incumbent_forget_tolerance: float = INCUMBENT_FORGET_TOLERANCE,
) -> GateVerdict:
    """Evaluate the full promotion gate for one candidate."""
    adaptation_ok = candidate_new <= base_new
    forgetting_ok = (not has_orig_eval) or (
        candidate_orig is not None
        and base_orig is not None
        and candidate_orig <= base_orig * forget_tolerance
    )
    if incumbent_new is None:
        return GateVerdict(
            adaptation_ok=adaptation_ok,
            forgetting_ok=forgetting_ok,
            incumbent_adaptation_ok=None,
            incumbent_forgetting_ok=None,
            passed=adaptation_ok and forgetting_ok,
        )
    incumbent_adaptation_ok = (
        candidate_new <= incumbent_new * incumbent_tolerance
    )
    incumbent_forgetting_ok = (not has_orig_eval) or (
        candidate_orig is not None
        and incumbent_orig is not None
        and candidate_orig <= incumbent_orig * incumbent_forget_tolerance
    )
    return GateVerdict(
        adaptation_ok=adaptation_ok,
        forgetting_ok=forgetting_ok,
        incumbent_adaptation_ok=incumbent_adaptation_ok,
        incumbent_forgetting_ok=incumbent_forgetting_ok,
        passed=(
            adaptation_ok
            and forgetting_ok
            and incumbent_adaptation_ok
            and incumbent_forgetting_ok
        ),
    )
