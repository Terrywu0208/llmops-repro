"""Unit tests for the retraining promotion gate (issue #11).

The gate decides whether a retrained model replaces the one in
production. Its tolerances were set from a paired bootstrap noise
measurement in issue #1 (evidence/issue1_eval_noise.json): several
tests encode that lesson directly, e.g. a truly-equal candidate MUST
pass — a strict gate would false-reject it about half the time.
"""

from gate_policy import (
    FORGET_TOLERANCE,
    INCUMBENT_FORGET_TOLERANCE,
    INCUMBENT_TOLERANCE,
    evaluate_gate,
)


def test_policy_constants_match_issue1_decision():
    assert FORGET_TOLERANCE == 1.20
    assert INCUMBENT_TOLERANCE == 1.015
    assert INCUMBENT_FORGET_TOLERANCE == 1.025


def test_candidate_must_beat_base_on_new_domain():
    v = evaluate_gate(candidate_new=90.0, base_new=100.0,
                      candidate_orig=200.0, base_orig=200.0)
    assert v.adaptation_ok and v.passed
    v = evaluate_gate(candidate_new=100.01, base_new=100.0,
                      candidate_orig=200.0, base_orig=200.0)
    assert not v.adaptation_ok and not v.passed


def test_forgetting_boundary_against_base():
    # limit = 200 * 1.20 = 240
    v = evaluate_gate(candidate_new=90.0, base_new=100.0,
                      candidate_orig=240.0, base_orig=200.0)
    assert v.forgetting_ok and v.passed
    v = evaluate_gate(candidate_new=90.0, base_new=100.0,
                      candidate_orig=240.01, base_orig=200.0)
    assert not v.forgetting_ok and not v.passed


def test_no_orig_eval_skips_forgetting():
    v = evaluate_gate(candidate_new=90.0, base_new=100.0,
                      has_orig_eval=False)
    assert v.forgetting_ok and v.passed


def test_equal_candidate_passes_full_gate():
    # The issue #1 lesson: candidate == base == incumbent everywhere
    # must promote-eligible, not a coin flip.
    v = evaluate_gate(candidate_new=350.0, base_new=350.0,
                      candidate_orig=260.0, base_orig=260.0,
                      incumbent_new=350.0, incumbent_orig=260.0)
    assert v.incumbent_adaptation_ok
    assert v.incumbent_forgetting_ok
    assert v.passed


def test_incumbent_adaptation_boundary():
    # Compute the limit with the same float arithmetic the gate uses:
    # 300 * 1.015 is 304.49999... in binary floating point, so a
    # hand-written 304.5 would sit just ABOVE the real limit.
    limit = 300.0 * INCUMBENT_TOLERANCE
    v = evaluate_gate(candidate_new=limit, base_new=400.0,
                      candidate_orig=200.0, base_orig=200.0,
                      incumbent_new=300.0, incumbent_orig=200.0)
    assert v.incumbent_adaptation_ok and v.passed
    v = evaluate_gate(candidate_new=limit + 0.1, base_new=400.0,
                      candidate_orig=200.0, base_orig=200.0,
                      incumbent_new=300.0, incumbent_orig=200.0)
    assert not v.incumbent_adaptation_ok and not v.passed


def test_incumbent_forgetting_breach_fails_full_gate():
    # Candidate beats the base everywhere but forgets more than the
    # incumbent comparison allows (limit = 200 * 1.025 = 205).
    v = evaluate_gate(candidate_new=90.0, base_new=100.0,
                      candidate_orig=206.0, base_orig=200.0,
                      incumbent_new=95.0, incumbent_orig=200.0)
    assert v.adaptation_ok and v.forgetting_ok
    assert v.incumbent_adaptation_ok
    assert not v.incumbent_forgetting_ok
    assert not v.passed


def test_no_incumbent_means_dual_gate_only():
    v = evaluate_gate(candidate_new=90.0, base_new=100.0,
                      candidate_orig=200.0, base_orig=200.0)
    assert v.incumbent_adaptation_ok is None
    assert v.incumbent_forgetting_ok is None
    assert v.passed


def test_base_adaptation_failure_dominates():
    # Great against the incumbent cannot rescue losing to the base.
    v = evaluate_gate(candidate_new=120.0, base_new=100.0,
                      candidate_orig=200.0, base_orig=200.0,
                      incumbent_new=400.0, incumbent_orig=200.0)
    assert not v.passed
