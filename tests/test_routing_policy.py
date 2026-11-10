"""Issue #26: least-loaded routing bookkeeping (pure, no Ray needed)."""
from app.routing_policy import LoadTable

A, B, C = "actor-a", "actor-b", "actor-c"


def test_empty_candidates():
    table = LoadTable()
    actor, hint = table.acquire([], rr_hint=7)
    assert actor is None
    assert hint == 7


def test_first_pick_is_first_candidate_and_counts():
    table = LoadTable()
    actor, _ = table.acquire([A, B])
    assert actor == A
    assert table.load(A) == 1
    assert table.load(B) == 0


def test_least_loaded_wins_over_rotation():
    table = LoadTable()
    hint = 0
    # Load A twice, B once: the next pick must be B (or C) despite
    # wherever the round-robin hint points.
    _, hint = table.acquire([A, B], hint)
    _, hint = table.acquire([B, A], hint)  # picks B (load 0) -> loads 1/1
    _, hint = table.acquire([A, B], hint)  # tie 1/1 -> rotation gives A
    assert table.load(A) == 2 and table.load(B) == 1
    actor, _ = table.acquire([A, B], hint)
    assert actor == B  # least loaded, not round-robin's turn


def test_ties_spread_via_hint_rotation():
    table = LoadTable()
    hint = 0
    seen = []
    for _ in range(3):
        actor, hint = table.acquire([A, B, C], hint)
        seen.append(actor)
        table.release(actor)
    # Each acquire saw all-zero loads; the rotating start spreads the
    # picks instead of always taking the first candidate.
    assert seen == [A, B, C]


def test_balanced_fanout():
    table = LoadTable()
    hint = 0
    picks = []
    for _ in range(6):
        actor, hint = table.acquire([A, B], hint)
        picks.append(actor)
    # No releases: loads must alternate to stay balanced.
    assert picks == [A, B, A, B, A, B]
    assert table.load(A) == 3 and table.load(B) == 3


def test_release_floors_at_zero_and_forget():
    table = LoadTable()
    table.acquire([A])
    table.release(A)
    table.release(A)  # extra release: no crash, no negative counts
    assert table.load(A) == 0
    assert table.snapshot() == {}
    table.acquire([A])
    table.acquire([A])
    table.forget(A)
    assert table.load(A) == 0
    assert table.snapshot() == {}
