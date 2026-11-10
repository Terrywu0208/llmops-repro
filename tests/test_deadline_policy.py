"""Issue #25: deadline policy helpers (pure, no Ray/Kafka needed)."""
import math

from app.deadline_policy import (
    deadline_ts_of,
    is_expired,
    make_deadline_ts,
    remaining_s,
)

NOW = 1_700_000_000.0


def test_no_deadline_variants():
    assert deadline_ts_of({}) is None
    assert deadline_ts_of({"deadline_ts": None}) is None
    assert not is_expired({}, NOW)
    assert remaining_s({}, NOW) is None


def test_malformed_deadline_is_no_deadline():
    # A bad client field must never crash or wedge the dispatcher.
    assert deadline_ts_of({"deadline_ts": "soon"}) is None
    assert deadline_ts_of({"deadline_ts": object()}) is None
    assert deadline_ts_of({"deadline_ts": float("nan")}) is None
    assert not is_expired({"deadline_ts": "soon"}, NOW)


def test_numeric_string_deadline_is_accepted():
    assert deadline_ts_of({"deadline_ts": "1700000100.5"}) == 1700000100.5


def test_expiry_boundary():
    item = {"deadline_ts": NOW + 10}
    assert not is_expired(item, NOW)
    assert not is_expired(item, NOW + 9.999)
    assert is_expired(item, NOW + 10)  # at the deadline == expired
    assert is_expired(item, NOW + 11)


def test_remaining_counts_down_and_goes_negative():
    item = {"deadline_ts": NOW + 30}
    assert remaining_s(item, NOW) == 30
    assert remaining_s(item, NOW + 45) == -15


def test_make_deadline_ts():
    assert make_deadline_ts(NOW, None) is None
    assert make_deadline_ts(NOW, 0) is None
    assert make_deadline_ts(NOW, -5) is None
    assert make_deadline_ts(NOW, "later") is None
    assert make_deadline_ts(NOW, 12.5) == NOW + 12.5
    # The point of the conversion: the SAME absolute instant is seen
    # by every later stage, however long the request has travelled.
    ts = make_deadline_ts(NOW, 60)
    assert math.isclose(remaining_s({"deadline_ts": ts}, NOW + 25), 35)
