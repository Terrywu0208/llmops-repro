"""Issue #27: token-budget admission (pure, no Ray/Kafka needed)."""
from app.budget_policy import TokenBudget, estimate_request_tokens
from app.dispatch_policy import PriorityWorkQueue


def test_estimate_prompt_plus_generation():
    # 400 chars -> 100 prompt tokens; explicit max_tokens added.
    assert estimate_request_tokens({"prompt": "x" * 400, "max_tokens": 50}) == 150
    # Unset max_tokens mirrors the consumer default of 128.
    assert estimate_request_tokens({"prompt": "x" * 400}) == 100 + 128
    # Prompt tokens are a ceil: 401 chars is 101 tokens, not 100.
    assert estimate_request_tokens({"prompt": "x" * 401, "max_tokens": 1}) == 102
    # Malformed max_tokens falls back to the default, never crashes.
    assert estimate_request_tokens({"prompt": "", "max_tokens": "lots"}) == 128


def test_budget_admits_until_full():
    budget = TokenBudget(1000)
    assert budget.try_admit(600)
    assert budget.used == 600
    assert not budget.try_admit(500)  # 600 + 500 > 1000
    assert budget.used == 600  # a refused admission reserves nothing
    assert budget.try_admit(400)
    budget.release(600)
    assert budget.used == 400
    assert budget.try_admit(500)


def test_progress_guarantee_for_oversized_single_request():
    budget = TokenBudget(100)
    # Alone in flight, a request bigger than the whole budget still
    # runs — the budget binds concurrency, not individual requests.
    assert budget.try_admit(5000)
    assert not budget.try_admit(1)  # but nothing else joins it
    budget.release(5000)
    assert budget.used == 0


def test_disabled_budget_admits_everything_but_tracks():
    budget = TokenBudget(0)
    assert budget.try_admit(10**9)
    assert budget.try_admit(10**9)
    assert budget.used == 2 * 10**9
    budget.release(10**9)
    budget.release(10**9)
    budget.release(5)  # floor at zero
    assert budget.used == 0


def test_peek_returns_head_without_removing():
    q = PriorityWorkQueue(maxsize=4, policy="priority")
    q.put_nowait({"prompt": "a much longer prompt here"})
    q.put_nowait({"prompt": "tiny"})
    # Priority policy: the short prompt is the head.
    assert q.peek_nowait()["prompt"] == "tiny"
    assert q.qsize() == 2  # peek did not consume
    assert q.get_nowait()["prompt"] == "tiny"
    assert q.peek_nowait()["prompt"] == "a much longer prompt here"
