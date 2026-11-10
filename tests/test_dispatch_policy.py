import queue
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.dispatch_policy import PriorityWorkQueue, prompt_cost


def item(prompt, rid="r"):
    return {"request_id": rid, "prompt": prompt}


class FakeClock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def test_fifo_preserves_arrival_order():
    q = PriorityWorkQueue(maxsize=10, policy="fifo")
    q.put_nowait(item("x" * 500, "long"))
    q.put_nowait(item("hi", "short"))
    assert q.get_nowait()["request_id"] == "long"
    assert q.get_nowait()["request_id"] == "short"


def test_priority_picks_shortest_first():
    q = PriorityWorkQueue(maxsize=10, policy="priority")
    q.put_nowait(item("x" * 500, "long"))
    q.put_nowait(item("x" * 100, "mid"))
    q.put_nowait(item("hi", "short"))
    assert [q.get_nowait()["request_id"] for _ in range(3)] == [
        "short",
        "mid",
        "long",
    ]


def test_priority_ties_break_by_arrival():
    q = PriorityWorkQueue(maxsize=10, policy="priority")
    q.put_nowait(item("same", "first"))
    q.put_nowait(item("same", "second"))
    assert q.get_nowait()["request_id"] == "first"


def test_aging_lets_a_waiting_long_request_win():
    clock = FakeClock()
    q = PriorityWorkQueue(
        maxsize=10, policy="priority", aging_chars_per_sec=100.0, clock=clock
    )
    q.put_nowait(item("x" * 1000, "long"))  # enqueued at t=0
    clock.t = 20.0  # waited 20 s -> effective cost max(0, 1000-2000)=0
    q.put_nowait(item("x" * 50, "short"))  # fresh, cost 50
    assert q.get_nowait()["request_id"] == "long"


def test_no_aging_no_overtake():
    clock = FakeClock()
    q = PriorityWorkQueue(
        maxsize=10, policy="priority", aging_chars_per_sec=0.0, clock=clock
    )
    q.put_nowait(item("x" * 1000, "long"))
    clock.t = 3600.0
    q.put_nowait(item("x" * 50, "short"))
    assert q.get_nowait()["request_id"] == "short"


def test_full_and_empty_contracts():
    q = PriorityWorkQueue(maxsize=1, policy="priority")
    with pytest.raises(queue.Empty):
        q.get_nowait()
    q.put_nowait(item("a"))
    with pytest.raises(queue.Full):
        q.put_nowait(item("b"))
    assert q.qsize() == 1
    q.get_nowait()
    assert q.qsize() == 0


def test_task_done_never_raises():
    q = PriorityWorkQueue(maxsize=4, policy="priority")
    q.task_done()  # over-calling must not raise (dispatcher sweeps)
    q.put_nowait(item("a"))
    q.task_done()
    q.task_done()


def test_prompt_cost_uses_prompt_length():
    assert prompt_cost({"prompt": "abcd"}) == 4
    assert prompt_cost({}) == 0
    assert prompt_cost({"prompt": None}) == 0
