"""Unit tests for the issue #17 task-eval scorers and gate rule."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.task_eval import (  # noqa: E402
    score_contains,
    score_count,
    score_json,
    score_task,
    task_gate_ok,
)


def test_contains_basic_and_case_insensitive():
    assert score_contains("The capital is Paris.", ["paris"])
    assert not score_contains("The capital is Lyon.", ["paris"])


def test_contains_number_needs_boundary():
    assert score_contains("42", ["42"])
    assert score_contains("The answer is 42.", ["42"])
    assert not score_contains("420", ["42"])
    assert not score_contains("1420", ["42"])


def test_contains_short_token_needs_boundary():
    assert score_contains("Au", ["au"])
    assert not score_contains("August", ["au"])
    assert not score_contains("know", ["no"])


def test_contains_alternatives():
    assert score_contains("buenos dias", ["buenos días", "buenos dias"])
    assert score_contains("Blue", ["red", "blue", "yellow"])
    assert not score_contains("green", ["red", "blue", "yellow"])


def test_json_plain_and_embedded():
    assert score_json('{"city": "Berlin", "country": "Germany"}',
                      {"city": "Berlin", "country": "Germany"})
    assert score_json('Sure! {"city": "Berlin", "country": "Germany"}',
                      {"city": "Berlin", "country": "Germany"})
    assert score_json('```json\n{"age": 30, "city": "Paris"}\n```',
                      {"age": 30, "city": "Paris"})


def test_json_wrong_or_missing_values():
    assert not score_json('{"city": "Munich", "country": "Germany"}',
                          {"city": "Berlin", "country": "Germany"})
    assert not score_json('{"city": "Berlin"}',
                          {"city": "Berlin", "country": "Germany"})
    assert not score_json("The capital is Berlin, Germany.",
                          {"city": "Berlin", "country": "Germany"})


def test_count_lines_bullets_and_numbers():
    assert score_count("Spring\nSummer\nAutumn\nWinter", 4)
    assert score_count("- Spring\n- Summer\n- Autumn\n- Winter", 4)
    assert score_count("1. Spring\n2. Summer\n3. Autumn\n4. Winter", 4)
    assert score_count("The seasons are:\nSpring\nSummer\nAutumn\nWinter", 4)
    assert score_count("1\n2\n3\n4\n5", 5)
    assert not score_count("Spring\nSummer\nAutumn", 4)


def test_count_comma_fallback():
    assert score_count("Spring, Summer, Autumn, Winter", 4)


def test_score_task_dispatch():
    assert score_task({"type": "contains", "expected": ["paris"]},
                      "Paris")
    assert score_task({"type": "count", "expected_count": 2}, "a\nb")


def test_gate_rule():
    assert task_gate_ok(11, 12, max_regression=1)
    assert task_gate_ok(12, 12)
    assert not task_gate_ok(10, 12, max_regression=1)
    assert task_gate_ok(10, 12, max_regression=2)
