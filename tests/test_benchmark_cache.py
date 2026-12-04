"""Inference measurements must not count cached gateway responses."""
import httpx

from benchmark import run_one


def test_cached_response_is_not_counted_as_inference():
    def respond(request):
        assert request.url.path == "/generate"
        return httpx.Response(202, json={"request_id": "cached-1", "cached": True})

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        result = run_one(client, "http://gateway", "a prompt", 10)

    assert not result["ok"]
    assert result["error"] == "response_cache_hit"


def test_uncached_response_can_complete_normally():
    def respond(request):
        if request.url.path == "/generate":
            return httpx.Response(202, json={"request_id": "new-1", "cached": False})
        return httpx.Response(200, json={"status": "completed", "output": "answer"})

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        result = run_one(client, "http://gateway", "a prompt", 10)

    assert result["ok"]
    assert result["output"] == "answer"
