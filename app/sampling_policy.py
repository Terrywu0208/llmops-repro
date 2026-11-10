"""Issue #29: sampling-parameter normalisation (pure, unit-testable).

Until now every generation ran with one hard-coded sampler
(temperature 0.0, nothing else set). Clients now may pass temperature,
top_p, stop, seed and a guided-JSON schema — but the values cross
three processes (gateway -> Kafka -> consumer -> actor), so the
normalisation lives in ONE pure module used at both ends:

- the gateway embeds normalize_sampling()'s output into the Kafka
  message / stream payload (client-facing range validation ALSO runs
  in the gateway's pydantic model, which produces the 422s);
- the consumer/actor calls it again defensively before building
  vLLM's SamplingParams, so a hand-crafted Kafka message cannot push
  an out-of-range sampler into the engine.

The normalised dict contains ONLY explicitly-set fields; the actor
maps it onto SamplingParams, whose own defaults reproduce today's
behaviour for everything unset (temperature defaults to 0.0 at the
actor, matching the pre-#29 hard-coded sampler).

guided_json is a JSON Schema (dict, or a JSON string). vLLM 0.33
exposes it as SamplingParams.structured_outputs
(StructuredOutputsParams.json) — verified against the installed
vllm/sampling_params.py: json/regex/choice/grammar are mutually
exclusive there; this API exposes only `json`, so no conflict can
arise from a single request.
"""
from __future__ import annotations

import json
from typing import Any, Optional

MAX_STOP_SEQUENCES = 8
MAX_STOP_LENGTH = 200


def normalize_sampling(raw: Any) -> dict:
    """Validate + normalise a client sampling dict.

    Raises ValueError with a client-readable message on bad input
    (the gateway turns that into a 422; the consumer treats it as a
    malformed request). Returns {} for None/empty input.
    """
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ValueError("sampling must be an object")
    out: dict = {}

    temperature = raw.get("temperature")
    if temperature is not None:
        try:
            temperature = float(temperature)
        except (TypeError, ValueError):
            raise ValueError("temperature must be a number") from None
        if not 0.0 <= temperature <= 2.0:
            raise ValueError("temperature must be between 0 and 2")
        out["temperature"] = temperature

    top_p = raw.get("top_p")
    if top_p is not None:
        try:
            top_p = float(top_p)
        except (TypeError, ValueError):
            raise ValueError("top_p must be a number") from None
        if not 0.0 < top_p <= 1.0:
            raise ValueError("top_p must be in (0, 1]")
        out["top_p"] = top_p

    stop = raw.get("stop")
    if stop is not None:
        if isinstance(stop, str):
            stop = [stop]
        if (
            not isinstance(stop, list)
            or not stop
            or len(stop) > MAX_STOP_SEQUENCES
            or any(not isinstance(s, str) or not s or len(s) > MAX_STOP_LENGTH
                   for s in stop)
        ):
            raise ValueError(
                "stop must be a string or a list of 1-8 non-empty strings")
        out["stop"] = list(stop)

    seed = raw.get("seed")
    if seed is not None:
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ValueError("seed must be an integer")
        out["seed"] = seed

    guided = raw.get("guided_json")
    if guided is not None:
        if isinstance(guided, str):
            try:
                guided = json.loads(guided)
            except ValueError:
                raise ValueError(
                    "guided_json string must be valid JSON") from None
        if not isinstance(guided, dict):
            raise ValueError("guided_json must be a JSON Schema object")
        out["guided_json"] = guided

    return out


def is_deterministic(sampling: Optional[dict]) -> bool:
    """Cacheability rule (issue #28): a request is deterministic when
    its sampling cannot introduce randomness — temperature unset or
    exactly 0. (A seed pins the RNG only for temperature > 0 runs of
    THIS engine build; temperature 0 is greedy and reproducible by
    construction, which is the property a cache needs.)"""
    if not sampling:
        return True
    return float(sampling.get("temperature") or 0.0) == 0.0
