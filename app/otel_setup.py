"""OpenTelemetry setup for the local LLMOps reproduction.

Configures a TracerProvider with an OTLP/HTTP exporter pointing at the
local Jaeger all-in-one collector (http://localhost:4318/v1/traces).

Design notes (per ARCHITECTURE.md):
- Local only, CPU only, zero cost.
- Must never raise if the exporter / Jaeger is unreachable. The OTLP
  HTTP exporter is lazy (it only sends on span export, inside the
  BatchSpanProcessor background thread), and we additionally wrap the
  whole setup in try/except so observability can never take the
  gateway / consumer down.
"""
from __future__ import annotations

import os

_DEFAULT_ENDPOINT = "http://localhost:4318/v1/traces"


def setup_telemetry(service_name: str = "llmops-service"):
    """Configure OpenTelemetry tracing and return a tracer.

    Args:
        service_name: value for the ``service.name`` resource attribute.

    Returns:
        An OpenTelemetry tracer for ``service_name``. If the OTEL SDK
        is not installed or setup fails for any reason, a no-op /
        default tracer is returned instead of raising.
    """
    try:
        from opentelemetry import trace
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import (
            OTLPSpanExporter,
        )
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor

        endpoint = os.environ.get(
            "OTEL_EXPORTER_OTLP_ENDPOINT", _DEFAULT_ENDPOINT
        )
        # Accept a base endpoint (http://localhost:4318) as well as a
        # full traces endpoint (http://localhost:4318/v1/traces).
        if endpoint and not endpoint.rstrip("/").endswith("/v1/traces"):
            endpoint = endpoint.rstrip("/") + "/v1/traces"

        resource = Resource.create({"service.name": service_name})
        provider = TracerProvider(resource=resource)

        exporter = OTLPSpanExporter(endpoint=endpoint)
        provider.add_span_processor(BatchSpanProcessor(exporter))

        # Only install as global provider if none is set yet; setting
        # twice raises in newer SDKs, so guard it.
        try:
            trace.set_tracer_provider(provider)
        except Exception:
            pass

        return trace.get_tracer(service_name)
    except Exception as exc:  # never let telemetry break the app
        print(f"[otel] setup_telemetry degraded (no-op tracer): {exc}")
        try:
            from opentelemetry import trace

            return trace.get_tracer(service_name)
        except Exception:
            # Last-resort ultra-minimal no-op tracer shim.
            class _NoOpSpan:
                def __enter__(self):
                    return self

                def __exit__(self, *a):
                    return False

                def set_attribute(self, *a, **k):
                    pass

            class _NoOpTracer:
                def start_as_current_span(self, *a, **k):
                    return _NoOpSpan()

                def start_span(self, *a, **k):
                    return _NoOpSpan()

            return _NoOpTracer()


__all__ = ["setup_telemetry"]
