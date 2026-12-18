from __future__ import annotations

import hmac
import os
from datetime import timedelta

from fastapi import HTTPException, Request
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from starlette.responses import Response

from app.config import METRICS_TOKEN, OTEL_SERVICE_NAME

HTTP_REQUESTS = Counter(
    "search4cure_http_requests_total",
    "HTTP requests by method, route template, and status",
    ("method", "route", "status"),
)
HTTP_DURATION = Histogram(
    "search4cure_http_request_duration_seconds",
    "HTTP request duration by method and route template",
    ("method", "route"),
)
COORDINATOR_DURATION = Histogram(
    "search4cure_coordinator_duration_seconds",
    "Coordinator turn duration by outcome",
    ("outcome",),
)
AGENT_DURATION = Histogram(
    "search4cure_specialist_duration_seconds",
    "A2A specialist duration by service and outcome",
    ("agent", "outcome"),
)
MODEL_REQUESTS = Counter(
    "search4cure_model_requests_total",
    "LiteLLM model requests by configured model and outcome",
    ("model", "outcome"),
)
MODEL_DURATION = Histogram(
    "search4cure_model_request_duration_seconds",
    "LiteLLM inference duration by configured model and outcome",
    ("model", "outcome"),
)


def record_http_request(method: str, route: str, status: int, elapsed: float) -> None:
    if route == "/internal/metrics":
        return
    HTTP_REQUESTS.labels(method=method, route=route, status=str(status)).inc()
    HTTP_DURATION.labels(method=method, route=route).observe(max(0.0, elapsed))


def observe_coordinator_latency(elapsed: float, outcome: str) -> None:
    COORDINATOR_DURATION.labels(outcome=outcome).observe(max(0.0, elapsed))


def observe_agent_latency(agent: str, elapsed: float, outcome: str) -> None:
    AGENT_DURATION.labels(agent=agent, outcome=outcome).observe(max(0.0, elapsed))


def _model_name(kwargs: dict) -> str:
    # Keep labels bounded and never include request/query/response data.
    return str(kwargs.get("model") or "unknown")[:100]


def _elapsed_seconds(start_time, end_time) -> float:
    try:
        elapsed = end_time - start_time
        if isinstance(elapsed, timedelta):
            return max(0.0, elapsed.total_seconds())
        return max(0.0, float(elapsed))
    except (TypeError, ValueError):
        return 0.0


def _record_model_event(kwargs: dict, start_time, end_time, outcome: str) -> None:
    model = _model_name(kwargs)
    MODEL_REQUESTS.labels(model=model, outcome=outcome).inc()
    MODEL_DURATION.labels(model=model, outcome=outcome).observe(_elapsed_seconds(start_time, end_time))


def register_litellm_metrics() -> None:
    """Install LiteLLM callbacks for model latency and request outcomes only."""
    try:
        import litellm
        from litellm.integrations.custom_logger import CustomLogger
    except ImportError:
        return
    if getattr(litellm, "_search4cure_metrics_registered", False):
        return

    class Search4CureMetricsLogger(CustomLogger):
        def log_success_event(self, kwargs, response_obj, start_time, end_time):
            _record_model_event(kwargs, start_time, end_time, "success")

        def log_failure_event(self, kwargs, response_obj, start_time, end_time):
            _record_model_event(kwargs, start_time, end_time, "error")

        async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
            self.log_success_event(kwargs, response_obj, start_time, end_time)

        async def async_log_failure_event(self, kwargs, response_obj, start_time, end_time):
            self.log_failure_event(kwargs, response_obj, start_time, end_time)

    existing = getattr(litellm, "callbacks", None)
    callbacks = list(existing) if isinstance(existing, list) else []
    if not any(isinstance(callback, Search4CureMetricsLogger) for callback in callbacks):
        callbacks.append(Search4CureMetricsLogger())
    litellm.callbacks = callbacks
    litellm._search4cure_metrics_registered = True


def metrics_response(request: Request) -> Response:
    supplied = request.headers.get("authorization", "")
    expected = f"Bearer {METRICS_TOKEN}" if METRICS_TOKEN else ""
    if not expected or not hmac.compare_digest(supplied, expected):
        raise HTTPException(status_code=404, detail="Not found")
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


def configure_tracing(app) -> None:
    """Enable OpenTelemetry instrumentation; export only when an OTLP endpoint is configured."""
    try:
        from opentelemetry import trace
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
        from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
        from opentelemetry.instrumentation.httpx import HTTPXClientInstrumentor
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor
    except ImportError:
        # Keep local development usable if optional telemetry packages are removed.
        return

    provider = TracerProvider(resource=Resource.create({"service.name": OTEL_SERVICE_NAME}))
    traces_endpoint = os.getenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", "").strip()
    if not traces_endpoint:
        base_endpoint = os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT", "").strip().rstrip("/")
        traces_endpoint = f"{base_endpoint}/v1/traces" if base_endpoint else ""
    if traces_endpoint:
        provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=traces_endpoint)))
    trace.set_tracer_provider(provider)
    FastAPIInstrumentor.instrument_app(app, tracer_provider=provider)
    HTTPXClientInstrumentor().instrument(tracer_provider=provider)
