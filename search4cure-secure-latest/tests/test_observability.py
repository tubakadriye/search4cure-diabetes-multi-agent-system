import asyncio
from datetime import datetime, timedelta, timezone


def test_coordinator_litellm_callback_records_model_latency_and_outcome():
    import litellm

    from app.agents import coordinator as _coordinator  # noqa: F401 - registers the callback
    from app.observability import MODEL_DURATION, MODEL_REQUESTS

    callback = next(
        item for item in litellm.callbacks
        if type(item).__name__ == "Search4CureMetricsLogger"
    )
    model = "unit-test-observability-model"
    start = datetime.now(timezone.utc)
    end = start + timedelta(milliseconds=125)

    asyncio.run(callback.async_log_success_event(
        {"model": model, "messages": [{"role": "user", "content": "sensitive query"}]},
        {"content": "private response"}, start, end,
    ))

    assert MODEL_REQUESTS.labels(model=model, outcome="success")._value.get() >= 1
    assert MODEL_DURATION.labels(model=model, outcome="success")._sum.get() >= 0.125
