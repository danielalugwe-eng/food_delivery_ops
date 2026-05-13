"""Prometheus metrics exposition for the FastAPI inference service.

Mount this router in api.py:
    from food_delivery_ops.metrics_server import metrics_router
    app.include_router(metrics_router)

Or expose a /metrics endpoint separately on port 9090.
"""
from __future__ import annotations

import time
from collections import defaultdict
from typing import Any

# lightweight counter without prometheus_client dependency
_counters: dict[str, int] = defaultdict(int)
_histograms: dict[str, list[float]] = defaultdict(list)


def increment(name: str, labels: dict[str, str] | None = None) -> None:
    key = name if not labels else f"{name}{{{','.join(f'{k}={v}' for k, v in sorted(labels.items()))}}}"
    _counters[key] += 1


def observe(name: str, value: float, labels: dict[str, str] | None = None) -> None:
    key = name if not labels else f"{name}{{{','.join(f'{k}={v}' for k, v in sorted(labels.items()))}}}"
    _histograms[key].append(value)


def render_text() -> str:
    lines: list[str] = []
    for key, count in _counters.items():
        lines.append(f"{key} {count}")
    for key, values in _histograms.items():
        if values:
            avg = sum(values) / len(values)
            lines.append(f"{key}_count {len(values)}")
            lines.append(f"{key}_sum {sum(values):.6f}")
            lines.append(f"{key}_avg {avg:.6f}")
    return "\n".join(lines) + "\n"


# ── optional FastAPI router ────────────────────────────────────────────────────
try:
    from fastapi import APIRouter
    from fastapi.responses import PlainTextResponse

    metrics_router = APIRouter()

    @metrics_router.get("/metrics", response_class=PlainTextResponse, include_in_schema=False)
    def metrics_endpoint() -> str:
        return render_text()

except ImportError:
    metrics_router = None  # type: ignore[assignment]


# ── timing context manager ─────────────────────────────────────────────────────
class Timer:
    """Context manager that records elapsed seconds via observe()."""

    def __init__(self, metric_name: str, labels: dict[str, str] | None = None) -> None:
        self.metric_name = metric_name
        self.labels = labels
        self._start = 0.0

    def __enter__(self) -> "Timer":
        self._start = time.perf_counter()
        return self

    def __exit__(self, *args: Any) -> None:
        elapsed = time.perf_counter() - self._start
        observe(self.metric_name, elapsed, self.labels)
