from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class ProjectPaths:
    root: Path = PROJECT_ROOT
    data_dir: Path = PROJECT_ROOT / "data"
    raw_data_dir: Path = PROJECT_ROOT / "data" / "raw"
    processed_data_dir: Path = PROJECT_ROOT / "data" / "processed"
    artifact_dir: Path = PROJECT_ROOT / "artifacts"
    dbt_dir: Path = PROJECT_ROOT / "analytics" / "dbt"


PROJECT_PATHS = ProjectPaths()


TARGET_CANDIDATES = {
    "delivery_time": (
        "delivery_time",
        "time_taken",
        "delivery_duration",
        "delivery_duration_minutes",
        "actual_delivery_time",
    ),
    "cancellation": (
        "is_cancelled",
        "cancelled",
        "cancellation_flag",
        "cancellation",
        "order_cancelled",
    ),
    "satisfaction": (
        "customer_satisfaction",
        "satisfaction",
        "rating",
        "customer_rating",
        "order_rating",
    ),
    "risk": (
        "is_risky_order",
        "risk_flag",
        "order_risk",
    ),
}

TIME_CANDIDATES = (
    "order_timestamp",
    "created_at",
    "order_time",
    "request_time",
    "timestamp",
    "order_datetime",
)
