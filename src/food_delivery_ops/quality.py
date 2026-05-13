from __future__ import annotations

from dataclasses import dataclass, asdict
import json
from pathlib import Path
from typing import Any

import pandas as pd

from .data import infer_target_mapping, normalize_columns


@dataclass(frozen=True)
class DatasetQualityReport:
    row_count: int
    column_count: int
    missing_by_column: dict[str, int]
    duplicate_rows: int
    numeric_summary: dict[str, dict[str, float]]
    categorical_summary: dict[str, dict[str, Any]]
    target_mapping: dict[str, str | None]
    issues: list[str]


def _numeric_summary(frame: pd.DataFrame) -> dict[str, dict[str, float]]:
    summary: dict[str, dict[str, float]] = {}
    numeric = frame.select_dtypes(include=["number", "bool"])
    for column in numeric.columns:
        series = pd.to_numeric(numeric[column], errors="coerce")
        summary[column] = {
            "mean": float(series.mean()) if series.notna().any() else 0.0,
            "std": float(series.std()) if series.notna().any() else 0.0,
            "min": float(series.min()) if series.notna().any() else 0.0,
            "p25": float(series.quantile(0.25)) if series.notna().any() else 0.0,
            "median": float(series.median()) if series.notna().any() else 0.0,
            "p75": float(series.quantile(0.75)) if series.notna().any() else 0.0,
            "max": float(series.max()) if series.notna().any() else 0.0,
        }
    return summary


def _categorical_summary(frame: pd.DataFrame) -> dict[str, dict[str, Any]]:
    summary: dict[str, dict[str, Any]] = {}
    categorical = frame.select_dtypes(exclude=["number", "bool"])
    for column in categorical.columns:
        series = categorical[column].astype(str)
        top_values = series.value_counts(dropna=False).head(5)
        summary[column] = {
            "unique_count": int(series.nunique(dropna=True)),
            "top_values": top_values.to_dict(),
        }
    return summary


def build_quality_report(frame: pd.DataFrame) -> DatasetQualityReport:
    normalized = normalize_columns(frame)
    mapping = infer_target_mapping(normalized)
    missing_by_column = normalized.isna().sum().to_dict()
    duplicate_rows = int(normalized.duplicated().sum())
    issues: list[str] = []

    if normalized.empty:
        issues.append("dataset is empty")

    if duplicate_rows > 0:
        issues.append(f"{duplicate_rows} duplicate rows detected")

    max_missing_share = float(normalized.isna().mean().max()) if not normalized.empty else 0.0
    if max_missing_share > 0.4:
        issues.append("one or more columns have more than 40% missing values")

    target_mapping = {
        "delivery_time": mapping.delivery_time,
        "cancellation": mapping.cancellation,
        "satisfaction": mapping.satisfaction,
        "risk": mapping.risk,
        "time_column": mapping.time_column,
    }

    for key, value in target_mapping.items():
        if key != "risk" and value is None:
            issues.append(f"missing canonical target candidate for {key}")

    return DatasetQualityReport(
        row_count=int(len(normalized)),
        column_count=int(len(normalized.columns)),
        missing_by_column={column: int(count) for column, count in missing_by_column.items()},
        duplicate_rows=duplicate_rows,
        numeric_summary=_numeric_summary(normalized),
        categorical_summary=_categorical_summary(normalized),
        target_mapping=target_mapping,
        issues=issues,
    )


def validate_quality_report(report: DatasetQualityReport, min_rows: int = 1000) -> list[str]:
    issues = list(report.issues)
    if report.row_count < min_rows:
        issues.append(f"row count {report.row_count} is below minimum threshold {min_rows}")

    required_targets = [report.target_mapping.get("delivery_time"), report.target_mapping.get("cancellation"), report.target_mapping.get("satisfaction")]
    if not any(required_targets):
        issues.append("none of the core target columns could be inferred")

    return issues


def save_quality_report(report: DatasetQualityReport, path: str | Path) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(asdict(report), indent=2, default=str), encoding="utf-8")
    return destination
