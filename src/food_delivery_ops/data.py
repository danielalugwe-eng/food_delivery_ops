from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from .config import TARGET_CANDIDATES, TIME_CANDIDATES


def normalize_column_name(name: str) -> str:
    cleaned = re.sub(r"[^0-9a-zA-Z]+", "_", name.strip().lower())
    cleaned = re.sub(r"_+", "_", cleaned)
    return cleaned.strip("_")


def normalize_columns(frame: pd.DataFrame) -> pd.DataFrame:
    renamed = {column: normalize_column_name(str(column)) for column in frame.columns}
    return frame.rename(columns=renamed).copy()


def resolve_column(columns: Iterable[str], candidates: Iterable[str]) -> str | None:
    column_set = {normalize_column_name(column) for column in columns}
    for candidate in candidates:
        normalized = normalize_column_name(candidate)
        if normalized in column_set:
            return normalized
    return None


def load_dataset(path: str | Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    return normalize_columns(frame)


@dataclass(frozen=True)
class TargetMapping:
    delivery_time: str | None = None
    cancellation: str | None = None
    satisfaction: str | None = None
    risk: str | None = None
    time_column: str | None = None


def infer_target_mapping(frame: pd.DataFrame) -> TargetMapping:
    columns = list(frame.columns)
    return TargetMapping(
        delivery_time=resolve_column(columns, TARGET_CANDIDATES["delivery_time"]),
        cancellation=resolve_column(columns, TARGET_CANDIDATES["cancellation"]),
        satisfaction=resolve_column(columns, TARGET_CANDIDATES["satisfaction"]),
        risk=resolve_column(columns, TARGET_CANDIDATES["risk"]),
        time_column=resolve_column(columns, TIME_CANDIDATES),
    )


def coerce_binary_target(series: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(series):
        return series.fillna(0).astype(float).round().clip(lower=0, upper=1).astype(int)

    normalized = series.astype(str).str.strip().str.lower()
    true_values = {"1", "true", "t", "yes", "y", "cancelled", "canceled"}
    false_values = {"0", "false", "f", "no", "n"}
    mapped = normalized.map(lambda value: 1 if value in true_values else 0 if value in false_values else np.nan)
    if mapped.isna().any():
        mapped = mapped.fillna(pd.Series(pd.factorize(normalized)[0], index=series.index).clip(lower=0))
        mapped = mapped.where(mapped >= 0, 0)
    return mapped.astype(int)


def add_time_features(frame: pd.DataFrame, time_column: str | None) -> pd.DataFrame:
    enriched = frame.copy()
    if not time_column or time_column not in enriched.columns:
        return enriched

    timestamps = pd.to_datetime(enriched[time_column], errors="coerce", utc=True)
    enriched[f"{time_column}_year"] = timestamps.dt.year
    enriched[f"{time_column}_month"] = timestamps.dt.month
    enriched[f"{time_column}_day"] = timestamps.dt.day
    enriched[f"{time_column}_dayofweek"] = timestamps.dt.dayofweek
    enriched[f"{time_column}_hour"] = timestamps.dt.hour
    return enriched


def add_row_features(frame: pd.DataFrame) -> pd.DataFrame:
    enriched = frame.copy()
    numeric = enriched.select_dtypes(include=["number", "bool"]).copy()
    enriched["row_missing_count"] = enriched.isna().sum(axis=1)
    if numeric.empty:
        return enriched

    enriched["row_numeric_mean"] = numeric.mean(axis=1)
    enriched["row_numeric_sum"] = numeric.sum(axis=1)
    enriched["row_numeric_std"] = numeric.std(axis=1).fillna(0)
    return enriched


def derive_risk_label(frame: pd.DataFrame, mapping: TargetMapping) -> pd.Series:
    candidate_parts: list[pd.Series] = []

    if mapping.cancellation and mapping.cancellation in frame.columns:
        candidate_parts.append(coerce_binary_target(frame[mapping.cancellation]).astype(int))

    if mapping.satisfaction and mapping.satisfaction in frame.columns:
        satisfaction = pd.to_numeric(frame[mapping.satisfaction], errors="coerce")
        percentile = 0.25 if len(satisfaction) >= 20 else 0.40
        cutoff = max(float(satisfaction.quantile(percentile)), 3.5)
        candidate_parts.append((satisfaction <= cutoff).fillna(False).astype(int))

    if mapping.delivery_time and mapping.delivery_time in frame.columns:
        delivery_time = pd.to_numeric(frame[mapping.delivery_time], errors="coerce")
        percentile = 0.90 if len(delivery_time) >= 20 else 0.70
        cutoff = delivery_time.quantile(percentile)
        candidate_parts.append((delivery_time >= cutoff).fillna(False).astype(int))

    if not candidate_parts:
        return pd.Series(np.zeros(len(frame), dtype=int), index=frame.index)

    stacked = pd.concat(candidate_parts, axis=1).fillna(0)
    return (stacked.sum(axis=1) > 0).astype(int)


def train_valid_test_split(frame: pd.DataFrame, time_column: str | None, validation_size: float = 0.15, test_size: float = 0.15) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    ordered = frame.copy()
    if time_column and time_column in ordered.columns:
        ordered[time_column] = pd.to_datetime(ordered[time_column], errors="coerce", utc=True)
        ordered = ordered.sort_values(time_column)
    else:
        ordered = ordered.sample(frac=1.0, random_state=42)

    n_rows = len(ordered)
    test_count = max(1, int(round(n_rows * test_size)))
    validation_count = max(1, int(round(n_rows * validation_size)))
    train_end = max(1, n_rows - validation_count - test_count)
    valid_end = max(train_end + 1, n_rows - test_count)

    train_frame = ordered.iloc[:train_end].copy()
    valid_frame = ordered.iloc[train_end:valid_end].copy()
    test_frame = ordered.iloc[valid_end:].copy()
    return train_frame, valid_frame, test_frame


def select_feature_columns(frame: pd.DataFrame, excluded: Iterable[str]) -> list[str]:
    excluded_set = {normalize_column_name(column) for column in excluded}
    selected: list[str] = []

    for column in frame.columns:
        normalized = normalize_column_name(column)
        if normalized in excluded_set:
            continue
        if normalized.endswith("_id") or normalized == "id":
            continue
        if frame[column].nunique(dropna=True) > max(20, int(len(frame) * 0.95)) and pd.api.types.is_numeric_dtype(frame[column]):
            continue
        selected.append(column)

    return selected


def build_training_frame(frame: pd.DataFrame) -> tuple[pd.DataFrame, TargetMapping]:
    normalized = normalize_columns(frame)
    mapping = infer_target_mapping(normalized)
    enriched = add_time_features(normalized, mapping.time_column)
    enriched = add_row_features(enriched)
    return enriched, mapping
