from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

try:
    from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, mean_squared_error, precision_score, r2_score, recall_score, roc_auc_score
except Exception:
    accuracy_score = None
    f1_score = None
    mean_absolute_error = None
    mean_squared_error = None
    precision_score = None
    r2_score = None
    recall_score = None
    roc_auc_score = None


def _as_arrays(y_true: pd.Series, y_pred: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    true_values = pd.to_numeric(y_true, errors="coerce")
    pred_values = pd.to_numeric(y_pred, errors="coerce")

    true_array = np.asarray(true_values, dtype=float)
    pred_array = np.asarray(pred_values, dtype=float)

    mask = np.isfinite(true_array) & np.isfinite(pred_array)
    return true_array[mask], pred_array[mask]


def _safe_divide(numerator: float, denominator: float) -> float:
    if denominator == 0:
        return 0.0
    return float(numerator / denominator)


def _fallback_regression_summary(y_true: pd.Series, y_pred: pd.Series) -> dict[str, float]:
    true_values, pred_values = _as_arrays(y_true, y_pred)
    if len(true_values) == 0:
        return {"rmse": 0.0, "mae": 0.0, "r2": 0.0}

    errors = true_values - pred_values
    mse = float(np.mean(np.square(errors)))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(errors)))

    true_mean = float(np.mean(true_values))
    ss_res = float(np.sum(np.square(errors)))
    ss_tot = float(np.sum(np.square(true_values - true_mean)))
    r2 = 0.0 if ss_tot == 0 else float(1.0 - (ss_res / ss_tot))
    return {"rmse": rmse, "mae": mae, "r2": r2}


def _binary_rates(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float, float, float]:
    tp = float(np.sum((y_true == 1) & (y_pred == 1)))
    tn = float(np.sum((y_true == 0) & (y_pred == 0)))
    fp = float(np.sum((y_true == 0) & (y_pred == 1)))
    fn = float(np.sum((y_true == 1) & (y_pred == 0)))

    accuracy = _safe_divide(tp + tn, tp + tn + fp + fn)
    precision = _safe_divide(tp, tp + fp)
    recall = _safe_divide(tp, tp + fn)
    f1 = _safe_divide(2 * precision * recall, precision + recall)
    return accuracy, precision, recall, f1


def _fallback_roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    positives = y_score[y_true == 1]
    negatives = y_score[y_true == 0]
    if len(positives) == 0 or len(negatives) == 0:
        return 0.0

    wins = 0.0
    total = 0.0
    for pos in positives:
        for neg in negatives:
            total += 1.0
            if pos > neg:
                wins += 1.0
            elif pos == neg:
                wins += 0.5
    return _safe_divide(wins, total)


def _fallback_classification_summary(y_true: pd.Series, y_pred: pd.Series, y_score: pd.Series | None = None) -> dict[str, float]:
    true_values, pred_values = _as_arrays(y_true, y_pred)
    if len(true_values) == 0:
        metrics = {"accuracy": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0}
    else:
        true_binary = (true_values >= 0.5).astype(int)
        pred_binary = (pred_values >= 0.5).astype(int)
        accuracy, precision, recall, f1 = _binary_rates(true_binary, pred_binary)
        metrics = {
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }

    if y_score is not None and len(true_values) > 0:
        score_values = np.asarray(pd.to_numeric(y_score, errors="coerce"), dtype=float)
        mask = np.isfinite(score_values)
        if np.any(mask):
            true_binary = (true_values[mask] >= 0.5).astype(int)
            score_binary = score_values[mask]
            if len(np.unique(true_binary)) > 1:
                metrics["roc_auc"] = _fallback_roc_auc(true_binary, score_binary)
    return metrics


def population_stability_index(expected: pd.Series, actual: pd.Series, bins: int = 10) -> float:
    expected_values = pd.to_numeric(expected, errors="coerce").dropna()
    actual_values = pd.to_numeric(actual, errors="coerce").dropna()
    if expected_values.empty or actual_values.empty:
        return 0.0

    combined_min = min(expected_values.min(), actual_values.min())
    combined_max = max(expected_values.max(), actual_values.max())
    if combined_min == combined_max:
        return 0.0

    edges = np.linspace(combined_min, combined_max, bins + 1)
    expected_counts, _ = np.histogram(expected_values, bins=edges)
    actual_counts, _ = np.histogram(actual_values, bins=edges)

    expected_dist = np.clip(expected_counts / max(expected_counts.sum(), 1), 1e-6, None)
    actual_dist = np.clip(actual_counts / max(actual_counts.sum(), 1), 1e-6, None)
    return float(np.sum((actual_dist - expected_dist) * np.log(actual_dist / expected_dist)))


def regression_summary(y_true: pd.Series, y_pred: pd.Series) -> dict[str, float]:
    if mean_squared_error is None or mean_absolute_error is None or r2_score is None:
        return _fallback_regression_summary(y_true, y_pred)
    return {
        "rmse": float(mean_squared_error(y_true, y_pred, squared=False)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def classification_summary(y_true: pd.Series, y_pred: pd.Series, y_score: pd.Series | None = None) -> dict[str, float]:
    if accuracy_score is None or precision_score is None or recall_score is None or f1_score is None:
        return _fallback_classification_summary(y_true, y_pred, y_score)

    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }
    if y_score is not None and len(pd.unique(y_true)) > 1:
        try:
            metrics["roc_auc"] = float(roc_auc_score(y_true, y_score))
        except ValueError:
            metrics["roc_auc"] = 0.0
    return metrics


@dataclass(frozen=True)
class DriftReport:
    drift_by_column: dict[str, float]

    @property
    def max_drift(self) -> float:
        return max(self.drift_by_column.values(), default=0.0)


def compute_drift_report(reference: pd.DataFrame, current: pd.DataFrame, columns: list[str]) -> DriftReport:
    report: dict[str, float] = {}
    for column in columns:
        if column not in reference.columns or column not in current.columns:
            continue
        report[column] = population_stability_index(reference[column], current[column])
    return DriftReport(report)
