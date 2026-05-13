from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

try:
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder

    SKLEARN_AVAILABLE = True
except Exception:
    ColumnTransformer = Any  # type: ignore[assignment]
    Pipeline = Any  # type: ignore[assignment]
    SimpleImputer = None
    OneHotEncoder = None
    RandomForestClassifier = None
    RandomForestRegressor = None
    SKLEARN_AVAILABLE = False

from .artifacts import build_artifact_manifest, save_artifact_manifest
from .data import build_training_frame, coerce_binary_target, derive_risk_label, select_feature_columns, train_valid_test_split
from .monitoring import classification_summary, regression_summary


def _make_preprocessor(feature_frame: pd.DataFrame, feature_columns: list[str]) -> ColumnTransformer:
    if not SKLEARN_AVAILABLE:
        raise RuntimeError("scikit-learn preprocessing requested but sklearn is unavailable")

    numeric_columns = [column for column in feature_columns if pd.api.types.is_numeric_dtype(feature_frame[column])]
    categorical_columns = [column for column in feature_columns if column not in numeric_columns]

    numeric_pipeline = Pipeline([("imputer", SimpleImputer(strategy="median"))])
    categorical_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    return ColumnTransformer(
        [
            ("numeric", numeric_pipeline, numeric_columns),
            ("categorical", categorical_pipeline, categorical_columns),
        ],
        remainder="drop",
    )


@dataclass
class ModelBundle:
    feature_columns: list[str]
    target_columns: dict[str, str]
    time_column: str | None
    model_types: dict[str, str]
    metrics: dict[str, dict[str, float]]
    label_definitions: dict[str, Any]
    models: dict[str, Any]


class FallbackRegressor:
    def __init__(self) -> None:
        self.mean_value = 0.0

    def fit(self, X: Any, y: pd.Series) -> "FallbackRegressor":
        values = pd.to_numeric(y, errors="coerce").dropna()
        self.mean_value = float(values.mean()) if not values.empty else 0.0
        return self

    def predict(self, X: Any) -> np.ndarray:
        size = len(X) if hasattr(X, "__len__") else 1
        return np.full(size, self.mean_value, dtype=float)


class FallbackClassifier:
    def __init__(self) -> None:
        self.positive_rate = 0.0

    def fit(self, X: Any, y: pd.Series) -> "FallbackClassifier":
        values = pd.to_numeric(y, errors="coerce").dropna()
        self.positive_rate = float(values.mean()) if not values.empty else 0.0
        self.positive_rate = float(np.clip(self.positive_rate, 0.0, 1.0))
        return self

    def predict(self, X: Any) -> np.ndarray:
        size = len(X) if hasattr(X, "__len__") else 1
        label = int(self.positive_rate >= 0.5)
        return np.full(size, label, dtype=int)

    def predict_proba(self, X: Any) -> np.ndarray:
        size = len(X) if hasattr(X, "__len__") else 1
        positive = np.full((size, 1), self.positive_rate, dtype=float)
        negative = 1.0 - positive
        return np.hstack([negative, positive])


def _prepare_targets(frame: pd.DataFrame, mapping) -> tuple[pd.DataFrame, dict[str, str], dict[str, pd.Series], dict[str, str]]:
    target_columns: dict[str, str] = {}
    targets: dict[str, pd.Series] = {}
    model_types: dict[str, str] = {}

    if mapping.delivery_time and mapping.delivery_time in frame.columns:
        target_columns["delivery_time"] = mapping.delivery_time
        targets["delivery_time"] = pd.to_numeric(frame[mapping.delivery_time], errors="coerce")
        model_types["delivery_time"] = "regression"

    if mapping.satisfaction and mapping.satisfaction in frame.columns:
        target_columns["satisfaction"] = mapping.satisfaction
        targets["satisfaction"] = pd.to_numeric(frame[mapping.satisfaction], errors="coerce")
        model_types["satisfaction"] = "regression"

    if mapping.cancellation and mapping.cancellation in frame.columns:
        target_columns["cancellation"] = mapping.cancellation
        targets["cancellation"] = coerce_binary_target(frame[mapping.cancellation])
        model_types["cancellation"] = "classification"

    risk_series = derive_risk_label(frame, mapping)
    target_columns["risk"] = "derived_risk_label"
    targets["risk"] = risk_series
    model_types["risk"] = "classification"

    return frame.copy(), target_columns, targets, model_types


def _estimator_for_task(task_name: str, task_type: str):
    if not SKLEARN_AVAILABLE:
        if task_type == "regression":
            return FallbackRegressor()
        return FallbackClassifier()

    if task_type == "regression":
        return RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)
    return RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1, class_weight="balanced")


def _baseline_predictions(task_type: str, train_target: pd.Series, evaluation_frame: pd.DataFrame) -> tuple[pd.Series, pd.Series | None]:
    if task_type == "regression":
        baseline_value = float(train_target.dropna().mean()) if train_target.dropna().any() else 0.0
        return pd.Series([baseline_value] * len(evaluation_frame), index=evaluation_frame.index), None

    positive_rate = float(train_target.dropna().mean()) if train_target.dropna().any() else 0.0
    predicted_class = int(positive_rate >= 0.5)
    predicted_labels = pd.Series([predicted_class] * len(evaluation_frame), index=evaluation_frame.index)
    predicted_scores = pd.Series([positive_rate] * len(evaluation_frame), index=evaluation_frame.index)
    return predicted_labels, predicted_scores


def train_model_bundle(raw_frame: pd.DataFrame) -> tuple[ModelBundle, dict[str, dict[str, float]]]:
    prepared_frame, mapping = build_training_frame(raw_frame)
    prepared_frame, target_columns, targets, model_types = _prepare_targets(prepared_frame, mapping)

    excluded = list(target_columns.values()) + [column for column in [mapping.time_column] if column]
    feature_columns = select_feature_columns(prepared_frame, excluded=excluded)
    train_frame, valid_frame, test_frame = train_valid_test_split(prepared_frame, mapping.time_column)

    models: dict[str, Any] = {}
    metrics: dict[str, dict[str, float]] = {}

    for task_name, target_series in targets.items():
        task_type = model_types[task_name]
        train_target = target_series.loc[train_frame.index]
        valid_target = target_series.loc[valid_frame.index]
        test_target = target_series.loc[test_frame.index]

        non_null_train = train_target.notna()
        if non_null_train.sum() < 10:
            continue

        estimator = _estimator_for_task(task_name, task_type)
        if SKLEARN_AVAILABLE:
            model = Pipeline(
                [
                    ("preprocessor", _make_preprocessor(prepared_frame, feature_columns)),
                    ("estimator", estimator),
                ]
            )
            model.fit(train_frame[feature_columns], train_target.loc[train_frame.index])
        else:
            model = estimator
            model.fit(train_frame[feature_columns], train_target.loc[train_frame.index])
        models[task_name] = model

        if task_type == "regression":
            valid_pred = model.predict(valid_frame[feature_columns])
            test_pred = model.predict(test_frame[feature_columns])
            metrics[f"{task_name}_valid"] = regression_summary(valid_target, valid_pred)
            metrics[f"{task_name}_test"] = regression_summary(test_target, test_pred)
            baseline_valid_pred, _ = _baseline_predictions(task_type, train_target, valid_frame)
            baseline_test_pred, _ = _baseline_predictions(task_type, train_target, test_frame)
            metrics[f"{task_name}_baseline_valid"] = regression_summary(valid_target, baseline_valid_pred)
            metrics[f"{task_name}_baseline_test"] = regression_summary(test_target, baseline_test_pred)
        else:
            valid_pred = model.predict(valid_frame[feature_columns])
            valid_score = model.predict_proba(valid_frame[feature_columns])[:, 1] if hasattr(model, "predict_proba") else None
            test_pred = model.predict(test_frame[feature_columns])
            test_score = model.predict_proba(test_frame[feature_columns])[:, 1] if hasattr(model, "predict_proba") else None
            metrics[f"{task_name}_valid"] = classification_summary(valid_target, valid_pred, valid_score)
            metrics[f"{task_name}_test"] = classification_summary(test_target, test_pred, test_score)
            baseline_valid_pred, baseline_valid_score = _baseline_predictions(task_type, train_target, valid_frame)
            baseline_test_pred, baseline_test_score = _baseline_predictions(task_type, train_target, test_frame)
            metrics[f"{task_name}_baseline_valid"] = classification_summary(valid_target, baseline_valid_pred, baseline_valid_score)
            metrics[f"{task_name}_baseline_test"] = classification_summary(test_target, baseline_test_pred, baseline_test_score)

    bundle = ModelBundle(
        feature_columns=feature_columns,
        target_columns=target_columns,
        time_column=mapping.time_column,
        model_types=model_types,
        metrics=metrics,
        label_definitions={"risk": "cancellation OR low_satisfaction OR long_delivery_time"},
        models=models,
    )
    return bundle, metrics


def save_bundle(bundle: ModelBundle, path: str | Path) -> Path:
    artifact_path = Path(path)
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, artifact_path)
    return artifact_path


def save_bundle_with_manifest(bundle: ModelBundle, path: str | Path, source_data_path: str | Path, quality_report_path: str | Path | None = None) -> tuple[Path, Path]:
    artifact_path = save_bundle(bundle, path)
    manifest = build_artifact_manifest(bundle, source_data_path=source_data_path, quality_report_path=quality_report_path)
    manifest_path = artifact_path.with_suffix(".json")
    save_artifact_manifest(manifest, manifest_path)
    return artifact_path, manifest_path


def load_bundle(path: str | Path) -> ModelBundle:
    return joblib.load(path)


def score_records(bundle: ModelBundle, records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    from .data import add_row_features, add_time_features, normalize_columns

    frame = pd.DataFrame(records)
    frame = normalize_columns(frame)
    frame = add_time_features(frame, bundle.time_column)
    frame = add_row_features(frame)

    for column in bundle.feature_columns:
        if column not in frame.columns:
            frame[column] = pd.NA

    features = frame[bundle.feature_columns]
    outputs: list[dict[str, Any]] = []

    for row_index in range(len(features)):
        prediction: dict[str, Any] = {}
        row = features.iloc[[row_index]]
        for task_name, model in bundle.models.items():
            if bundle.model_types[task_name] == "classification" and hasattr(model, "predict_proba"):
                prediction[task_name] = float(model.predict_proba(row)[0, 1])
            else:
                prediction[task_name] = float(model.predict(row)[0])
        outputs.append(prediction)
    return outputs
