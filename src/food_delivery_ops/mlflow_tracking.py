"""MLflow experiment tracking helpers for food-delivery-ops.

Usage
-----
from food_delivery_ops.mlflow_tracking import log_bundle_run

result = train_from_csv(data_path, artifact_path)
log_bundle_run(result, experiment_name="delivery-ops")
"""
from __future__ import annotations

from pathlib import Path
from typing import Any


def log_bundle_run(
    train_result: dict[str, Any],
    experiment_name: str = "food-delivery-ops",
    run_name: str | None = None,
) -> None:
    """Log a training result dict to MLflow if mlflow is installed."""
    try:
        import mlflow  # noqa: PLC0415
    except ImportError:
        print("[mlflow_tracking] mlflow not installed — skipping experiment tracking.")
        return

    mlflow.set_experiment(experiment_name)

    with mlflow.start_run(run_name=run_name):
        # log per-task metrics
        metrics_by_task: dict[str, dict[str, float]] = train_result.get("metrics", {})
        for task, metrics in metrics_by_task.items():
            for metric_name, value in metrics.items():
                mlflow.log_metric(f"{task}/{metric_name}", value)

        # log params
        mlflow.log_param("tasks", ",".join(train_result.get("tasks", [])))
        mlflow.log_param("artifact_path", train_result.get("artifact_path", ""))

        # log artifacts
        for key in ("artifact_path", "manifest_path", "quality_report_path", "model_card_path"):
            path = train_result.get(key)
            if path and Path(path).exists():
                mlflow.log_artifact(str(path))
