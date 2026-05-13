from __future__ import annotations

from pathlib import Path

from .data import load_dataset
from .model_card import build_model_card, save_model_card
from .quality import build_quality_report, save_quality_report, validate_quality_report
from .monitoring import compute_drift_report
from .training import load_bundle, save_bundle_with_manifest, train_model_bundle


def train_from_csv(data_path: str | Path, artifact_path: str | Path, min_rows: int = 1000) -> dict[str, object]:
    frame = load_dataset(data_path)
    quality_report = build_quality_report(frame)
    quality_issues = validate_quality_report(quality_report, min_rows=min_rows)
    if quality_issues:
        raise ValueError("; ".join(quality_issues))

    bundle, metrics = train_model_bundle(frame)
    quality_report_path = Path(artifact_path).with_suffix(".quality.json")
    save_quality_report(quality_report, quality_report_path)
    saved_path, manifest_path = save_bundle_with_manifest(
        bundle,
        artifact_path,
        source_data_path=data_path,
        quality_report_path=quality_report_path,
    )
    model_card_path = Path(artifact_path).with_suffix(".md")
    save_model_card(build_model_card(bundle, source_data_path=data_path, quality_report=quality_report), model_card_path)
    return {
        "artifact_path": str(saved_path),
        "manifest_path": str(manifest_path),
        "quality_report_path": str(quality_report_path),
        "model_card_path": str(model_card_path),
        "metrics": metrics,
        "tasks": list(bundle.models.keys()),
    }


def audit_drift(reference_artifact: str | Path, reference_data_path: str | Path, current_data_path: str | Path) -> dict[str, object]:
    bundle = load_bundle(reference_artifact)
    reference_frame = load_dataset(reference_data_path)
    current_frame = load_dataset(current_data_path)
    report = compute_drift_report(reference_frame, current_frame, bundle.feature_columns)
    return {
        "max_drift": report.max_drift,
        "drift_by_column": report.drift_by_column,
    }
