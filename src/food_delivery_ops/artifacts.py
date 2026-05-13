from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TYPE_CHECKING

import json

if TYPE_CHECKING:
    from .training import ModelBundle


def build_artifact_manifest(bundle: "ModelBundle", source_data_path: str | Path, quality_report_path: str | Path | None = None) -> dict[str, Any]:
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source_data_path": str(source_data_path),
        "quality_report_path": str(quality_report_path) if quality_report_path else None,
        "feature_count": len(bundle.feature_columns),
        "feature_columns": bundle.feature_columns,
        "target_columns": bundle.target_columns,
        "time_column": bundle.time_column,
        "model_types": bundle.model_types,
        "metrics": bundle.metrics,
        "label_definitions": bundle.label_definitions,
        "tasks": list(bundle.models.keys()),
    }


def save_artifact_manifest(manifest: dict[str, Any], path: str | Path) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    return destination

