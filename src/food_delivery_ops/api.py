from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .config import PROJECT_PATHS
from .training import load_bundle, score_records


class PredictionRequest(BaseModel):
    records: list[dict[str, Any]] = Field(default_factory=list)


class PredictionResponse(BaseModel):
    predictions: list[dict[str, Any]]


def create_app(artifact_path: str | Path | None = None) -> FastAPI:
    app = FastAPI(title="AI Food Delivery Command Center", version="0.1.0")
    resolved_artifact_path = Path(artifact_path or PROJECT_PATHS.artifact_dir / "model_bundle.joblib")

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/metadata")
    def metadata() -> dict[str, Any]:
        if not resolved_artifact_path.exists():
            return {"artifact_ready": False, "artifact_path": str(resolved_artifact_path)}
        bundle = load_bundle(resolved_artifact_path)
        manifest_path = resolved_artifact_path.with_suffix(".json")
        manifest: dict[str, Any] | None = None
        if manifest_path.exists():
            import json

            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        return {
            "artifact_ready": True,
            "artifact_path": str(resolved_artifact_path),
            "feature_count": len(bundle.feature_columns),
            "tasks": list(bundle.models.keys()),
            "metrics": bundle.metrics,
            "manifest": manifest,
        }

    @app.post("/predict", response_model=PredictionResponse)
    def predict(request: PredictionRequest) -> PredictionResponse:
        if not resolved_artifact_path.exists():
            raise HTTPException(status_code=404, detail="Model artifact not found. Train the bundle first.")
        bundle = load_bundle(resolved_artifact_path)
        predictions = score_records(bundle, request.records)
        return PredictionResponse(predictions=predictions)

    return app


app = create_app()
