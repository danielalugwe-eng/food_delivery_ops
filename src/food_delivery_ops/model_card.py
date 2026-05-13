from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from .quality import DatasetQualityReport

if TYPE_CHECKING:
    from .training import ModelBundle


def build_model_card(bundle: "ModelBundle", source_data_path: str | Path, quality_report: DatasetQualityReport | None = None) -> str:
    lines: list[str] = []
    lines.append("# Food Delivery Command Center Model Card")
    lines.append("")
    lines.append(f"- Source data: `{source_data_path}`")
    lines.append(f"- Features: {len(bundle.feature_columns)}")
    lines.append(f"- Tasks: {', '.join(bundle.models.keys()) or 'none'}")
    lines.append(f"- Time column: {bundle.time_column or 'none'}")
    lines.append("")
    lines.append("## Targets")
    for task_name, column_name in bundle.target_columns.items():
        lines.append(f"- {task_name}: {column_name}")
    lines.append("")
    lines.append("## Metrics")
    for metric_name, metric_values in bundle.metrics.items():
        lines.append(f"- {metric_name}: {metric_values}")
    if quality_report is not None:
        lines.append("")
        lines.append("## Data Quality")
        lines.append(f"- Rows: {quality_report.row_count}")
        lines.append(f"- Columns: {quality_report.column_count}")
        lines.append(f"- Duplicate rows: {quality_report.duplicate_rows}")
        lines.append(f"- Issues: {quality_report.issues}")
    lines.append("")
    lines.append("## Intended Use")
    lines.append("Predict delivery time, cancellation risk, customer satisfaction, and risky orders for operational decision support.")
    lines.append("")
    lines.append("## Limitations")
    lines.append("Synthetic Kaggle data is a development baseline and must be validated against real operational traffic before production use.")
    return "\n".join(lines)


def save_model_card(markdown: str, path: str | Path) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(markdown, encoding="utf-8")
    return destination
