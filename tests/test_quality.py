from __future__ import annotations

import pandas as pd

from food_delivery_ops.quality import build_quality_report, validate_quality_report


def test_quality_report_detects_basic_structure() -> None:
    frame = pd.DataFrame(
        {
            "delivery_time": [20, 30, 40],
            "cancellation": [0, 1, 0],
            "customer_satisfaction": [4.5, 3.2, 2.1],
            "order_time": ["2026-05-01 10:00:00", "2026-05-01 11:00:00", "2026-05-01 12:00:00"],
        }
    )
    report = build_quality_report(frame)
    issues = validate_quality_report(report, min_rows=1)
    assert report.row_count == 3
    assert report.column_count == 4
    assert isinstance(issues, list)
