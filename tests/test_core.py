from __future__ import annotations

import pandas as pd

from food_delivery_ops.data import build_training_frame, coerce_binary_target, derive_risk_label
from food_delivery_ops.monitoring import population_stability_index


def test_coerce_binary_target_handles_strings() -> None:
    series = pd.Series(["yes", "no", "cancelled", "false"])
    coerced = coerce_binary_target(series)
    assert coerced.tolist() == [1, 0, 1, 0]


def test_derive_risk_label_uses_operational_signals() -> None:
    frame = pd.DataFrame(
        {
            "delivery_time": [20, 80, 95, 110],
            "customer_satisfaction": [4.8, 4.2, 3.0, 2.1],
            "cancellation": [0, 0, 0, 1],
        }
    )
    prepared, mapping = build_training_frame(frame)
    risk = derive_risk_label(prepared, mapping)
    assert risk.sum() >= 2


def test_population_stability_index_returns_zero_for_identical_series() -> None:
    series = pd.Series([1, 2, 3, 4, 5])
    assert population_stability_index(series, series) == 0.0
