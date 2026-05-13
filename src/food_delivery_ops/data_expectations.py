"""Great Expectations checkpoint for food-delivery-ops.

Run: python -m food_delivery_ops.data_expectations --csv data/raw/run_sample.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd


# ── expectation definitions ────────────────────────────────────────────────────

EXPECTATIONS: list[dict] = [
    {
        "name": "row_count_positive",
        "fn": lambda df: len(df) > 0,
        "message": "Dataset must have at least 1 row.",
    },
    {
        "name": "no_fully_null_columns",
        "fn": lambda df: all(df[c].notna().any() for c in df.columns),
        "message": "Every column must have at least one non-null value.",
    },
    {
        "name": "delivery_time_non_negative",
        "fn": lambda df: (
            df["Delivery Time (min)"].ge(0).all()
            if "Delivery Time (min)" in df.columns
            else True
        ),
        "message": "Delivery Time (min) must be >= 0.",
    },
    {
        "name": "order_quantity_positive",
        "fn": lambda df: (
            df["Order Quantity"].gt(0).all()
            if "Order Quantity" in df.columns
            else True
        ),
        "message": "Order Quantity must be > 0.",
    },
    {
        "name": "rating_in_range",
        "fn": lambda df: (
            df["Customer Rating"].between(1, 5).all()
            if "Customer Rating" in df.columns
            else True
        ),
        "message": "Customer Rating must be between 1 and 5.",
    },
]


def run_expectations(df: pd.DataFrame) -> list[dict]:
    results = []
    for exp in EXPECTATIONS:
        try:
            passed = bool(exp["fn"](df))
        except Exception as exc:
            passed = False
            exp = {**exp, "message": f"{exp['message']} (error: {exc})"}
        results.append({"name": exp["name"], "passed": passed, "message": exp["message"]})
    return results


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run data expectations on a CSV file.")
    parser.add_argument("--csv", required=True, help="Path to input CSV")
    args = parser.parse_args(argv)

    df = pd.read_csv(args.csv)
    print(f"Running expectations on {args.csv} ({len(df)} rows, {len(df.columns)} cols) …\n")

    results = run_expectations(df)
    failed = [r for r in results if not r["passed"]]

    for r in results:
        status = "✅ PASS" if r["passed"] else "❌ FAIL"
        print(f"  {status}  {r['name']}: {r['message']}")

    print(f"\n{len(results) - len(failed)}/{len(results)} expectations passed.")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
