"""Automated retraining trigger.

Compares drift report against thresholds; triggers retraining if drift
exceeds configured limits.

Usage
-----
python -m food_delivery_ops.retrain_trigger \
    --bundle artifacts/run_bundle.joblib \
    --reference data/raw/run_sample.csv \
    --current data/raw/current.csv \
    --out artifacts/retrained.joblib
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Drift-triggered retraining.")
    parser.add_argument("--bundle", required=True)
    parser.add_argument("--reference", required=True)
    parser.add_argument("--current", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--psi-threshold", type=float, default=0.2)
    parser.add_argument("--min-rows", type=int, default=10)
    args = parser.parse_args(argv)

    from food_delivery_ops.pipeline import audit_drift, train_from_csv  # noqa: PLC0415

    print(f"[retrain_trigger] Auditing drift ({args.reference} → {args.current}) …")
    report = audit_drift(args.bundle, args.reference, args.current)
    print(f"  max_drift={report['max_drift']:.4f}  threshold={args.psi_threshold}")

    if report["max_drift"] >= args.psi_threshold:
        print(f"[retrain_trigger] Drift {report['max_drift']:.4f} >= {args.psi_threshold}: triggering retraining …")
        result = train_from_csv(args.current, args.out, min_rows=args.min_rows)
        print(f"[retrain_trigger] Retrained → {result['artifact_path']}")
        print(json.dumps({k: str(v) for k, v in result.items() if k != "metrics"}, indent=2))
    else:
        print("[retrain_trigger] Drift within threshold; no retraining needed.")
        sys.exit(0)


if __name__ == "__main__":
    main()
