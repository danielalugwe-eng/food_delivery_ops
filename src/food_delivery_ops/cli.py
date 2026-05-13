from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from .api import create_app
from .config import PROJECT_PATHS
from .data import load_dataset
from .pipeline import train_from_csv
from .training import load_bundle, score_records


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="fdops", description="Food Delivery Ops command line")
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train", help="Train the model bundle")
    train_parser.add_argument("--data", type=Path, required=True)
    train_parser.add_argument("--artifact", type=Path, default=PROJECT_PATHS.artifact_dir / "model_bundle.joblib")
    train_parser.add_argument("--min-rows", type=int, default=1000)

    predict_parser = subparsers.add_parser("predict", help="Score a CSV or JSONL input")
    predict_parser.add_argument("--artifact", type=Path, default=PROJECT_PATHS.artifact_dir / "model_bundle.joblib")
    predict_parser.add_argument("--data", type=Path, required=True)

    serve_parser = subparsers.add_parser("serve", help="Run the FastAPI app")
    serve_parser.add_argument("--artifact", type=Path, default=PROJECT_PATHS.artifact_dir / "model_bundle.joblib")
    serve_parser.add_argument("--host", type=str, default="0.0.0.0")
    serve_parser.add_argument("--port", type=int, default=8000)

    return parser


def _train(args: argparse.Namespace) -> int:
    result = train_from_csv(args.data, args.artifact, min_rows=args.min_rows)
    print(result)
    return 0


def _predict(args: argparse.Namespace) -> int:
    bundle = load_bundle(args.artifact)
    frame = load_dataset(args.data)
    predictions = score_records(bundle, frame.to_dict(orient="records"))
    print(pd.DataFrame(predictions).to_json(orient="records", indent=2))
    return 0


def _serve(args: argparse.Namespace) -> int:
    import uvicorn

    app = create_app(args.artifact)
    uvicorn.run(app, host=args.host, port=args.port)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "train":
        return _train(args)
    if args.command == "predict":
        return _predict(args)
    if args.command == "serve":
        return _serve(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
