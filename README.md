# AI Food Delivery Command Center

Production-style delivery optimization platform built around the Food Delivery Operations and Customer Analytics dataset.

## 1) Problem We Are Solving

Food delivery platforms need one system that can answer these operational questions in near real time:

1. How long will this order take to deliver?
2. Which orders are likely to be cancelled?
3. Which orders are likely to receive poor customer satisfaction?
4. Which orders are operationally risky and need proactive intervention?
5. Is model quality drifting and do we need retraining?

This repository implements a foundation that connects data engineering, analytics engineering, ML modeling, model governance, and API serving in one pipeline.

## 2) What The System Currently Does

1. Loads and normalizes tabular delivery data.
2. Infers likely target columns from flexible naming conventions.
3. Builds features including time decomposition and row-level numeric aggregates.
4. Trains task-specific models for:
	- delivery time (regression)
	- customer satisfaction (regression)
	- cancellation (classification)
	- risk (classification, derived label)
5. Computes validation/test metrics and baseline metrics for comparison.
6. Writes governance artifacts:
	- model bundle
	- artifact manifest
	- quality report
	- model card
7. Serves predictions and metadata via FastAPI.
8. Provides dbt-style analytics models for KPI rollups.

## 3) Project Performance So Far

Latest smoke-run metrics from artifacts generated in this repo:

- Test suite status: 4 passed.
- Data quality (run sample):
  - row_count: 24
  - column_count: 7
  - duplicate_rows: 0
  - issues: []

Model metrics snapshot (run sample):

1. Delivery Time
	- valid: RMSE 9.0763, MAE 7.0000, R2 -0.0108
	- test: RMSE 7.6181, MAE 6.2188, R2 -1.2593
2. Satisfaction
	- valid: RMSE 0.8245, MAE 0.6250, R2 -0.0508
	- test: RMSE 0.7872, MAE 0.6031, R2 -1.1986
3. Cancellation
	- valid: Accuracy 0.75, F1 0.00, ROC AUC 0.50
	- test: Accuracy 0.50, F1 0.00, ROC AUC 0.50
4. Risk
	- valid: Accuracy 0.75, F1 0.00, ROC AUC 0.50
	- test: Accuracy 0.50, F1 0.00, ROC AUC 0.50

Interpretation:

- The pipeline is operational end-to-end and produces reproducible artifacts.
- Current sample metrics are baseline-level and expected for tiny synthetic smoke data.
- Next performance gains depend on larger data volume, stronger features, and robust model families in healthy environments.

## 4) Quick Start

```bash
uv sync --extra dev
uv run fdops train --data data/raw/food_delivery_analytics_cleaned.csv
uv run fdops serve
```

Optional for small smoke datasets:

```bash
uv run fdops train --data data/raw/run_sample.csv --artifact artifacts/run_bundle.joblib --min-rows 1
```

## 5) Folder and File Explanations

### Root Folder

1. `pyproject.toml`
	- Defines packaging, runtime dependencies, dev dependencies, and CLI entrypoint.
2. `uv.lock`
	- Reproducible dependency lockfile for uv-based installs.
3. `README.md`
	- Project documentation (this file).
4. `.gitignore`
	- Prevents committing virtualenvs, caches, data, and artifacts.
5. `.env.example`
	- Example runtime environment variables.
6. `Dockerfile`
	- Container build recipe for API serving.
7. `docker-compose.yml`
	- Local container orchestration with mounted data/artifacts.
8. `Makefile`
	- Convenience targets for install, test, lint, and serve.

### Source Code Folder

Path: `src/food_delivery_ops/`

1. `__init__.py`
	- Package metadata and version export.
2. `__main__.py`
	- Allows `python -m food_delivery_ops` execution path.
3. `config.py`
	- Central paths and target-column candidate configuration.
4. `data.py`
	- Data normalization, target inference, feature engineering, split logic.
5. `quality.py`
	- Dataset quality profiling and validation gate checks.
6. `monitoring.py`
	- Metric functions and drift calculations with sklearn fallback handling.
7. `training.py`
	- Model bundle definition, training loop, baselines, serialization, scoring.
8. `artifacts.py`
	- Artifact manifest creation and persistence.
9. `model_card.py`
	- Human-readable model card generation.
10. `pipeline.py`
	 - End-to-end orchestration for train and drift audit.
11. `api.py`
	 - FastAPI app factory and endpoints.
12. `cli.py`
	 - Command line interface for training, prediction, and serving.

### Analytics Engineering Folder

Path: `analytics/`

1. `analytics/README.md`
	- Analytics engineering scope summary.
2. `analytics/dbt/dbt_project.yml`
	- dbt project settings and materialization defaults.
3. `analytics/dbt/models/sources.yml`
	- Raw source declaration for warehouse ingestion.
4. `analytics/dbt/models/staging/stg_delivery_orders.sql`
	- Staging pass-through model from source table.
5. `analytics/dbt/models/marts/delivery_kpis.sql`
	- KPI mart aggregations (order count, delivery time, cancellation, satisfaction).
6. `analytics/dbt/models/marts/schema.yml`
	- Data tests and metadata for mart model columns.

### Data, Artifacts, Tests, CI

1. `data/raw/`
	- Raw dataset input location.
2. `artifacts/`
	- Saved model bundles and sidecar governance files.
3. `tests/test_core.py`
	- Core transformation and monitoring unit tests.
4. `tests/test_quality.py`
	- Quality report unit test.
5. `.github/workflows/ci.yml`
	- CI workflow: install, test, lint.

## 6) Script-by-Script and Line-by-Line Walkthrough

Note: A literal sentence for every single source line would make this README unreadable and fragile. Instead, below is a complete block-level walkthrough that explains each import, declaration, function, and execution section in every script.

### `src/food_delivery_ops/config.py`

1. Imports dataclass/path utilities.
2. Computes project root from current file location.
3. Defines `ProjectPaths` dataclass for canonical directories.
4. Instantiates global `PROJECT_PATHS` used across modules.
5. Defines `TARGET_CANDIDATES` mapping for robust target detection.
6. Defines `TIME_CANDIDATES` mapping for robust time-column detection.

### `src/food_delivery_ops/data.py`

1. Normalization helpers:
	- `normalize_column_name`: snake-case style normalization.
	- `normalize_columns`: rename entire DataFrame columns.
	- `resolve_column`: pick first matching candidate.
2. Loading and mapping:
	- `load_dataset`: read CSV and normalize columns.
	- `TargetMapping`: inferred target/time column container.
	- `infer_target_mapping`: resolve delivery/cancellation/satisfaction/risk/time.
3. Label coercion:
	- `coerce_binary_target`: robust conversion of mixed binary-like values.
4. Feature engineering:
	- `add_time_features`: year/month/day/dayofweek/hour.
	- `add_row_features`: missing count, numeric mean/sum/std.
5. Derived label logic:
	- `derive_risk_label`: combines cancellation, low satisfaction, long delivery.
6. Split and feature selection:
	- `train_valid_test_split`: temporal split if timestamp exists else shuffled split.
	- `select_feature_columns`: excludes IDs, excluded fields, high-cardinality numeric IDs.
7. Training frame builder:
	- `build_training_frame`: normalize + infer mapping + add features.

### `src/food_delivery_ops/quality.py`

1. `DatasetQualityReport` dataclass defines all quality outputs.
2. `_numeric_summary` computes descriptive statistics.
3. `_categorical_summary` computes cardinality and top values.
4. `build_quality_report`:
	- normalizes input
	- infers targets
	- computes missingness and duplicates
	- generates issues list
5. `validate_quality_report` enforces policy checks (for example minimum rows).
6. `save_quality_report` writes structured JSON quality artifact.

### `src/food_delivery_ops/monitoring.py`

1. Attempts to import sklearn metrics.
2. If unavailable, falls back to NumPy-based metric implementations.
3. Utility internals:
	- `_as_arrays`
	- `_safe_divide`
	- fallback regression/classification/ROC AUC logic
4. Core monitoring functions:
	- `population_stability_index`
	- `regression_summary`
	- `classification_summary`
5. Drift structures:
	- `DriftReport` dataclass and `max_drift` property
	- `compute_drift_report` for column-wise PSI.

### `src/food_delivery_ops/training.py`

1. Imports joblib, numpy, pandas, and tries sklearn stack.
2. If sklearn unavailable, enables fallback estimator path.
3. `_make_preprocessor`:
	- numeric median imputation
	- categorical most-frequent + one-hot encoding
4. `ModelBundle` dataclass stores all metadata + models.
5. `FallbackRegressor` and `FallbackClassifier`:
	- simple mean/positive-rate estimators for degraded environments.
6. `_prepare_targets` resolves task labels and types.
7. `_estimator_for_task` selects sklearn model or fallback estimator.
8. `_baseline_predictions` creates naive benchmark predictions.
9. `train_model_bundle`:
	- builds prepared frame
	- creates train/valid/test
	- trains task models
	- computes model and baseline metrics
	- returns `ModelBundle` + metrics.
10. Serialization and inference:
	 - `save_bundle`
	 - `save_bundle_with_manifest`
	 - `load_bundle`
	 - `score_records`

### `src/food_delivery_ops/artifacts.py`

1. `build_artifact_manifest` captures reproducibility metadata.
2. `save_artifact_manifest` persists manifest JSON.

### `src/food_delivery_ops/model_card.py`

1. `build_model_card` assembles markdown governance summary.
2. `save_model_card` persists card to disk.

### `src/food_delivery_ops/pipeline.py`

1. `train_from_csv` orchestrates:
	- load data
	- quality report + quality gate
	- training
	- save quality report
	- save bundle + manifest
	- save model card
	- return summary dictionary.
2. `audit_drift` compares reference and current datasets via PSI.

### `src/food_delivery_ops/api.py`

1. Request/response schemas with pydantic.
2. `create_app` builds FastAPI app.
3. `/health` endpoint confirms service is alive.
4. `/metadata` returns artifact and metric metadata.
5. `/predict` performs runtime scoring from posted records.

### `src/food_delivery_ops/cli.py`

1. `build_parser` defines subcommands:
	- `train`
	- `predict`
	- `serve`
2. `_train` executes pipeline training path.
3. `_predict` runs batch scoring against a file.
4. `_serve` launches uvicorn app.
5. `main` routes command dispatch.

### `src/food_delivery_ops/__init__.py` and `__main__.py`

1. `__init__.py`: package-level version metadata.
2. `__main__.py`: module execution entrypoint for CLI.

### `tests/test_core.py`

1. Validates string-to-binary coercion.
2. Validates risk-label derivation behavior.
3. Validates PSI zero-value behavior for identical series.

### `tests/test_quality.py`

1. Validates basic quality report structure and outputs.

### Infra and Ops Files

1. `Dockerfile`
	- base image, env flags, copy source, install package, expose port, run uvicorn.
2. `docker-compose.yml`
	- API service build and host mounts.
3. `Makefile`
	- standard local dev targets.
4. `.github/workflows/ci.yml`
	- CI install, test, lint workflow.
5. `pyproject.toml`
	- packaging metadata and dependency definitions.

### dbt Analytics Files

1. `dbt_project.yml`
	- project identity and materialization settings.
2. `sources.yml`
	- source contract for raw delivery table.
3. `stg_delivery_orders.sql`
	- staging select from raw source.
4. `delivery_kpis.sql`
	- operational aggregate metrics.
5. `schema.yml`
	- tests for KPI outputs.

## 7) Current Limitations and Next Improvements

1. Small smoke sample metrics are not representative of production accuracy.
2. Classification tasks currently show weak recall/F1 on tiny sample data.
3. Next practical upgrades:
	- stronger feature engineering from real Kaggle/full dataset
	- gradient boosting models and tuning
	- threshold optimization for classification tasks
	- scheduled retraining + drift-trigger policies
	- richer live dashboards for ops users.
