"""Food Delivery Ops — Streamlit Command Center."""
from __future__ import annotations

import io
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

# ── page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Food Delivery Command Center",
    page_icon="🍕",
    layout="wide",
    initial_sidebar_state="expanded",
)

ARTIFACTS_DIR = Path(__file__).parent / "artifacts"
DEFAULT_BUNDLE = ARTIFACTS_DIR / "run_bundle.joblib"
DATA_DIR = Path(__file__).parent / "data" / "raw"

# ── helpers ────────────────────────────────────────────────────────────────────

@st.cache_resource(show_spinner="Loading model bundle…")
def _load_bundle(path: str):
    from food_delivery_ops.training import load_bundle
    return load_bundle(path)


def _load_quality(path: Path):
    qpath = Path(str(path).replace(".joblib", ".quality.json"))
    if qpath.exists():
        return json.loads(qpath.read_text())
    return None


def _load_manifest(path: Path):
    mpath = Path(str(path).replace(".joblib", ".json"))
    if mpath.exists():
        return json.loads(mpath.read_text())
    return None


def _score(bundle, df: pd.DataFrame) -> pd.DataFrame:
    from food_delivery_ops.training import score_records
    preds = score_records(bundle, df)
    out = df.copy()
    for k, v in preds.items():
        out[k] = v
    return out


def _train_on_upload(csv_bytes: bytes, artifact_name: str) -> dict:
    from food_delivery_ops.pipeline import train_from_csv
    with tempfile.TemporaryDirectory() as tmp:
        data_path = Path(tmp) / "upload.csv"
        data_path.write_bytes(csv_bytes)
        artifact_path = ARTIFACTS_DIR / artifact_name
        ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
        result = train_from_csv(data_path, artifact_path, min_rows=10)
    return result


# ── sidebar ────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.title("🍕 Food Delivery Ops")
    st.caption("AI-powered delivery optimization platform")
    st.divider()

    # bundle selector
    bundle_files = sorted(ARTIFACTS_DIR.glob("*.joblib")) if ARTIFACTS_DIR.exists() else []
    bundle_options = [str(b) for b in bundle_files]
    if bundle_options:
        selected_bundle = st.selectbox(
            "Model bundle",
            bundle_options,
            index=0,
            format_func=lambda p: Path(p).stem,
        )
    else:
        selected_bundle = None
        st.warning("No bundles found in artifacts/. Train a model first.")

    st.divider()
    page = st.radio(
        "Navigation",
        ["📊 Dashboard", "🔮 Batch Predict", "🏋️ Train New Model", "📋 Model Card", "🔍 Data Quality"],
    )

# ── load bundle ────────────────────────────────────────────────────────────────

bundle = None
if selected_bundle:
    try:
        bundle = _load_bundle(selected_bundle)
    except Exception as exc:
        st.error(f"Could not load bundle: {exc}")

# ══════════════════════════════════════════════════════════════════════════════
# PAGE: Dashboard
# ══════════════════════════════════════════════════════════════════════════════
if page == "📊 Dashboard":
    st.title("📊 Operations Dashboard")

    if bundle is None:
        st.info("Load a model bundle from the sidebar to see metrics.")
        st.stop()

    manifest = _load_manifest(Path(selected_bundle))

    # ── KPI cards ──────────────────────────────────────────────────────────────
    tasks = list(bundle.metrics.keys())
    cols = st.columns(len(tasks))
    for col, task in zip(cols, tasks):
        m = bundle.metrics[task]
        with col:
            primary_key = next(iter(m), None)
            if primary_key:
                col.metric(
                    label=task.replace("_", " ").title(),
                    value=f"{m[primary_key]:.4f}",
                    help=primary_key,
                )

    st.divider()

    # ── model details ──────────────────────────────────────────────────────────
    col_l, col_r = st.columns(2)

    with col_l:
        st.subheader("Tasks & Model Types")
        rows = []
        for task, mtype in bundle.model_types.items():
            m = bundle.metrics.get(task, {})
            metric_str = ", ".join(f"{k}: {v:.4f}" for k, v in m.items())
            rows.append({"Task": task, "Type": mtype, "Metrics": metric_str})
        st.dataframe(pd.DataFrame(rows), use_container_width=True)

    with col_r:
        st.subheader("Feature Columns")
        st.write(", ".join(bundle.feature_columns))
        st.subheader("Target Columns")
        st.json(bundle.target_columns)

    if manifest:
        st.subheader("Artifact Manifest")
        st.json(manifest)

# ══════════════════════════════════════════════════════════════════════════════
# PAGE: Batch Predict
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🔮 Batch Predict":
    st.title("🔮 Batch Predictions")

    if bundle is None:
        st.info("Load a model bundle from the sidebar.")
        st.stop()

    st.markdown(
        "Upload a CSV file (same schema as training data) and get predictions for all tasks: "
        "**delivery time**, **customer satisfaction**, **cancellation probability**, and **risk score**."
    )

    # sample download
    sample_files = list(DATA_DIR.glob("*.csv")) if DATA_DIR.exists() else []
    if sample_files:
        sample_bytes = sample_files[0].read_bytes()
        st.download_button("⬇ Download sample CSV", sample_bytes, file_name="sample_input.csv", mime="text/csv")

    uploaded = st.file_uploader("Upload CSV for scoring", type=["csv"])

    if uploaded:
        df = pd.read_csv(uploaded)
        st.write(f"**Rows:** {len(df)} | **Columns:** {len(df.columns)}")
        with st.expander("Preview input data"):
            st.dataframe(df.head(20), use_container_width=True)

        if st.button("▶ Run Predictions", type="primary"):
            with st.spinner("Scoring…"):
                try:
                    result_df = _score(bundle, df)
                    pred_cols = [c for c in result_df.columns if c not in df.columns]
                    st.success(f"Predictions generated for {len(result_df)} rows")

                    st.subheader("Prediction Columns")
                    st.dataframe(result_df[pred_cols].describe(), use_container_width=True)

                    st.subheader("Full Results")
                    st.dataframe(result_df, use_container_width=True)

                    # download
                    buf = io.StringIO()
                    result_df.to_csv(buf, index=False)
                    st.download_button(
                        "⬇ Download predictions CSV",
                        buf.getvalue().encode(),
                        file_name="predictions.csv",
                        mime="text/csv",
                    )

                    # histograms for numeric predictions
                    numeric_preds = [c for c in pred_cols if pd.api.types.is_numeric_dtype(result_df[c])]
                    if numeric_preds:
                        st.subheader("Prediction Distributions")
                        hist_cols = st.columns(min(len(numeric_preds), 3))
                        for i, col_name in enumerate(numeric_preds):
                            with hist_cols[i % 3]:
                                st.bar_chart(
                                    result_df[col_name]
                                    .value_counts(bins=10, sort=False)
                                    .rename_axis("bin")
                                    .reset_index()
                                    .rename(columns={col_name: "count"}),
                                    x="bin",
                                    y="count",
                                )

                except Exception as exc:
                    st.error(f"Scoring failed: {exc}")

# ══════════════════════════════════════════════════════════════════════════════
# PAGE: Train New Model
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🏋️ Train New Model":
    st.title("🏋️ Train New Model")
    st.markdown(
        "Upload a labelled CSV and retrain the full model bundle. "
        "The trained bundle will be saved to `artifacts/` and immediately available in the sidebar."
    )

    uploaded_train = st.file_uploader("Upload training CSV", type=["csv"], key="train_upload")
    artifact_name = st.text_input("Bundle name (without extension)", value="ui_bundle")
    min_rows = st.number_input("Minimum rows gate", min_value=1, value=10, step=1)

    if uploaded_train and st.button("🚀 Start Training", type="primary"):
        csv_bytes = uploaded_train.read()
        preview = pd.read_csv(io.BytesIO(csv_bytes))
        st.write(f"Training on **{len(preview)} rows**, **{len(preview.columns)} columns**")

        progress = st.progress(0, text="Starting pipeline…")
        with st.spinner("Training in progress — this may take a minute…"):
            try:
                progress.progress(20, text="Quality check…")
                result = _train_on_upload(csv_bytes, f"{artifact_name}.joblib")
                progress.progress(100, text="Done!")

                st.success("✅ Training complete!")
                st.json({k: str(v) for k, v in result.items() if k != "metrics"})

                st.subheader("Model Metrics")
                metrics_rows = []
                for task, m in result.get("metrics", {}).items():
                    for metric_name, value in m.items():
                        metrics_rows.append({"task": task, "metric": metric_name, "value": round(value, 5)})
                if metrics_rows:
                    st.dataframe(pd.DataFrame(metrics_rows), use_container_width=True)

                st.info("Reload the page or select the new bundle from the sidebar.")
            except Exception as exc:
                st.error(f"Training failed: {exc}")
                progress.empty()

# ══════════════════════════════════════════════════════════════════════════════
# PAGE: Model Card
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📋 Model Card":
    st.title("📋 Model Card")

    if selected_bundle is None:
        st.info("No bundles found.")
        st.stop()

    md_path = Path(selected_bundle).with_suffix(".md")
    if md_path.exists():
        st.markdown(md_path.read_text())
    else:
        st.warning("No model card found for this bundle.")

    if bundle:
        with st.expander("Raw label definitions"):
            st.json(bundle.label_definitions)

# ══════════════════════════════════════════════════════════════════════════════
# PAGE: Data Quality
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🔍 Data Quality":
    st.title("🔍 Data Quality Report")

    if selected_bundle is None:
        st.info("No bundles found.")
        st.stop()

    quality = _load_quality(Path(selected_bundle))
    if quality is None:
        st.warning("No quality report found for this bundle.")
        st.stop()

    # top-level stats
    col1, col2, col3 = st.columns(3)
    col1.metric("Row Count", quality.get("row_count", "N/A"))
    col2.metric("Column Count", quality.get("column_count", "N/A"))
    col3.metric("Duplicate Rows", quality.get("duplicate_row_count", "N/A"))

    st.divider()

    # column-level report
    col_stats = quality.get("column_stats", {})
    if col_stats:
        rows = []
        for col_name, stats in col_stats.items():
            rows.append(
                {
                    "Column": col_name,
                    "dtype": stats.get("dtype", ""),
                    "missing %": f"{stats.get('missing_share', 0)*100:.1f}",
                    "unique": stats.get("unique_count", ""),
                    "mean": f"{stats['mean']:.3f}" if stats.get("mean") is not None else "",
                    "std": f"{stats['std']:.3f}" if stats.get("std") is not None else "",
                    "min": stats.get("min", ""),
                    "max": stats.get("max", ""),
                }
            )
        st.subheader("Column Statistics")
        st.dataframe(pd.DataFrame(rows), use_container_width=True)

    # raw JSON
    with st.expander("Raw quality JSON"):
        st.json(quality)
