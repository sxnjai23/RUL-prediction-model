"""
app.py
------
Streamlit Predictive Maintenance Dashboard for the NASA CMAPSS FD001 dataset.

Run with:
    $ streamlit run app.py

Requires a trained model (run train_model.py first).
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from data_utils import compute_rul, engineer_features, load_cmapss_data, preprocess

# ---------------------------------------------------------------------------
# Page configuration — must be the first Streamlit call
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Turbofan Predictive Maintenance",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"

TRAIN_FILE = DATA_DIR / "train_FD001.txt"
MODEL_PATH = MODELS_DIR / "rul_model.pkl"
SCALER_PATH = MODELS_DIR / "scaler.pkl"
FEATURE_COLS_PATH = MODELS_DIR / "feature_cols.pkl"

# ---------------------------------------------------------------------------
# Custom CSS — color-coded metric cards and subtle header styling
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    /* Metric card backgrounds for health status */
    .metric-critical { background-color: #ffe0e0; border-left: 5px solid #e53935;
                       border-radius: 8px; padding: 12px; margin: 4px 0; }
    .metric-warning  { background-color: #fff3e0; border-left: 5px solid #fb8c00;
                       border-radius: 8px; padding: 12px; margin: 4px 0; }
    .metric-good     { background-color: #e8f5e9; border-left: 5px solid #43a047;
                       border-radius: 8px; padding: 12px; margin: 4px 0; }
    /* Table styling */
    .stDataFrame { font-size: 13px; }
    /* Sidebar section separator */
    .sidebar-section { border-top: 1px solid #e0e0e0; margin-top: 12px; padding-top: 12px; }
    /* Tab header */
    .block-container { padding-top: 1.5rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Cached data & model loaders
# ---------------------------------------------------------------------------


@st.cache_data(show_spinner=False)
def load_training_data() -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Load raw training data, engineer features, and compute predictions.

    Using ``@st.cache_data`` means this expensive computation runs once per
    session and is reused on every widget interaction.

    Returns
    -------
    tuple
        - ``df``          : full enriched training DataFrame with ``RUL`` and
                            ``predicted_RUL`` columns.
        - ``df_last``     : one row per engine representing its *latest* cycle.
        - ``feature_cols``: ordered list of model feature names.
    """
    df = load_cmapss_data(TRAIN_FILE)
    df = compute_rul(df)
    df, feature_cols = engineer_features(df)

    model, scaler, saved_feature_cols = load_model_artefacts()

    X_scaled, _, _ = preprocess(df, saved_feature_cols, scaler=scaler)
    df["predicted_RUL"] = np.clip(model.predict(X_scaled), 0, 125)

    # Latest cycle per engine — used for fleet overview
    df_last = df.sort_values("time_in_cycles").groupby("unit_number").last().reset_index()

    return df, df_last, saved_feature_cols


@st.cache_resource(show_spinner=False)
def load_model_artefacts():
    """Load the trained RandomForest, scaler, and feature list from disk.

    ``@st.cache_resource`` caches Python objects (not serialisable data) across
    sessions — ideal for ML models which are expensive to deserialise.

    Returns
    -------
    tuple
        (model, scaler, feature_cols)

    Raises
    ------
    FileNotFoundError (surfaced as st.error)
        If any model artefact is missing.
    """
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    feature_cols = joblib.load(FEATURE_COLS_PATH)
    return model, scaler, feature_cols


# ---------------------------------------------------------------------------
# Health status helper
# ---------------------------------------------------------------------------

def health_status(rul: float) -> tuple[str, str]:
    """Convert a numeric RUL to a (label, colour) pair.

    Thresholds follow a traffic-light convention used in industrial maintenance:

    - **Critical** (RUL < 30)  : immediate inspection required.
    - **Warning**  (30–70)     : schedule maintenance soon.
    - **Good**     (> 70)      : normal operation.

    Returns
    -------
    tuple[str, str]
        (status_label, hex_colour)
    """
    if rul < 30:
        return "🔴 Critical", "#e53935"
    elif rul <= 70:
        return "🟠 Warning", "#fb8c00"
    else:
        return "🟢 Good", "#43a047"


def health_css_class(rul: float) -> str:
    """Return the CSS class name for the metric card background."""
    if rul < 30:
        return "metric-critical"
    elif rul <= 70:
        return "metric-warning"
    else:
        return "metric-good"


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

def render_sidebar(df_last: pd.DataFrame) -> tuple[int, int, bool]:
    """Render the sidebar controls and return user selections.

    Parameters
    ----------
    df_last : pd.DataFrame
        Latest-cycle snapshot per engine (for populating the selectbox).

    Returns
    -------
    tuple[int, int, bool]
        (selected_engine, num_cycles, run_clicked)
    """
    with st.sidebar:
        st.title("✈️ Turbofan Maintenance")
        st.markdown(
            "**Predictive Maintenance Dashboard**  \n"
            "NASA CMAPSS FD001 — Turbofan Engine Degradation"
        )

        st.markdown('<div class="sidebar-section"></div>', unsafe_allow_html=True)

        # Engine selector
        engine_ids = sorted(df_last["unit_number"].unique().tolist())
        selected_engine = st.selectbox(
            "Select Engine Unit",
            options=engine_ids,
            format_func=lambda x: f"Engine #{x:03d}",
        )

        # Cycle window slider
        num_cycles = st.slider(
            "Recent cycles to display",
            min_value=10,
            max_value=50,
            value=30,
            step=5,
        )

        run_clicked = st.button("🔍 Run Prediction", use_container_width=True)

        st.markdown('<div class="sidebar-section"></div>', unsafe_allow_html=True)

        # CSV upload section
        st.markdown("### 📂 Batch Prediction")
        st.markdown(
            "Upload a CSV with the same columns as `train_FD001.txt` "
            "(no header, 26 columns) to predict RUL for new data."
        )

        st.markdown('<div class="sidebar-section"></div>', unsafe_allow_html=True)

        st.info(
            "**How to use this app**\n\n"
            "1. Select an engine from the dropdown above.\n"
            "2. Adjust the cycle window slider.\n"
            "3. Click **Run Prediction** to refresh.\n"
            "4. Use the **Upload & Predict** tab for batch CSV predictions.\n\n"
            "🔴 Critical: RUL < 30  \n"
            "🟠 Warning: 30 ≤ RUL ≤ 70  \n"
            "🟢 Good: RUL > 70"
        )

    return selected_engine, num_cycles, run_clicked


# ---------------------------------------------------------------------------
# Tab 1 – Engine Overview
# ---------------------------------------------------------------------------

def render_engine_overview(
    df: pd.DataFrame,
    df_last: pd.DataFrame,
    selected_engine: int,
    num_cycles: int,
) -> None:
    """Render the Engine Overview tab for the selected engine."""
    engine_df = df[df["unit_number"] == selected_engine].copy()
    engine_last = df_last[df_last["unit_number"] == selected_engine].iloc[0]

    current_cycle = int(engine_last["time_in_cycles"])
    predicted_rul = float(engine_last["predicted_RUL"])
    status_label, status_color = health_status(predicted_rul)
    css_cls = health_css_class(predicted_rul)

    # --- Metric cards ---
    st.subheader(f"Engine #{selected_engine:03d} — Status Overview")
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown(
            f'<div class="{css_cls}">'
            f'<b>Current Cycle</b><br><span style="font-size:2rem">{current_cycle}</span></div>',
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown(
            f'<div class="{css_cls}">'
            f'<b>Predicted RUL</b><br><span style="font-size:2rem">{predicted_rul:.1f} cycles</span></div>',
            unsafe_allow_html=True,
        )
    with col3:
        st.markdown(
            f'<div class="{css_cls}">'
            f'<b>Health Status</b><br><span style="font-size:1.6rem">{status_label}</span></div>',
            unsafe_allow_html=True,
        )

    st.markdown("---")

    # --- Actual vs Predicted RUL over full engine life ---
    st.subheader("Actual vs Predicted RUL")
    fig_rul = go.Figure()
    fig_rul.add_trace(go.Scatter(
        x=engine_df["time_in_cycles"],
        y=engine_df["RUL"],
        name="Actual RUL",
        line=dict(color="#1e88e5", width=2),
    ))
    fig_rul.add_trace(go.Scatter(
        x=engine_df["time_in_cycles"],
        y=engine_df["predicted_RUL"],
        name="Predicted RUL",
        line=dict(color="#e53935", width=2, dash="dash"),
    ))
    # Danger zone shading
    fig_rul.add_hrect(y0=0, y1=30, fillcolor="#ffebee", opacity=0.4, line_width=0,
                      annotation_text="Critical Zone", annotation_position="top left")
    fig_rul.add_hrect(y0=30, y1=70, fillcolor="#fff8e1", opacity=0.3, line_width=0)
    fig_rul.update_layout(
        xaxis_title="Time in Cycles",
        yaxis_title="Remaining Useful Life (cycles)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        height=380,
        margin=dict(l=40, r=20, t=30, b=40),
    )
    st.plotly_chart(fig_rul, use_container_width=True)

    # --- Sensor degradation (recent window) ---
    recent_df = engine_df.tail(num_cycles)
    st.subheader(f"Sensor Degradation — Last {num_cycles} Cycles")

    col_s1, col_s2 = st.columns(2)

    # Sensor 4 — typically shows a clear monotonic degradation trend in FD001
    with col_s1:
        fig_s4 = px.line(
            recent_df, x="time_in_cycles", y="sensor_4",
            title="Sensor 4 (High Pressure Turbine Outlet Temperature)",
            labels={"time_in_cycles": "Cycle", "sensor_4": "Reading"},
            color_discrete_sequence=["#7e57c2"],
        )
        fig_s4.update_layout(height=280, margin=dict(l=30, r=10, t=40, b=30))
        st.plotly_chart(fig_s4, use_container_width=True)

    # Sensor 11 — bypass ratio indicator
    with col_s2:
        fig_s11 = px.line(
            recent_df, x="time_in_cycles", y="sensor_11",
            title="Sensor 11 (Bypass Ratio)",
            labels={"time_in_cycles": "Cycle", "sensor_11": "Reading"},
            color_discrete_sequence=["#26a69a"],
        )
        fig_s11.update_layout(height=280, margin=dict(l=30, r=10, t=40, b=30))
        st.plotly_chart(fig_s11, use_container_width=True)


# ---------------------------------------------------------------------------
# Tab 2 – Fleet Overview
# ---------------------------------------------------------------------------

def render_fleet_overview(df_last: pd.DataFrame) -> None:
    """Render the Fleet Overview tab showing the most critical engines."""

    # Assign health labels for colouring
    df_fleet = df_last[["unit_number", "time_in_cycles", "predicted_RUL"]].copy()
    df_fleet.rename(columns={
        "unit_number": "Engine ID",
        "time_in_cycles": "Current Cycle",
        "predicted_RUL": "Predicted RUL",
    }, inplace=True)
    df_fleet["Predicted RUL"] = df_fleet["Predicted RUL"].round(1)
    df_fleet["Health Status"] = df_fleet["Predicted RUL"].apply(
        lambda r: health_status(r)[0]
    )
    df_fleet["_color"] = df_fleet["Predicted RUL"].apply(
        lambda r: health_status(r)[1]
    )

    # --- Top 10 most critical engines ---
    st.subheader("Top 10 Most Critical Engines (Lowest Predicted RUL)")
    top10 = df_fleet.nsmallest(10, "Predicted RUL")

    fig_bar = go.Figure(go.Bar(
        x=top10["Engine ID"].astype(str),
        y=top10["Predicted RUL"],
        marker_color=top10["_color"],
        text=top10["Predicted RUL"].apply(lambda v: f"{v:.1f}"),
        textposition="outside",
    ))
    fig_bar.update_layout(
        xaxis_title="Engine ID",
        yaxis_title="Predicted RUL (cycles)",
        height=380,
        margin=dict(l=40, r=20, t=20, b=40),
        showlegend=False,
    )
    # Add threshold lines for visual reference
    fig_bar.add_hline(y=30, line_dash="dash", line_color="#e53935",
                      annotation_text="Critical threshold (30)")
    fig_bar.add_hline(y=70, line_dash="dash", line_color="#fb8c00",
                      annotation_text="Warning threshold (70)")
    st.plotly_chart(fig_bar, use_container_width=True)

    # --- Fleet summary metrics ---
    st.markdown("---")
    n_critical = (df_fleet["Predicted RUL"] < 30).sum()
    n_warning = ((df_fleet["Predicted RUL"] >= 30) & (df_fleet["Predicted RUL"] <= 70)).sum()
    n_good = (df_fleet["Predicted RUL"] > 70).sum()

    c1, c2, c3 = st.columns(3)
    c1.metric("🔴 Critical", f"{n_critical} engines")
    c2.metric("🟠 Warning", f"{n_warning} engines")
    c3.metric("🟢 Good", f"{n_good} engines")

    st.markdown("---")

    # --- Full fleet table ---
    st.subheader("All Engines — Fleet Health Table")
    display_df = df_fleet[["Engine ID", "Current Cycle", "Predicted RUL", "Health Status"]].copy()
    display_df = display_df.sort_values("Predicted RUL")
    st.dataframe(
        display_df,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Predicted RUL": st.column_config.NumberColumn(format="%.1f"),
        },
    )


# ---------------------------------------------------------------------------
# Tab 3 – Model Performance
# ---------------------------------------------------------------------------

def render_model_performance(df: pd.DataFrame, feature_cols: list[str]) -> None:
    """Render model performance metrics, scatter plot, and feature importances."""
    model, scaler, _ = load_model_artefacts()

    # Compute RMSE on training data (the app doesn't re-run test evaluation —
    # the values are displayed directly from the training script's output).
    from sklearn.metrics import mean_squared_error

    X_all, y_all, _ = preprocess(df, feature_cols, scaler=scaler)
    y_pred_all = np.clip(model.predict(X_all), 0, 125)
    train_rmse = float(np.sqrt(mean_squared_error(y_all, y_pred_all)))

    # --- RMSE metrics ---
    st.subheader("Model Performance Metrics")
    st.caption(
        "Train RMSE is computed on the full training set here. "
        "Test RMSE was computed during `train_model.py` on the NASA test split."
    )
    mc1, mc2, mc3 = st.columns(3)
    mc1.metric("Train RMSE", f"{train_rmse:.2f} cycles")
    mc2.metric("Estimators", "150 trees")
    mc3.metric("Max Depth", "15 levels")

    st.markdown("---")

    # --- Actual vs Predicted scatter ---
    st.subheader("Actual vs Predicted RUL (Training Set Sample)")

    # Randomly sample 3000 points to keep the scatter readable
    sample = df.sample(min(3000, len(df)), random_state=0)
    X_s, y_s, _ = preprocess(sample, feature_cols, scaler=scaler)
    y_s_pred = np.clip(model.predict(X_s), 0, 125)

    scatter_df = pd.DataFrame({"Actual RUL": y_s.values, "Predicted RUL": y_s_pred})
    fig_scatter = px.scatter(
        scatter_df,
        x="Actual RUL",
        y="Predicted RUL",
        opacity=0.4,
        color_discrete_sequence=["#1e88e5"],
        title="Actual vs Predicted RUL",
    )
    # Perfect-prediction reference line (y = x)
    fig_scatter.add_trace(go.Scatter(
        x=[0, 125], y=[0, 125],
        mode="lines",
        line=dict(color="#e53935", dash="dash", width=2),
        name="Perfect Prediction",
    ))
    fig_scatter.update_layout(height=400, margin=dict(l=40, r=20, t=40, b=40))
    st.plotly_chart(fig_scatter, use_container_width=True)

    st.markdown("---")

    # --- Feature importance ---
    st.subheader("Top 15 Feature Importances")
    importances = model.feature_importances_
    feat_imp = (
        pd.DataFrame({"Feature": feature_cols, "Importance": importances})
        .sort_values("Importance", ascending=False)
        .head(15)
    )

    fig_imp = px.bar(
        feat_imp,
        x="Importance",
        y="Feature",
        orientation="h",
        color="Importance",
        color_continuous_scale="Blues",
        title="Feature Importance (Mean Decrease in Impurity)",
    )
    fig_imp.update_layout(
        height=450,
        margin=dict(l=20, r=20, t=40, b=30),
        yaxis=dict(autorange="reversed"),
        coloraxis_showscale=False,
    )
    st.plotly_chart(fig_imp, use_container_width=True)


# ---------------------------------------------------------------------------
# Tab 4 – Upload & Predict
# ---------------------------------------------------------------------------

def render_upload_predict() -> None:
    """Render the CSV upload interface for batch predictions."""
    st.subheader("Batch Prediction from CSV Upload")
    st.markdown(
        "Upload a CSV file in the **same format as `train_FD001.txt`** "
        "(whitespace-separated, no header, 26 columns).  \n"
        "The app will engineer features, run the model, and return predicted RUL "
        "for every row."
    )

    uploaded_file = st.file_uploader(
        "Choose a CSV / TXT file",
        type=["csv", "txt"],
        help="Must match the CMAPSS column format: unit_number, time_in_cycles, 3 op settings, 21 sensors",
    )

    if uploaded_file is None:
        st.info("Awaiting file upload…")
        return

    with st.spinner("Processing uploaded file…"):
        try:
            # Read file — support both whitespace-separated and comma-separated
            try:
                df_upload = pd.read_csv(uploaded_file, sep=r"\s+", header=None, engine="python")
            except Exception:
                uploaded_file.seek(0)
                df_upload = pd.read_csv(uploaded_file, header=None)

            df_upload.dropna(axis=1, how="all", inplace=True)

            from data_utils import COLUMN_NAMES
            df_upload.columns = COLUMN_NAMES[: len(df_upload.columns)]
            df_upload["unit_number"] = df_upload["unit_number"].astype(int)
            df_upload["time_in_cycles"] = df_upload["time_in_cycles"].astype(int)

            # Feature engineering — same pipeline as training
            df_upload, _ = engineer_features(df_upload)

            model, scaler, feature_cols = load_model_artefacts()
            X_up, _, _ = preprocess(df_upload, feature_cols, scaler=scaler)
            df_upload["predicted_RUL"] = np.clip(model.predict(X_up), 0, 125).round(1)
            df_upload["health_status"] = df_upload["predicted_RUL"].apply(
                lambda r: health_status(r)[0]
            )

        except Exception as exc:
            st.error(f"Failed to process file: {exc}")
            return

    # --- Summary cards ---
    st.markdown("### Prediction Summary")
    df_last_up = (
        df_upload.sort_values("time_in_cycles")
        .groupby("unit_number")
        .last()
        .reset_index()
    )
    n_crit = (df_last_up["predicted_RUL"] < 30).sum()
    n_warn = ((df_last_up["predicted_RUL"] >= 30) & (df_last_up["predicted_RUL"] <= 70)).sum()
    n_good = (df_last_up["predicted_RUL"] > 70).sum()

    s1, s2, s3 = st.columns(3)
    s1.metric("🔴 Critical Engines", n_crit)
    s2.metric("🟠 Warning Engines", n_warn)
    s3.metric("🟢 Good Engines", n_good)

    st.markdown("---")

    # --- Predictions table (latest cycle per engine) ---
    st.subheader("Latest-Cycle Predictions per Engine")
    out_df = df_last_up[["unit_number", "time_in_cycles", "predicted_RUL", "health_status"]].copy()
    out_df.rename(columns={
        "unit_number": "Engine ID",
        "time_in_cycles": "Current Cycle",
        "predicted_RUL": "Predicted RUL",
        "health_status": "Health Status",
    }, inplace=True)
    out_df = out_df.sort_values("Predicted RUL")
    st.dataframe(out_df, use_container_width=True, hide_index=True)

    # --- Download ---
    csv_bytes = out_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="📥 Download Predictions as CSV",
        data=csv_bytes,
        file_name="rul_predictions.csv",
        mime="text/csv",
    )

    # --- RUL distribution chart ---
    st.subheader("Predicted RUL Distribution")
    fig_hist = px.histogram(
        out_df, x="Predicted RUL", nbins=20,
        color_discrete_sequence=["#1e88e5"],
        labels={"Predicted RUL": "Predicted RUL (cycles)"},
    )
    fig_hist.add_vline(x=30, line_dash="dash", line_color="#e53935",
                       annotation_text="Critical (30)")
    fig_hist.add_vline(x=70, line_dash="dash", line_color="#fb8c00",
                       annotation_text="Warning (70)")
    fig_hist.update_layout(height=300, margin=dict(l=30, r=20, t=20, b=30))
    st.plotly_chart(fig_hist, use_container_width=True)


# ---------------------------------------------------------------------------
# Main app entry point
# ---------------------------------------------------------------------------


def main() -> None:
    """Orchestrate the full Streamlit app."""

    # --- Check that model artefacts exist before doing anything else ---
    for path, label in [
        (MODEL_PATH, "rul_model.pkl"),
        (SCALER_PATH, "scaler.pkl"),
        (FEATURE_COLS_PATH, "feature_cols.pkl"),
    ]:
        if not path.exists():
            st.error(
                f"⚠️ **Model artefact not found:** `{label}`  \n\n"
                "Please run the training script first:  \n"
                "```bash\npython train_model.py\n```"
            )
            st.stop()

    # --- Load data ---
    with st.spinner("Loading data and model…"):
        df, df_last, feature_cols = load_training_data()

    # --- Sidebar ---
    selected_engine, num_cycles, run_clicked = render_sidebar(df_last)

    # --- Page header ---
    st.title("✈️ Turbofan Engine Predictive Maintenance")
    st.markdown(
        "Real-time RUL prediction for NASA CMAPSS FD001 turbofan engines using "
        "a **RandomForestRegressor** trained on lag and rolling sensor features."
    )

    # --- 4 main tabs ---
    tab1, tab2, tab3, tab4 = st.tabs([
        "🔍 Engine Overview",
        "🚀 Fleet Overview",
        "📊 Model Performance",
        "📂 Upload & Predict",
    ])

    with tab1:
        with st.spinner("Computing engine analysis…"):
            render_engine_overview(df, df_last, selected_engine, num_cycles)

    with tab2:
        with st.spinner("Aggregating fleet data…"):
            render_fleet_overview(df_last)

    with tab3:
        with st.spinner("Computing model metrics…"):
            render_model_performance(df, feature_cols)

    with tab4:
        render_upload_predict()


if __name__ == "__main__":
    main()