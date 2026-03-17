"""
Streamlit dashboard for solar-forecast-ng.

Interactive exploration of solar PV forecasts across Nigerian cities.
Compares XGBoost vs PyTorch LSTM models with live visualisations.

Run with: streamlit run dashboard/app.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import streamlit as st
import joblib

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.fetch_nasa_power import CITIES

# --------------------------------------------------------------------------- #
# Page config
# --------------------------------------------------------------------------- #

st.set_page_config(
    page_title="solar-forecast-ng",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #

DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_DIR = PROJECT_ROOT / "models"
FIGURES_DIR = PROJECT_ROOT / "figures"


# --------------------------------------------------------------------------- #
# Data loading (cached)
# --------------------------------------------------------------------------- #

@st.cache_data
def load_city_data(city: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load train and test data for a city."""
    city_dir = DATA_DIR / city
    train = pd.read_csv(city_dir / "train.csv", index_col="datetime", parse_dates=True)
    test = pd.read_csv(city_dir / "test.csv", index_col="datetime", parse_dates=True)
    return train, test


@st.cache_resource
def load_xgboost_model(city: str):
    """Load trained XGBoost model."""
    path = MODEL_DIR / "xgboost" / f"{city}_xgb.joblib"
    if path.exists():
        return joblib.load(path)
    return None


def get_available_cities() -> list[str]:
    """List cities that have processed data."""
    if not DATA_DIR.exists():
        return []
    return [d.name for d in DATA_DIR.iterdir() if d.is_dir() and (d / "train.csv").exists()]


def get_xgb_predictions(model, df: pd.DataFrame, feature_cols: list[str]) -> np.ndarray:
    """Generate XGBoost predictions for a DataFrame."""
    available = [c for c in feature_cols if c in df.columns]
    X = df[available].values
    preds = model.predict(X)
    return np.clip(preds, 0, None)


# --------------------------------------------------------------------------- #
# Feature columns (must match training)
# --------------------------------------------------------------------------- #

FEATURE_COLS = [
    "ghi_kwh_m2", "dhi_kwh_m2", "ghi_clearsky_kwh_m2", "temp_c",
    "humidity_pct", "wind_speed_ms", "surface_pressure_kpa",
    "solar_zenith", "solar_elevation", "air_mass",
    "clearness_index", "hour_sin", "hour_cos", "doy_sin", "doy_cos",
    "ghi_rolling_3h", "ghi_rolling_6h", "temp_rolling_3h",
    "ghi_lag_1h", "ghi_lag_2h", "ghi_lag_3h", "temp_lag_1h",
    "ghi_change_1h", "temp_change_1h", "ghi_daily_cumsum",
]

TARGET_COL = "pv_baseline_kw"


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #

st.sidebar.title("⚡ solar-forecast-ng")
st.sidebar.markdown("ML-powered solar PV forecaster for Nigerian cities")
st.sidebar.markdown("---")

available_cities = get_available_cities()

if not available_cities:
    st.error(
        "No processed data found. Run the data pipeline first:\n\n"
        "```bash\n"
        "python -m src.data.fetch_nasa_power\n"
        "python -m src.data.preprocess\n"
        "```"
    )
    st.stop()

# City selection
city = st.sidebar.selectbox(
    "Select city",
    available_cities,
    format_func=lambda x: f"{x.replace('_', ' ').title()} ({CITIES.get(x, {}).get('zone', 'unknown')})",
)

st.sidebar.markdown("---")

# Date range filter
st.sidebar.markdown("**Date range (test period)**")
view_days = st.sidebar.slider("Days to display", min_value=1, max_value=60, value=7)

st.sidebar.markdown("---")
st.sidebar.markdown(
    "**About**\n\n"
    "Compares XGBoost vs LSTM forecasting models "
    "trained on NASA POWER satellite weather data.\n\n"
    "Built by [Fidelis Ekene](https://github.com/kenfidelis)"
)


# --------------------------------------------------------------------------- #
# Load data and model
# --------------------------------------------------------------------------- #

train_df, test_df = load_city_data(city)
xgb_model = load_xgboost_model(city)


# --------------------------------------------------------------------------- #
# Main content
# --------------------------------------------------------------------------- #

st.title(f"Solar PV Forecast — {city.replace('_', ' ').title()}")

city_info = CITIES.get(city, {})
col1, col2, col3, col4 = st.columns(4)
col1.metric("Climate zone", city_info.get("zone", "—").replace("_", " ").title())
col2.metric("Latitude", f"{city_info.get('lat', 0):.2f}°N")
col3.metric("Longitude", f"{city_info.get('lon', 0):.2f}°E")
col4.metric("Training samples", f"{len(train_df):,}")

st.markdown("---")

# --------------------------------------------------------------------------- #
# Tab layout
# --------------------------------------------------------------------------- #

tab_forecast, tab_eda, tab_features, tab_model = st.tabs([
    "📈 Forecast", "🔍 Exploratory analysis", "⚙️ Feature importance", "🧪 Model metrics"
])


# =========================================================================== #
# TAB 1: Forecast
# =========================================================================== #

with tab_forecast:
    st.subheader("Forecast vs actual")

    if xgb_model is not None and TARGET_COL in test_df.columns:
        # Generate predictions
        y_actual = test_df[TARGET_COL].values
        y_pred = get_xgb_predictions(xgb_model, test_df, FEATURE_COLS)

        # Limit to selected days
        n_hours = view_days * 24
        plot_idx = test_df.index[:n_hours]
        y_act_plot = y_actual[:n_hours]
        y_pred_plot = y_pred[:n_hours]

        # Time series comparison
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=plot_idx, y=y_act_plot,
            name="Actual (pvlib baseline)",
            line=dict(color="#333333", width=1.5),
            opacity=0.8,
        ))
        fig.add_trace(go.Scatter(
            x=plot_idx, y=y_pred_plot,
            name="XGBoost prediction",
            line=dict(color="#2E86AB", width=1.2),
            opacity=0.7,
        ))

        # Add pvlib baseline if different from target
        if "pv_baseline_kw" in test_df.columns and TARGET_COL != "pv_baseline_kw":
            baseline = test_df["pv_baseline_kw"].values[:n_hours]
            fig.add_trace(go.Scatter(
                x=plot_idx, y=baseline,
                name="pvlib physics baseline",
                line=dict(color="#999999", width=0.8, dash="dash"),
                opacity=0.5,
            ))

        fig.update_layout(
            xaxis_title="Date",
            yaxis_title="PV Output (kW)",
            height=420,
            margin=dict(l=40, r=20, t=30, b=40),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
            hovermode="x unified",
        )
        st.plotly_chart(fig, use_container_width=True)

        # Error distribution
        st.subheader("Prediction error distribution")

        errors = y_pred_plot - y_act_plot
        col_a, col_b = st.columns(2)

        with col_a:
            fig_hist = go.Figure()
            fig_hist.add_trace(go.Histogram(
                x=errors,
                nbinsx=50,
                marker_color="#2E86AB",
                opacity=0.7,
                name="Error (predicted − actual)",
            ))
            fig_hist.update_layout(
                xaxis_title="Error (kW)",
                yaxis_title="Count",
                height=300,
                margin=dict(l=40, r=20, t=20, b=40),
            )
            st.plotly_chart(fig_hist, use_container_width=True)

        with col_b:
            # Scatter: actual vs predicted
            fig_scatter = go.Figure()
            fig_scatter.add_trace(go.Scattergl(
                x=y_act_plot, y=y_pred_plot,
                mode="markers",
                marker=dict(size=3, color="#2E86AB", opacity=0.3),
                name="Predictions",
            ))
            max_val = max(y_act_plot.max(), y_pred_plot.max(), 0.1)
            fig_scatter.add_trace(go.Scatter(
                x=[0, max_val], y=[0, max_val],
                mode="lines",
                line=dict(color="#999", dash="dash", width=1),
                name="Perfect prediction",
            ))
            fig_scatter.update_layout(
                xaxis_title="Actual (kW)",
                yaxis_title="Predicted (kW)",
                height=300,
                margin=dict(l=40, r=20, t=20, b=40),
            )
            st.plotly_chart(fig_scatter, use_container_width=True)

    else:
        st.warning(
            "No trained XGBoost model found. Train the model first:\n\n"
            "```bash\n"
            "python -m src.features.engineering  # if not done\n"
            "python -m src.models.train_xgboost\n"
            "```"
        )


# =========================================================================== #
# TAB 2: Exploratory Data Analysis
# =========================================================================== #

with tab_eda:
    st.subheader("Weather data exploration")

    # Use training data for EDA
    eda_df = train_df.copy()

    # GHI heatmap: hour of day vs month
    if "ghi_kwh_m2" in eda_df.columns:
        st.markdown("**Irradiance heatmap** — average GHI by hour and month")

        eda_df["_hour"] = eda_df.index.hour
        eda_df["_month"] = eda_df.index.month

        heatmap_data = eda_df.pivot_table(
            values="ghi_kwh_m2", index="_hour", columns="_month", aggfunc="mean"
        )
        heatmap_data.columns = [
            "Jan", "Feb", "Mar", "Apr", "May", "Jun",
            "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
        ][:len(heatmap_data.columns)]

        fig_heat = go.Figure(data=go.Heatmap(
            z=heatmap_data.values,
            x=heatmap_data.columns,
            y=heatmap_data.index,
            colorscale="YlOrRd",
            colorbar_title="GHI (kWh/m²)",
        ))
        fig_heat.update_layout(
            xaxis_title="Month",
            yaxis_title="Hour of day",
            height=400,
            margin=dict(l=40, r=20, t=20, b=40),
        )
        st.plotly_chart(fig_heat, use_container_width=True)

        eda_df.drop(columns=["_hour", "_month"], inplace=True)

    # Daily generation profile
    st.markdown("**Average daily profile** — PV output by hour of day")

    if TARGET_COL in eda_df.columns:
        hourly_avg = eda_df.groupby(eda_df.index.hour)[TARGET_COL].agg(["mean", "std"])

        fig_profile = go.Figure()
        fig_profile.add_trace(go.Scatter(
            x=hourly_avg.index,
            y=hourly_avg["mean"],
            mode="lines+markers",
            name="Mean",
            line=dict(color="#2E86AB", width=2),
            marker=dict(size=6),
        ))
        fig_profile.add_trace(go.Scatter(
            x=list(hourly_avg.index) + list(hourly_avg.index[::-1]),
            y=list(hourly_avg["mean"] + hourly_avg["std"]) +
              list((hourly_avg["mean"] - hourly_avg["std"]).clip(lower=0)[::-1]),
            fill="toself",
            fillcolor="rgba(46,134,171,0.15)",
            line=dict(width=0),
            name="± 1 std",
        ))
        fig_profile.update_layout(
            xaxis_title="Hour of day",
            yaxis_title="PV Output (kW)",
            height=350,
            margin=dict(l=40, r=20, t=20, b=40),
        )
        st.plotly_chart(fig_profile, use_container_width=True)

    # Weather correlations
    st.markdown("**Feature correlations with PV output**")

    corr_cols = ["ghi_kwh_m2", "temp_c", "humidity_pct", "ghi_clearsky_kwh_m2",
                 "wind_speed_ms", "clearness_index"]
    available_corr = [c for c in corr_cols if c in eda_df.columns and TARGET_COL in eda_df.columns]

    if available_corr:
        correlations = eda_df[available_corr + [TARGET_COL]].corr()[TARGET_COL].drop(TARGET_COL)
        correlations = correlations.sort_values(ascending=True)

        fig_corr = go.Figure(go.Bar(
            x=correlations.values,
            y=correlations.index,
            orientation="h",
            marker_color=["#E84855" if v < 0 else "#2E86AB" for v in correlations.values],
        ))
        fig_corr.update_layout(
            xaxis_title="Correlation with PV output",
            height=300,
            margin=dict(l=120, r=20, t=20, b=40),
        )
        st.plotly_chart(fig_corr, use_container_width=True)


# =========================================================================== #
# TAB 3: Feature Importance
# =========================================================================== #

with tab_features:
    st.subheader("XGBoost feature importance")

    if xgb_model is not None:
        available = [c for c in FEATURE_COLS if c in test_df.columns]
        importance = pd.Series(
            xgb_model.feature_importances_,
            index=available,
        ).sort_values(ascending=True)

        # Top 15 features
        top_n = importance.tail(15)

        fig_imp = go.Figure(go.Bar(
            x=top_n.values,
            y=top_n.index,
            orientation="h",
            marker_color="#2E86AB",
        ))
        fig_imp.update_layout(
            xaxis_title="Feature importance (gain)",
            height=450,
            margin=dict(l=160, r=20, t=20, b=40),
        )
        st.plotly_chart(fig_imp, use_container_width=True)

        st.markdown(
            "**Interpretation:** Features with higher importance contribute more to "
            "the model's predictions. Domain-engineered features like clearness index "
            "and solar position typically rank high — this is where power systems "
            "expertise translates directly into model performance."
        )
    else:
        st.info("Train the XGBoost model first to see feature importances.")


# =========================================================================== #
# TAB 4: Model Metrics
# =========================================================================== #

with tab_model:
    st.subheader("Model performance")

    if xgb_model is not None and TARGET_COL in test_df.columns:
        from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

        y_actual = test_df[TARGET_COL].values
        y_pred = get_xgb_predictions(xgb_model, test_df, FEATURE_COLS)

        rmse = np.sqrt(mean_squared_error(y_actual, y_pred))
        mae = mean_absolute_error(y_actual, y_pred)
        r2 = r2_score(y_actual, y_pred)

        # Persistence model (baseline)
        y_persist = np.roll(y_actual, 1)
        y_persist[0] = y_actual[0]
        rmse_persist = np.sqrt(mean_squared_error(y_actual, y_persist))
        skill = 1 - (mean_squared_error(y_actual, y_pred) / mean_squared_error(y_actual, y_persist))

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("RMSE", f"{rmse:.4f} kW")
        col2.metric("MAE", f"{mae:.4f} kW")
        col3.metric("R²", f"{r2:.4f}")
        col4.metric("Skill score", f"{skill:.4f}", help="vs persistence model. >0 means model beats naive baseline.")

        st.markdown("---")

        # Metrics by hour of day
        st.markdown("**Error by hour of day** — where does the model struggle?")

        test_df_eval = test_df.copy()
        test_df_eval["prediction"] = y_pred
        test_df_eval["abs_error"] = np.abs(y_pred - y_actual)
        test_df_eval["_hour"] = test_df_eval.index.hour

        hourly_error = test_df_eval.groupby("_hour")["abs_error"].mean()

        fig_hourly = go.Figure(go.Bar(
            x=hourly_error.index,
            y=hourly_error.values,
            marker_color=["#E84855" if v > hourly_error.median() else "#2E86AB"
                          for v in hourly_error.values],
        ))
        fig_hourly.update_layout(
            xaxis_title="Hour of day",
            yaxis_title="Mean absolute error (kW)",
            height=320,
            margin=dict(l=40, r=20, t=20, b=40),
        )
        st.plotly_chart(fig_hourly, use_container_width=True)

        st.markdown(
            "Higher errors during midday hours are expected — that's when PV output is highest "
            "and small percentage errors translate to larger absolute errors. "
            "Night-time errors should be near zero (no generation)."
        )

        # Monthly performance
        st.markdown("**Monthly R² score** — seasonal model performance")

        test_df_eval["_month"] = test_df_eval.index.month
        monthly_r2 = []
        for month in sorted(test_df_eval["_month"].unique()):
            mask = test_df_eval["_month"] == month
            if mask.sum() > 10:
                y_a = y_actual[mask]
                y_p = y_pred[mask]
                monthly_r2.append({"month": month, "r2": r2_score(y_a, y_p)})

        if monthly_r2:
            monthly_df = pd.DataFrame(monthly_r2)
            month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                           "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

            fig_monthly = go.Figure(go.Bar(
                x=[month_names[m - 1] for m in monthly_df["month"]],
                y=monthly_df["r2"],
                marker_color="#2E86AB",
            ))
            fig_monthly.update_layout(
                xaxis_title="Month",
                yaxis_title="R² score",
                height=320,
                margin=dict(l=40, r=20, t=20, b=40),
                yaxis_range=[0, 1],
            )
            st.plotly_chart(fig_monthly, use_container_width=True)

    else:
        st.info("Train the XGBoost model first to see performance metrics.")


# --------------------------------------------------------------------------- #
# Footer
# --------------------------------------------------------------------------- #

st.markdown("---")
st.markdown(
    "<div style='text-align: center; color: #999; font-size: 0.85rem;'>"
    "solar-forecast-ng · Built by "
    "<a href='https://github.com/kenfidelis'>Fidelis Ekene</a> · "
    "<a href='https://ecoengin.com'>ecoengin.com</a>"
    "</div>",
    unsafe_allow_html=True,
)
