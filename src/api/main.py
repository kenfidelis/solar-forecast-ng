"""
FastAPI prediction API for solar PV forecasting.

Provides a REST endpoint that accepts weather features
and returns predicted PV generation.

Run with: uvicorn src.api.main:app --reload
"""

from pathlib import Path

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

MODEL_DIR = Path(__file__).resolve().parents[2] / "models"

app = FastAPI(
    title="solar-forecast-ng API",
    description="ML-powered solar PV generation forecaster for Nigerian cities",
    version="0.1.0",
)


# --------------------------------------------------------------------------- #
# Request / response schemas
# --------------------------------------------------------------------------- #

class WeatherInput(BaseModel):
    """Weather features for a single timestep."""
    ghi_kwh_m2: float = Field(..., ge=0, description="Global Horizontal Irradiance (kWh/m²)")
    dhi_kwh_m2: float = Field(..., ge=0, description="Diffuse Horizontal Irradiance (kWh/m²)")
    temp_c: float = Field(..., description="Temperature at 2m (°C)")
    humidity_pct: float = Field(..., ge=0, le=100, description="Relative humidity (%)")
    wind_speed_ms: float = Field(..., ge=0, description="Wind speed at 2m (m/s)")
    cloud_pct: float = Field(..., ge=0, le=100, description="Cloud cover (%)")
    solar_zenith: float = Field(..., description="Solar zenith angle (degrees)")
    solar_elevation: float = Field(..., description="Solar elevation angle (degrees)")
    air_mass: float = Field(..., ge=0, description="Relative air mass")
    clearness_index: float = Field(..., ge=0, le=1.2, description="Clearness index (Kt)")
    hour_sin: float = Field(..., description="Cyclical hour encoding (sin)")
    hour_cos: float = Field(..., description="Cyclical hour encoding (cos)")
    doy_sin: float = Field(..., description="Cyclical day-of-year encoding (sin)")
    doy_cos: float = Field(..., description="Cyclical day-of-year encoding (cos)")
    pv_baseline_kw: float = Field(..., ge=0, description="pvlib baseline estimate (kW)")


class PredictionResponse(BaseModel):
    city: str
    model: str
    predicted_kw: float
    pv_baseline_kw: float
    confidence_note: str


# --------------------------------------------------------------------------- #
# Model loading
# --------------------------------------------------------------------------- #

_loaded_models: dict = {}


def get_model(city: str):
    """Load XGBoost model for a city (cached after first load)."""
    if city not in _loaded_models:
        model_path = MODEL_DIR / "xgboost" / f"{city}_xgb.joblib"
        if not model_path.exists():
            raise HTTPException(
                status_code=404,
                detail=f"No trained model found for '{city}'. Available cities: {list_cities()}",
            )
        _loaded_models[city] = joblib.load(model_path)
    return _loaded_models[city]


def list_cities() -> list[str]:
    """List cities with trained models."""
    xgb_dir = MODEL_DIR / "xgboost"
    if not xgb_dir.exists():
        return []
    return [p.stem.replace("_xgb", "") for p in xgb_dir.glob("*_xgb.joblib")]


# --------------------------------------------------------------------------- #
# Endpoints
# --------------------------------------------------------------------------- #

@app.get("/")
def root():
    return {
        "service": "solar-forecast-ng",
        "version": "0.1.0",
        "available_cities": list_cities(),
        "docs": "/docs",
    }


@app.get("/cities")
def get_cities():
    """List available cities with trained models."""
    return {"cities": list_cities()}


@app.post("/predict/{city}", response_model=PredictionResponse)
def predict(city: str, weather: WeatherInput):
    """
    Predict PV generation for a given city and weather conditions.

    Returns predicted output in kW for a reference 5 kWp system.
    """
    model = get_model(city)

    # Build feature vector in the expected order
    features = np.array([[
        weather.ghi_kwh_m2,
        weather.dhi_kwh_m2,
        weather.temp_c,
        weather.humidity_pct,
        weather.wind_speed_ms,
        weather.cloud_pct,
        weather.solar_zenith,
        weather.solar_elevation,
        weather.air_mass,
        weather.clearness_index,
        weather.hour_sin,
        weather.hour_cos,
        weather.doy_sin,
        weather.doy_cos,
        # Note: rolling/lag features use 0 for single-point predictions
        0, 0, 0,  # ghi_rolling_3h, 6h, temp_rolling_3h
        weather.ghi_kwh_m2, weather.ghi_kwh_m2, weather.ghi_kwh_m2,  # lag placeholders
        weather.temp_c,  # temp_lag_1h
        0, 0,  # change features
        weather.ghi_kwh_m2,  # daily cumsum
        weather.pv_baseline_kw,
    ]])

    predicted = float(model.predict(features)[0])
    predicted = max(0.0, predicted)  # PV output is non-negative

    return PredictionResponse(
        city=city,
        model="xgboost",
        predicted_kw=round(predicted, 3),
        pv_baseline_kw=round(weather.pv_baseline_kw, 3),
        confidence_note=(
            "Single-point prediction without temporal context. "
            "For production use, provide a sequence of recent weather data."
        ),
    )


@app.get("/health")
def health():
    return {"status": "ok", "models_loaded": len(_loaded_models)}
