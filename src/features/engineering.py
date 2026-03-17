"""
Feature engineering for solar PV forecasting.

Combines solar physics (via pvlib), meteorological features,
and temporal patterns to create ML-ready feature sets.

This is where domain expertise matters most — an ML engineer without
solar knowledge wouldn't know to include clearness index, air mass,
or angle-of-incidence corrections.
"""

import logging

import numpy as np
import pandas as pd
import pvlib
from pvlib.location import Location

logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------- #
# Reference PV system — 5 kWp monocrystalline, typical Nigerian rooftop
# --------------------------------------------------------------------------- #

REFERENCE_SYSTEM = {
    "module_parameters": {
        "pdc0": 370,       # Watts per module
        "gamma_pdc": -0.004,  # Temperature coefficient (%/°C)
    },
    "inverter_parameters": {
        "pdc0": 5000,      # 5 kW inverter
        "eta_inv_nom": 0.96,
    },
    "modules_per_string": 14,   # ~5.18 kWp
    "strings_per_inverter": 1,
    "surface_tilt": 10,         # Near-equatorial tilt
    "surface_azimuth": 180,     # South-facing
}


def compute_solar_position(df: pd.DataFrame, lat: float, lon: float) -> pd.DataFrame:
    """
    Calculate solar position parameters using pvlib.

    Adds: solar_zenith, solar_azimuth, solar_elevation, air_mass
    """
    location = Location(latitude=lat, longitude=lon)
    solar_pos = location.get_solarposition(df.index)

    df["solar_zenith"] = solar_pos["apparent_zenith"]
    df["solar_azimuth"] = solar_pos["azimuth"]
    df["solar_elevation"] = solar_pos["apparent_elevation"]

    # Air mass — affects how much atmosphere sunlight passes through
    # Higher air mass at low sun angles = more atmospheric absorption
    df["air_mass"] = pvlib.atmosphere.get_relative_airmass(
        solar_pos["apparent_zenith"]
    )
    # Cap air mass at 40 (extreme horizon values are unreliable)
    df["air_mass"] = df["air_mass"].clip(upper=40).fillna(40)

    return df


def compute_clearness_index(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate the clearness index (Kt).

    Kt = GHI_measured / GHI_extraterrestrial

    Kt close to 1.0 = clear sky. Kt close to 0 = very cloudy.
    This normalises irradiance for time of day and season,
    making it a powerful feature for ML models.
    """
    # Extraterrestrial irradiance on horizontal surface
    day_of_year = df.index.dayofyear
    solar_constant = 1361  # W/m² (approximate)

    # Extraterrestrial irradiance adjusted for earth-sun distance
    B = 2 * np.pi * (day_of_year - 1) / 365.25
    R = 1.00011 + 0.034221 * np.cos(B) + 0.001280 * np.sin(B)
    ghi_extra = solar_constant * R  # W/m²

    # Convert GHI from kWh/m² (NASA POWER hourly) to W/m² for comparison
    # NASA POWER hourly "ALLSKY_SFC_SW_DWN" is in kW/m² (energy rate)
    # which for 1-hour intervals equals kWh/m² numerically
    ghi_wm2 = df["ghi_kwh_m2"] * 1000  # W/m²

    # Account for solar zenith angle
    cos_zenith = np.cos(np.radians(df["solar_zenith"]))
    cos_zenith = cos_zenith.clip(lower=0.05)  # Avoid division by ~0

    ghi_extra_horizontal = ghi_extra * cos_zenith

    # Clearness index
    df["clearness_index"] = (ghi_wm2 / ghi_extra_horizontal).clip(0, 1.2)
    df["clearness_index"] = df["clearness_index"].fillna(0)

    return df


def compute_rolling_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add rolling/lagged features capturing recent weather trends.

    These help the model learn patterns like:
    - "irradiance has been declining for 3 hours" → approaching cloud cover
    - "temperature rising steadily" → peak heat reducing PV efficiency
    """
    # Rolling means (3-hour and 6-hour windows)
    for window in [3, 6]:
        df[f"ghi_rolling_{window}h"] = (
            df["ghi_kwh_m2"].rolling(window, min_periods=1).mean()
        )
        df[f"temp_rolling_{window}h"] = (
            df["temp_c"].rolling(window, min_periods=1).mean()
        )

    # Lag features — previous hours' values
    for lag in [1, 2, 3]:
        df[f"ghi_lag_{lag}h"] = df["ghi_kwh_m2"].shift(lag)
        df[f"temp_lag_{lag}h"] = df["temp_c"].shift(lag)

    # Rate of change
    df["ghi_change_1h"] = df["ghi_kwh_m2"] - df["ghi_kwh_m2"].shift(1)
    df["temp_change_1h"] = df["temp_c"] - df["temp_c"].shift(1)

    # Daily aggregates (same day so far)
    df["ghi_daily_cumsum"] = df.groupby(df.index.date)["ghi_kwh_m2"].cumsum()

    return df


def compute_pv_baseline(
    df: pd.DataFrame, lat: float, lon: float
) -> pd.DataFrame:
    """
    Compute physics-based PV output estimate using pvlib.

    This provides a baseline that the ML model can learn residuals from.
    Computes estimated AC power output for a reference 5 kWp system
    using a straightforward irradiance-to-power model with temperature
    derating. This avoids ModelChain configuration issues while still
    producing physically realistic output.

    Reference system: 5.18 kWp monocrystalline, 10° tilt, south-facing.
    """
    # ----- System parameters -----
    capacity_kw = 5.18         # System size in kWp (14 × 370W modules)
    stc_irradiance = 1000      # W/m² at Standard Test Conditions
    temp_coeff = -0.004        # Power temperature coefficient (%/°C per degree)
    temp_ref = 25              # STC reference temperature (°C)
    system_losses = 0.14       # Combined losses: inverter, wiring, soiling, mismatch
    noct = 45                  # Nominal Operating Cell Temperature (°C)

    # ----- Plane-of-array irradiance (simplified for near-equatorial tilt) -----
    # For a 10° tilt near the equator, POA ≈ GHI for most of the year
    # A more precise model would use pvlib's irradiance transposition,
    # but for near-horizontal surfaces the difference is <5%
    ghi_wm2 = df["ghi_kwh_m2"] * 1000  # Convert to W/m²

    # ----- Cell temperature model (simplified NOCT) -----
    # T_cell = T_ambient + (NOCT - 20) / 800 × GHI
    cell_temp = df["temp_c"] + (noct - 20) / 800 * ghi_wm2

    # ----- Temperature derating -----
    temp_factor = 1 + temp_coeff * (cell_temp - temp_ref)
    temp_factor = temp_factor.clip(lower=0.5, upper=1.1)  # Sane bounds

    # ----- DC power -----
    pv_dc_kw = capacity_kw * (ghi_wm2 / stc_irradiance) * temp_factor

    # ----- AC power (after system losses) -----
    pv_ac_kw = pv_dc_kw * (1 - system_losses)

    # ----- Clip: no negative power, cap at inverter rating -----
    inverter_capacity_kw = 5.0
    df["pv_baseline_w"] = (pv_ac_kw * 1000).clip(lower=0, upper=inverter_capacity_kw * 1000)
    df["pv_baseline_kw"] = df["pv_baseline_w"] / 1000

    return df


def engineer_features(
    df: pd.DataFrame, lat: float, lon: float
) -> pd.DataFrame:
    """
    Full feature engineering pipeline.

    Applies all domain-specific transformations in order.
    """
    logger.info("Computing solar position...")
    df = compute_solar_position(df, lat, lon)

    logger.info("Computing clearness index...")
    df = compute_clearness_index(df)

    logger.info("Computing rolling features...")
    df = compute_rolling_features(df)

    logger.info("Computing PV baseline (pvlib)...")
    df = compute_pv_baseline(df, lat, lon)

    # Drop rows with NaN from lag/rolling operations
    n_before = len(df)
    df = df.dropna()
    logger.info(f"Dropped {n_before - len(df)} rows with NaN from lag features")

    return df


# --------------------------------------------------------------------------- #
# Feature set definitions for model training
# --------------------------------------------------------------------------- #

FEATURE_COLS_XGBOOST = [
    # Weather (direct measurements)
    "ghi_kwh_m2",
    "dhi_kwh_m2",
    "ghi_clearsky_kwh_m2",
    "temp_c",
    "humidity_pct",
    "wind_speed_ms",
    "surface_pressure_kpa",
    # Solar position (domain knowledge)
    "solar_zenith",
    "solar_elevation",
    "air_mass",
    "clearness_index",
    # Time (cyclical)
    "hour_sin",
    "hour_cos",
    "doy_sin",
    "doy_cos",
    # Rolling / lagged
    "ghi_rolling_3h",
    "ghi_rolling_6h",
    "temp_rolling_3h",
    "ghi_lag_1h",
    "ghi_lag_2h",
    "ghi_lag_3h",
    "temp_lag_1h",
    "ghi_change_1h",
    "temp_change_1h",
    "ghi_daily_cumsum",
]

# Target: pvlib-simulated PV output (kW).
# The model learns to predict PV generation from weather features alone.
# When real measured data is available, swap this for the measured column.
# IMPORTANT: pv_baseline_kw must NOT be in FEATURE_COLS — it IS the target.
TARGET_COL = "pv_baseline_kw"
