# ⚡ solar-forecast-ng

**ML-powered solar PV generation forecaster for Nigerian cities**

Predicts hourly solar PV output using weather data and machine learning — comparing classical ML (XGBoost) against deep learning (PyTorch LSTM) approaches. Built on real NASA POWER satellite weather data for six Nigerian cities.

**Tech:** Python · scikit-learn · XGBoost · PyTorch · pvlib · FastAPI · Streamlit  
**Domain:** solar forecasting · renewable energy · time-series ML · energy systems

---

## Why this exists

Solar PV output depends on irradiance, temperature, cloud cover, humidity, and time of day — but the relationships are nonlinear and site-specific. Grid operators and solar asset owners need accurate generation forecasts to:

- balance supply and demand on weak grids (Nigeria's grid operates at ~5 GW for 200M+ people),
- schedule battery storage and backup generation,
- and evaluate new installation sites before committing capital.

This project demonstrates an end-to-end ML pipeline for solar forecasting, using open weather data and validated PV modelling, with a focus on Nigerian climate zones (tropical humid, tropical savanna, and Sahel).

---

## Architecture

```
NASA POWER API (weather data for 6 Nigerian cities)
        ↓
Data Pipeline (fetch, clean, resample)
        ↓
Feature Engineering
  ├── Solar position (zenith, azimuth via pvlib)
  ├── Cyclical time encoding (hour, day-of-year)
  ├── Rolling statistics (irradiance, temperature)
  └── PV system simulation baseline (pvlib)
        ↓
┌─────────────────┬──────────────────┐
│  XGBoost Model  │  PyTorch LSTM    │
│  (tabular)      │  (sequential)    │
└────────┬────────┴────────┬─────────┘
         ↓                 ↓
    Model Comparison (RMSE, MAE, R²)
         ↓
┌─────────────────┬──────────────────┐
│  FastAPI         │  Streamlit       │
│  Prediction API  │  Dashboard       │
└─────────────────┴──────────────────┘
```

## Target cities

| City | Climate zone | Coordinates | Annual GHI (kWh/m²) |
|------|-------------|-------------|---------------------|
| Lagos | Tropical humid | 6.52°N, 3.38°E | ~1,650 |
| Abuja | Tropical savanna | 9.06°N, 7.49°E | ~1,900 |
| Kano | Sahel | 12.00°N, 8.52°E | ~2,150 |
| Enugu | Tropical humid | 6.44°N, 7.50°E | ~1,700 |
| Port Harcourt | Tropical humid | 4.78°N, 7.01°E | ~1,550 |
| Sokoto | Sahel/arid | 13.06°N, 5.24°E | ~2,200 |

## Quickstart

```bash
git clone https://github.com/kenfidelis/solar-forecast-ng.git
cd solar-forecast-ng
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Fetch weather data
python -m src.data.fetch_nasa_power

# Train models
python -m src.models.train_xgboost
python -m src.models.train_lstm

# Run dashboard
streamlit run dashboard/app.py

# Run API
uvicorn src.api.main:app --reload
```

## Project structure

```
solar-forecast-ng/
├── README.md
├── notebooks/
│   ├── 01_data_collection.ipynb
│   ├── 02_eda_and_features.ipynb
│   ├── 03_model_training.ipynb
│   └── 04_model_comparison.ipynb
├── src/
│   ├── data/
│   │   ├── fetch_nasa_power.py
│   │   └── preprocess.py
│   ├── features/
│   │   └── engineering.py
│   ├── models/
│   │   ├── train_xgboost.py
│   │   ├── train_lstm.py
│   │   └── evaluate.py
│   └── api/
│       └── main.py
├── dashboard/
│   └── app.py
├── tests/
├── data/                  ← generated (gitignored)
├── models/                ← saved models (gitignored)
├── requirements.txt
├── Dockerfile
└── .github/workflows/
    └── ci.yml
```

## Models

### XGBoost (baseline)
Gradient-boosted decision trees on engineered tabular features. Fast to train, interpretable via feature importance, strong baseline for structured data.

### PyTorch LSTM
Long Short-Term Memory network capturing temporal dependencies in weather sequences. Takes 24-hour lookback windows to predict next-hour generation. Trained with Adam optimiser and MSE loss.

### Comparison metrics
- RMSE (Root Mean Square Error)
- MAE (Mean Absolute Error)
- R² (Coefficient of Determination)
- Forecast skill score vs persistence model

## Data source

All weather data sourced from [NASA POWER](https://power.larc.nasa.gov/) — freely available satellite-derived hourly data for any global location. Parameters used: GHI (Global Horizontal Irradiance), temperature, relative humidity, wind speed, and cloud cover.

PV system baseline modelled using [pvlib](https://pvlib-python.readthedocs.io/) with a reference 5 kWp monocrystalline system.

## Skills demonstrated

- End-to-end ML pipeline: data acquisition → feature engineering → training → evaluation → deployment
- Time-series forecasting with both classical ML and deep learning
- Domain-driven feature engineering using solar energy expertise
- API development (FastAPI) and interactive dashboards (Streamlit)
- Containerised deployment (Docker)

## Dashboard

Interactive Streamlit dashboard comparing forecast vs actual PV generation across Nigerian climate zones.

![Lagos — Tropical Humid](assets/dashboard-lagos.png)
![Sokoto — Sahel Arid](assets/dashboard-sokoto.png)

## Background

This project builds on practical experience from 50+ solar PV installations across Nigeria and MSc research in hybrid renewable energy grid integration ([published on Zenodo](https://zenodo.org/records/16934221)).

## License

MIT License — see [LICENSE](LICENSE)
