# CSE432 Machine Learning Project — Bangladesh Crop Yield Prediction

**Course:** Machine Learning (`CSE432`), Section `7B`, Autumn `2026`  
**University:** University of Information Technology and Sciences (UITS)  
**Student:** Md Fahad Rahman (`0432320005101071`)

## Overview
This project adapts and upgrades the crop-yield & climate-variability ML pipeline for **CSE432** using a leakage-free, time-aware evaluation framework.

## Key Methodological Upgrades
1. **Leakage-Free Preprocessing:** `StandardScaler` inside `sklearn.pipeline.Pipeline` for linear models; `MinMaxScaler` fit strictly on training years (`2009–2019`) for LSTM.
2. **Time-Aware Cross-Validation & Tuning:** `TimeSeriesSplit(n_splits=5)` + `RandomizedSearchCV` on `2009–2021` before blind evaluation on `2022–2024`.
3. **Per-Crop Evaluation:** Separates metrics across all 6 crops so high-yield `Potato` (`~18.5 MT/ha`) does not mask errors on Rice/Wheat/Jute (`1.8–3.8 MT/ha`).
4. **De-Trended Yield Anomaly Target:** Evaluates climate-shock prediction after removing `(division, crop)` training baselines.
5. **Panel LSTM with Early Stopping:** Builds 3-year rolling sequences per `(division, crop)` (`624` sequences total) with strict `Train (<=2019) / Val (2020–2021) / Test (2022–2024)` splits.

## Contents
- [01_Rigorous_ML_Crop_Yield_Benchmark.ipynb](01_Rigorous_ML_Crop_Yield_Benchmark.ipynb) — Ridge, Random Forest, XGBoost, LightGBM, CatBoost + Per-Crop & Yield Anomaly evaluation + TreeSHAP.
- [02_Rigorous_LSTM_TimeSeries_Forecasting.ipynb](02_Rigorous_LSTM_TimeSeries_Forecasting.ipynb) — Leakage-free PyTorch Panel LSTM with early stopping.
- `data/` — Processed FAOSTAT & 15-year regional weather-crop CSVs.

## Running
Open either notebook in **Google Colab** (or Jupyter with `scikit-learn`, `xgboost`, `lightgbm`, `catboost`, `shap`, and `torch` installed) and run all cells.
