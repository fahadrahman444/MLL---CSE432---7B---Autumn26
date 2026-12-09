# CSE432 Machine Learning Project — Bangladesh Crop Yield Prediction

**Course:** Machine Learning (`CSE432`), Section `7B` (Batch `54`), Autumn `2026`  
**University:** University of Information Technology and Sciences (UITS)  
**Team Members:**
- Md Fahad Rahman (`0432320005101071`)
- Rion Ahmed (`0432320005101066`)
- Shafayet Hossain Shafin (`0432320005101088`)
- Zannatul Nayem (`0432320005101063`)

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
- `docs/` — [workflow.md](docs/workflow.md), [methodology.md](docs/methodology.md), [data_dictionary.md](docs/data_dictionary.md), [viva_qa.md](docs/viva_qa.md).

## Executed Blind Test Results (`2022–2024`)
- **Best Overall Model (XGBoost):** $R^2 = 0.9973$, $\text{RMSE} = 0.3640\text{ MT/ha}$, $\text{MAE} = 0.2020\text{ MT/ha}$, $\text{MAPE} = 3.54\%$.
- **Panel LSTM (Early Stop @ Epoch 37):** $R^2 = 0.9969$, $\text{RMSE} = 0.3917\text{ MT/ha}$, $\text{MAE} = 0.2833\text{ MT/ha}$, $\text{MAPE} = 7.64\%$.
- **De-Trended Yield Anomaly Best (Random Forest):** $\text{Anomaly } R^2 = 0.6643$ ($\text{RMSE} = 0.3660\text{ MT/ha}$), vs. linear Ridge $\text{Anomaly } R^2 = -0.0785$.

## Running
Open either notebook in **Google Colab** (or Jupyter with `scikit-learn`, `xgboost`, `lightgbm`, `catboost`, `shap`, and `torch` installed) and run all cells.
