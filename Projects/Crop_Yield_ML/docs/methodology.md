# Methodology — CSE432 Crop Yield Prediction

## 1. Problem Formulation
Supervised multi-output/tabular regression and sequential time-series forecasting to predict agricultural crop yield (`yield_mt_ha`) and de-trended climate yield anomalies across Bangladesh's 8 divisions and 6 crops (`2009–2024`).

## 2. Leakage-Free Preprocessing & Splitting
* **Strict Temporal Split:**
  * **ML Benchmark (`01_Rigorous_ML_Crop_Yield_Benchmark.ipynb`):** Train on `2009–2021` (`624` rows), Blind Test on `2022–2024` (`144` rows).
  * **LSTM Forecasting (`02_Rigorous_LSTM_TimeSeries_Forecasting.ipynb`):** Rolling 3-year sequences per `(division, crop)` split into Train (`<= 2019`), Validation (`2020–2021`), and Blind Test (`2022–2024`).
* **Leakage Prevention:**
  * `StandardScaler` is wrapped inside `sklearn.pipeline.Pipeline` for Ridge Regression.
  * `MinMaxScaler` for LSTM is fit strictly on `<= 2019` training records.
  * Baseline means for the de-trended yield anomaly target are computed strictly on `2009–2021` training years.

## 3. Model Architectures & Tuning
* **Linear Baseline:** `Ridge` (`alpha` tuned via `TimeSeriesSplit(n_splits=5)`).
* **Tree Ensembles & Gradient Boosting:** `RandomForestRegressor`, `XGBRegressor`, `LGBMRegressor`, `CatBoostRegressor` tuned with `RandomizedSearchCV` (`neg_root_mean_squared_error`).
* **Deep Learning:** 2-layer PyTorch `PanelYieldLSTM` (`hidden_dim=64`, `dropout=0.2`) trained with Adam (`lr=1e-3`, `weight_decay=1e-4`) and validation early stopping (`patience=20`).

## 4. Evaluation & Explainability
* **Metrics:** $R^2$, RMSE (MT/ha), MAE (MT/ha), and MAPE (%).
* **Per-Crop Breakdown:** Evaluates each crop separately so `Potato` (`~18.5 MT/ha`) does not mask errors on cereals (`1.8–3.8 MT/ha`).
* **De-Trended Anomaly Evaluation:** Tests whether models learn genuine weather-response signals beyond crop base yields.
* **Explainability:** Global TreeSHAP feature importance and beeswarm attribution plots + residual diagnostics.

## 5. Executed Results (`2022–2024` Blind Test)
* **Tabular ML (`01_Rigorous_ML_Crop_Yield_Benchmark.ipynb`):**
  * **XGBoost (Best Overall):** $R^2 = 0.9973$, $\text{RMSE} = 0.3640\text{ MT/ha}$, $\text{MAE} = 0.2020\text{ MT/ha}$, $\text{MAPE} = 3.54\%$.
  * **Random Forest:** $R^2 = 0.9967$, $\text{RMSE} = 0.4053\text{ MT/ha}$, $\text{MAE} = 0.2307\text{ MT/ha}$, $\text{MAPE} = 4.94\%$.
  * **LightGBM:** $R^2 = 0.9960$, $\text{RMSE} = 0.4450\text{ MT/ha}$, $\text{MAE} = 0.2458\text{ MT/ha}$, $\text{MAPE} = 4.59\%$.
  * **CatBoost:** $R^2 = 0.9940$, $\text{RMSE} = 0.5417\text{ MT/ha}$, $\text{MAE} = 0.2992\text{ MT/ha}$, $\text{MAPE} = 4.99\%$.
  * **Ridge Regression:** $R^2 = 0.9924$, $\text{RMSE} = 0.6116\text{ MT/ha}$, $\text{MAE} = 0.4000\text{ MT/ha}$, $\text{MAPE} = 8.58\%$.
  * **De-Trended Yield Anomaly:** Random Forest led ($\text{Anomaly } R^2 = 0.6643$, $\text{RMSE} = 0.3660\text{ MT/ha}$), followed by XGBoost ($0.6083$), LightGBM ($0.5780$), and CatBoost ($0.5549$); Ridge failed ($-0.0785$).
* **Panel LSTM (`02_Rigorous_LSTM_TimeSeries_Forecasting.ipynb`):**
  * Early stopping at epoch `37` (best val MSE: `0.00030`); blind test $R^2 = 0.9969$, $\text{RMSE} = 0.3917\text{ MT/ha}$, $\text{MAE} = 0.2833\text{ MT/ha}$, $\text{MAPE} = 7.64\%$.
