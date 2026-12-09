# CSE432 Viva Voce Q&A Bank — Crop Yield ML Project

### Q1: Why did you use `TimeSeriesSplit` instead of standard `KFold`?
Standard `KFold` randomly shuffles years, allowing future years (`2023–2024`) to leak into training folds predicting earlier years (`2015`). `TimeSeriesSplit` preserves chronological order so models only learn from past observations.

### Q2: Why did you add a per-crop evaluation in Notebook 01?
`Potato` yields average ~`18.5 MT/ha`, whereas `Aus/Aman/Boro Rice`, `Wheat`, and `Jute` range from `1.8–3.8 MT/ha`. Computing a single global $R^2$ across all crops inflates $R^2$ (`0.99+`) just by separating Potato from Rice. Per-crop metrics show true accuracy on each crop.

### Q3: What is the purpose of the de-trended yield anomaly experiment?
By subtracting each `(division, crop)` training baseline (`2009–2021`), we remove static crop-level yield differences and test whether the models actually learn climate-shock relationships (e.g., heat stress and rainfall anomalies).

### Q4: How did you fix data leakage in the LSTM notebook?
1. Replaced the 13-row national sequence setup with `624` per-`(division, crop)` rolling 3-year sequences.
2. Fit `MinMaxScaler` **only** on `<= 2019` training data (instead of the whole dataset).
3. Evaluated on a strict blind test set (`2022–2024`) with validation early stopping (`2020–2021`).

### Q5: Is the dataset 100% real-world data?
The 49-year national rice series (`1976–2024`) is real **UN FAOSTAT** ground-truth data. The 768-row sub-national division×crop dataset (`2009–2024`) is synthetically generated to model regional climate profiles and physiological stress penalties. Future work can replace the synthetic weather columns with real **NASA POWER** or **BMD** station data.

### Q6: Which model performed best on the `2022–2024` blind test set, and what did the per-crop and anomaly checks reveal?
Tuned **XGBoost** achieved the best overall blind-test performance ($R^2 = 0.9973$, $\text{RMSE} = 0.3640\text{ MT/ha}$, $\text{MAE} = 0.2020\text{ MT/ha}$, $\text{MAPE} = 3.54\%$). Per-crop breakdown of XGBoost showed low relative error across all crops (`3.08%–4.02%` MAPE), but negative within-crop $R^2$ on `Wheat` (`-0.7988`), `Aman Rice` (`-0.5695`), `Boro Rice` (`-0.4240`), and `Potato` (`-1.5229`), confirming that pooled $R^2$ is inflated by scale separation. On de-trended yield anomalies, **Random Forest** led ($\text{Anomaly } R^2 = 0.6643$), proving tree ensembles learn non-linear climate shocks while linear Ridge fails ($\text{Anomaly } R^2 = -0.0785$).

### Q7: How did the Panel LSTM compare to the tree ensembles?
The 2-layer PyTorch **Panel LSTM** (`384` train / `96` val / `144` test sequences, early stopping at epoch `37` with val MSE `0.00030`) reached $R^2 = 0.9969$ and $\text{RMSE} = 0.3917\text{ MT/ha}$—ranking 2nd overall on RMSE behind XGBoost (`0.3640`) and ahead of Random Forest (`0.4053`). However, its $\text{MAPE} = 7.64\%$ (`MAE = 0.2833 MT/ha`) was higher than all four tree ensembles (`3.54%–4.99%`), showing tree models remain stronger on lower-yield crops.
