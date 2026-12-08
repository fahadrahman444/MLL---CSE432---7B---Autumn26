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
