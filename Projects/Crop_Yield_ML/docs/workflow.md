# Project Workflow & Sprints — Bangladesh Crop Yield Prediction (`CSE432`)

This document outlines the end-to-end workflow, sprint breakdown, raw data acquisition, and step-by-step execution pipeline from raw datasets to final model outputs and deliverables.

---

## 1. End-to-End Workflow

```mermaid
flowchart TD
    A["Raw Data Sources\n(UN FAOSTAT Rice 1976–2024 +\nSub-National Climate & Crop Panel)"] --> B["Sprint 1: Data Integration\n& Cleaning (data/*.csv)"]
    B --> C["Sprint 2: Leakage-Free\nFeature Engineering & Temporal Splits"]
    C --> D["Sprint 3: Tabular ML Benchmark\n(Ridge, RF, XGBoost, LightGBM, CatBoost)"]
    C --> E["Sprint 4: Panel LSTM Forecasting\n(3-Year Rolling Sequences, PyTorch)"]
    D --> F["Sprint 5: Evaluation & Explainability\n(Per-Crop, Yield Anomaly, TreeSHAP, Residuals)"]
    E --> F
    F --> G["Final Outputs\n(Metrics, Plots, Report PDF, Viva Docs)"]
```

---

## 2. Project Sprints

| Sprint | Focus | Key Activities | Artifacts Produced |
| :--- | :--- | :--- | :--- |
| **Sprint 1** | **Data Acquisition & Integration** | Collect UN FAOSTAT national rice ground-truth (`1976–2024`), integrate 15-year national climate indicators (`2009–2024`), and assemble the 768-row sub-national division × crop panel (`8` divisions × `6` crops × `16` years). | `data/faostat_bangladesh_rice_cleaned.csv`, `data/bangladesh_faostat_weather_integrated_15yr.csv`, `data/bangladesh_weather_crop_15yr_processed.csv` |
| **Sprint 2** | **Leakage-Free Preprocessing & Splitting** | Enforce strict chronological splits (`2009–2021` train / `2022–2024` blind test for ML; `<=2019` train / `2020–2021` val / `2022–2024` blind test for LSTM) and scope scalers/baselines strictly to training years. | Feature pipelines, `TimeSeriesSplit(n_splits=5)` CV setup, rolling 3-year sequence builder (`624` sequences) |
| **Sprint 3** | **Tabular ML Benchmarking** | Tune and benchmark `Ridge`, `RandomForestRegressor`, `XGBRegressor`, `LGBMRegressor`, and `CatBoostRegressor` using `RandomizedSearchCV` (`neg_root_mean_squared_error`). | `01_Rigorous_ML_Crop_Yield_Benchmark.ipynb` |
| **Sprint 4** | **Deep Learning Time-Series** | Train a 2-layer PyTorch `PanelYieldLSTM` (`hidden_dim=64`, `dropout=0.2`) with Adam (`lr=1e-3`, `weight_decay=1e-4`) and validation early stopping (`patience=20`). | `02_Rigorous_LSTM_TimeSeries_Forecasting.ipynb` |
| **Sprint 5** | **Evaluation, Explainability & Reporting** | Run per-crop breakdowns, de-trended yield anomaly experiments, residual diagnostics, and TreeSHAP attributions; compile the final report and documentation. | `CSE432_Project_Report_0432320005101071_Md_Fahad_Rahman.pdf`, `docs/` |

---

## 3. How We Get the Raw Data

The project combines official national agricultural statistics with a structured sub-national climate-crop panel:

1. **Official National Ground Truth (`data/faostat_bangladesh_rice_cleaned.csv`)**
   * **Source:** UN FAOSTAT official Bangladesh Rice production records spanning **1976–2024** (49 years).
   * **Fields:** `area_harvested_ha`, `production_tonnes`, `yield_kg_ha`, `yield_mt_ha`, 5-year moving average (`yield_5yr_ma_kg_ha`), and climate-adjusted yield anomalies (`yield_climate_anomaly_kg_ha`, `yield_climate_anomaly_pct`).

2. **Integrated National Climate–Crop Series (`data/bangladesh_faostat_weather_integrated_15yr.csv`)**
   * **Scope:** **2009–2024** (`16` annual rows).
   * **Contents:** Aligns FAOSTAT national rice yield and anomaly metrics with annual climate indicators (`tmax`, `tmin`, `rain`, `spi`, `heat_days`, `humidity`, `sunshine`, `temp_mean`, `temp_anomaly_degC`, `rainfall_anomaly_pct`, `annual_gdd`).

3. **Sub-National Panel Dataset (`data/bangladesh_weather_crop_15yr_processed.csv`)**
   * **Scope:** **768 rows** (`16` years: `2009–2024` × `8` divisions × `6` crops: `Aus Rice`, `Aman Rice`, `Boro Rice`, `Wheat`, `Potato`, `Jute`).
   * **Features (24 columns total):**
     * *Identifiers & Context:* `year`, `division`, `division_id`, `crop`, `crop_season` (`Kharif-1`, `Kharif-2`, `Rabi`).
     * *Meteorological & Agro-Climatic:* `temp_max_mean`, `temp_min_mean`, `temp_mean`, `rainfall_total_mm`, `rainfall_days`, `humidity_mean`, `sunshine_hours_mean`, `solar_radiation_mj`, `wind_speed_ms`, `gdd`, `spi_3month`, `heat_stress_days` ($T_{\max} \ge 35^\circ\text{C}$), `dry_spells_count`, `temp_anomaly`, `rainfall_anomaly_pct`.
     * *Management Inputs:* `irrigated_area_pct`, `fertilizer_npk_kgha`, `hyv_adoption_pct`.
     * *Target:* `yield_mt_ha`.
   * **Note on Data Origin:** While the national rice series (`1976–2024`) is real UN FAOSTAT data, the sub-national division × crop meteorological and yield records are synthetically modeled to capture regional climate profiles, warming trends, and heat/drought stress penalties (and can be swapped with NASA POWER or BMD station data in future work).

---

## 4. Step-by-Step Pipeline to Final Output

### Track A: Tabular Machine Learning (`01_Rigorous_ML_Crop_Yield_Benchmark.ipynb`)
1. **Step 1 — Dependency Setup:** Install and import `scikit-learn`, `xgboost`, `lightgbm`, `catboost`, `shap`, and plotting libraries (Colab-ready).
2. **Step 2 — Load Dataset:** Load `bangladesh_weather_crop_15yr_processed.csv` from local `data/` (with GitHub fallback).
3. **Step 3 — Feature Engineering & Strict Temporal Split:** Encode categorical features (`division`, `crop`, `crop_season`) and split chronologically into **Train (`2009–2021`, 624 rows)** and **Blind Test (`2022–2024`, 144 rows)**.
4. **Step 4 — `TimeSeriesSplit` CV & Hyperparameter Tuning:** Wrap `StandardScaler` inside `sklearn.pipeline.Pipeline` for `Ridge`, and tune `RandomForestRegressor`, `XGBRegressor`, `LGBMRegressor`, and `CatBoostRegressor` via `RandomizedSearchCV` using `TimeSeriesSplit(n_splits=5)` optimizing `neg_root_mean_squared_error`.
5. **Step 5 — Per-Crop Evaluation:** Compute $R^2$, RMSE (MT/ha), MAE (MT/ha), and MAPE (%) separately for each of the 6 crops so high-yield `Potato` (`~18.5 MT/ha`) does not mask errors on cereals/fiber (`1.8–3.8 MT/ha`).
6. **Step 6 — De-Trended Yield Anomaly Experiment:** Subtract each `(division, crop)` training baseline mean (`2009–2021`) to test whether models learn true climate-shock responses (heat stress, rainfall anomalies) rather than static crop baselines.
7. **Step 7 — Residual Diagnostics & TreeSHAP Interpretability:** Generate global TreeSHAP feature importance, beeswarm attribution plots, and residual diagnostic plots on the blind test set.

### Track B: Deep Learning Time-Series (`02_Rigorous_LSTM_TimeSeries_Forecasting.ipynb`)
1. **Step 1 — Imports & Device Setup:** Configure PyTorch and GPU/CPU device.
2. **Step 2 — Load Panel Dataset & Leakage-Free Preprocessing:** Load `bangladesh_weather_crop_15yr_processed.csv` and fit `MinMaxScaler` **strictly** on `<= 2019` training records.
3. **Step 3 — Rolling Sequences & Temporal Split:** Construct **3-year rolling sequences** per `(division, crop)` (`624` sequences total) split into **Train (`<= 2019`)**, **Validation (`2020–2021`)**, and **Blind Test (`2022–2024`)**.
4. **Step 4 — PyTorch `PanelYieldLSTM` Training:** Train the 2-layer LSTM (`hidden_dim=64`, `dropout=0.2`) with Adam (`lr=1e-3`, `weight_decay=1e-4`) and validation early stopping (`patience=20`).
5. **Step 5 — Blind Out-of-Sample Evaluation (`2022–2024`):** Evaluate test $R^2$, RMSE, MAE, MAPE, and inspect prediction vs. actual diagnostics.

### Final Outputs
* **Quantitative Benchmarks:** Overall, per-crop, and de-trended yield anomaly metrics across 5 tabular ML models and the Panel LSTM on blind `2022–2024` data.
* **Visual & Interpretability Artifacts:** TreeSHAP summary/beeswarm plots, residual diagnostics, and LSTM training/forecast curves.
* **Course Deliverables:** [CSE432_Project_Report_0432320005101071_Md_Fahad_Rahman.pdf](../CSE432_Project_Report_0432320005101071_Md_Fahad_Rahman.pdf), [methodology.md](methodology.md), [data_dictionary.md](data_dictionary.md), and [viva_qa.md](viva_qa.md).

---

## 5. Executed Benchmark Results (`2022–2024` Blind Test)

### Overall Model Comparison
| Model | $R^2$ | RMSE (MT/ha) | MAE (MT/ha) | MAPE (%) |
| :--- | :---: | :---: | :---: | :---: |
| **XGBoost** | **0.9973** | **0.3640** | **0.2020** | **3.54** |
| **Panel LSTM (PyTorch)** | 0.9969 | 0.3917 | 0.2833 | 7.64 |
| **Random Forest** | 0.9967 | 0.4053 | 0.2307 | 4.94 |
| **LightGBM** | 0.9960 | 0.4450 | 0.2458 | 4.59 |
| **CatBoost** | 0.9940 | 0.5417 | 0.2992 | 4.99 |
| **Ridge Regression** | 0.9924 | 0.6116 | 0.4000 | 8.58 |

### De-Trended Yield Anomaly (`2022–2024`)
* **Random Forest:** `Anomaly R² = 0.6643` (`RMSE = 0.3660 MT/ha`, `MAE = 0.2006 MT/ha`)
* **XGBoost:** `Anomaly R² = 0.6083` (`RMSE = 0.3954 MT/ha`, `MAE = 0.2244 MT/ha`)
* **LightGBM:** `Anomaly R² = 0.5780` | **CatBoost:** `0.5549` | **Ridge Regression:** `-0.0785`
