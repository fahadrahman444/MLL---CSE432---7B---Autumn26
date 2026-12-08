# Data Dictionary — Crop Yield ML Project (`CSE432`)

## 1. Sub-National Panel Dataset (`data/bangladesh_weather_crop_15yr_processed.csv`)
* **Rows:** 768 (`16` years: `2009–2024` × `8` divisions × `6` crops)
* **Note:** Sub-national meteorological and division-crop yield records are synthetically modeled to capture regional climate profiles, warming trends, and heat/drought penalties.

| Column | Type | Description |
| :--- | :--- | :--- |
| `year` | Integer | Observation year (`2009–2024`) |
| `division` | Categorical | Administrative division (`Dhaka`, `Chittagong`, `Rajshahi`, `Rangpur`, `Khulna`, `Barishal`, `Sylhet`, `Mymensingh`) |
| `division_id` | Integer | Numeric division index (`0–7`) |
| `crop` | Categorical | Crop name (`Aus Rice`, `Aman Rice`, `Boro Rice`, `Wheat`, `Potato`, `Jute`) |
| `crop_season` | Categorical | Cropping season (`Kharif-1`, `Kharif-2`, `Rabi`) |
| `temp_max_mean` | Float | Mean daily maximum temperature (°C) |
| `temp_min_mean` | Float | Mean daily minimum temperature (°C) |
| `temp_mean` | Float | Mean seasonal temperature (°C) |
| `rainfall_total_mm` | Float | Total seasonal rainfall (mm) |
| `rainfall_days` | Integer | Number of rainy days |
| `humidity_mean` | Float | Mean relative humidity (%) |
| `sunshine_hours_mean` | Float | Mean daily sunshine duration (hours) |
| `solar_radiation_mj` | Float | Mean solar radiation ($\text{MJ/m}^2/\text{day}$) |
| `wind_speed_ms` | Float | Mean wind speed (m/s) |
| `gdd` | Float | Growing Degree Days |
| `spi_3month` | Float | 3-month Standardized Precipitation Index |
| `heat_stress_days` | Integer | Days exceeding heat-stress threshold ($T_{\max} \ge 35^\circ\text{C}$) |
| `dry_spells_count` | Integer | Count of dry-spell events |
| `temp_anomaly` | Float | Temperature anomaly (°C) |
| `rainfall_anomaly_pct` | Float | Percentage rainfall anomaly (%) |
| `irrigated_area_pct` | Float | Irrigated area share (%) |
| `fertilizer_npk_kgha` | Float | NPK fertilizer application (kg/ha) |
| `hyv_adoption_pct` | Float | High-Yielding Variety adoption (%) |
| `yield_mt_ha` | Float (**Target**) | Crop yield in metric tons per hectare (MT/ha) |

---

## 2. National Integrated Dataset (`data/bangladesh_faostat_weather_integrated_15yr.csv`)
* **Rows:** 16 (`2009–2024`)
* **Crop Ground Truth:** Official UN FAOSTAT Bangladesh Rice records (`area_harvested_ha`, `production_tonnes`, `yield_kg_ha`, `yield_mt_ha`, `yield_5yr_ma_kg_ha`, `yield_climate_anomaly_kg_ha`, `yield_climate_anomaly_pct`).
* **Climate Indicators:** `tmax`, `tmin`, `rain`, `spi`, `heat_days`, `humidity`, `sunshine`, `temp_mean`, `temp_anomaly_degC`, `rainfall_anomaly_pct`, `annual_gdd`.
