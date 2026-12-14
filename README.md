# 💊 Pharma Demand IQ – Pharmaceutical Demand Forecasting & Inventory Optimization

An industry-oriented **Data Science & Machine Learning** platform for monthly pharmaceutical demand forecasting and inventory decision-support across **8 products** and **5 regions** (North, South, East, West, Central).

---

## 📌 Project Overview & Business Problem

Pharmaceutical supply chains require accurate monthly demand forecasts to prevent **stockouts** of critical medications while avoiding **excess inventory** and expiry risk.

**Pharma Demand IQ** upgrades the original SARIMAX + Prophet notebook workflow into a modular, leak-free multi-model forecasting and inventory optimization system:
- Evaluates **11 models (product-level)** and **10 models (regional-level)** across **Baseline**, **Statistical**, **Pooled Machine Learning**, and **Validation-Weighted Ensemble** families.
- Enforces strict **chronological Train / Validation / Test splitting**, **month-grouped CV (`DateTimeSeriesSplit`)**, and **recursive multi-step ML forecasting** (zero future data leakage).
- Benchmarks both **Product-level (aggregated)** and **Regional-level (product × region)** demand using business-oriented metrics (**WAPE**, **MAE**, **RMSE**, **MAPE**, **sMAPE**, **R²**).
- Translates demand forecasts into actionable **Safety Stock**, **Reorder Point (ROP)**, **Order-Up-To Targets**, and **Stockout / Excess Risk** indicators without fabricating unavailable stock levels, lead times, or costs.

---

## 🏗️ Architecture & Workflow

```text
pharma-demand-forecasting-main/
├── data/
│   ├── raw/                        # Original untouched CSV datasets
│   └── processed/                  # Leaderboards, test predictions, feature importance
├── artifacts/
│   └── models/                     # Generated locally by model_training.py (gitignored)
├── models/
│   ├── baseline_models.py          # Naive, Seasonal Naive, Moving Average (3M)
│   ├── statistical_models.py       # SARIMAX, Holt-Winters, Prophet
│   ├── ml_models.py                # Pooled Ridge, RF, XGBoost, LightGBM + DateTimeSeriesSplit
│   ├── model_evaluation.py         # WAPE, MAE, RMSE, MAPE, sMAPE, R², residuals
│   ├── ensemble.py                 # Validation-weighted SLSQP ensemble
│   └── model_training.py           # Chronological Train/Val/Test pipeline
├── forecasting/
│   └── forecast_engine.py          # Multi-step forecasting + honest 80% intervals
├── inventory/
│   └── inventory_optimizer.py      # Safety Stock, ROP, Replenishment & Risk
├── dashboard/
│   └── app.py                      # 6-tab Streamlit application
├── notebooks/                      # Preserved original EDA & modeling notebooks
├── reports/figures/                # Preserved EDA & evaluation figures
├── tests/
│   └── test_pipeline.py            # 9 unit tests (leakage, metrics, forecasting, inventory)
├── .gitignore
├── requirements.txt
└── README.md
```

---

## 📊 Dataset Description

The original pharmaceutical datasets are preserved intact in `data/raw/`:
- `data/raw/aggregated_monthly_sales.csv`: **288 rows** (8 products × 36 months, `2022-01-01` to `2024-12-01`). Target: `total_units_sold`.
- `data/raw/synthetic_sales_data.csv`: **1,440 rows** (8 products × 5 regions × 36 months, `2022-01-01` to `2024-12-01`). Target: `units_sold`.

| Column | Description |
|---|---|
| `product_name` | 8 pharmaceutical products across 4 therapeutic categories |
| `category` | Anxiolytic, Antidepressant, Antipsychotic, Psychotropic |
| `region` | North, South, East, West, Central |
| `units_sold` / `total_units_sold` | Monthly units sold (target variable) |
| `revenue_inr` / `total_revenue_inr` | Monthly revenue in INR |
| `stockout_flag` / `stockout_count` | Historical stockout indicator |

---

## 🔬 Multi-Model Training & Ensemble Methodology

### Chronological Splits (Zero Data Leakage)
- **Train (`2022-01` to `2023-12`, 24 months):** Model fitting and hyperparameter tuning using `DateTimeSeriesSplit` (expanding-window CV grouped strictly by unique month so no month is split across train/val folds).
- **Validation (`2024-01` to `2024-06`, 6 months):** Out-of-sample model selection and ensemble weight optimization.
- **Test Holdout (`2024-07` to `2024-12`, 6 months):** Untouched during tuning/selection; used for final unbiased evaluation after refitting on Train+Val.

### Causal Feature Engineering & Recursive Forecasting
Pooled ML models (`Ridge`, `Random_Forest`, `XGBoost`, `LightGBM`) learn shared dynamics across all products/regions using:
- **Categorical features:** `product_name`, `category`, and `region` (regional level).
- **Calendar features:** `month`, `quarter`, `month_sin`, `month_cos`, `is_q4`, `is_winter`, `is_diwali_month`, `time_idx`.
- **Strictly causal lag & rolling features:** `lag_1`, `lag_2`, `lag_3`, `lag_6`, `lag_12`, `rolling_mean_3`, `rolling_std_3`, `rolling_mean_6`, `rolling_mean_12`, `ewm_mean_3`, `diff_1`.
- Multi-step forecasting feeds each step's prediction back into the lag/rolling buffer recursively rather than using future actuals.

### Validation-Weighted Ensemble
Non-negative weights summing to 1 are fitted via SLSQP strictly on **Validation** predictions for the top-3 models, and retained only if the ensemble improves Validation WAPE over the best single model:
- **Product-Level Validation:** `Weighted_Ensemble` (`Holt_Winters`: 74.47%, `Random_Forest`: 20.23%, `SARIMAX`: 5.30%) achieved **2.965% WAPE** vs. `Holt_Winters` **3.070% WAPE**.
- **Regional-Level Validation:** `Weighted_Ensemble` (`Ridge`: 60.91%, `Random_Forest`: 27.98%, `XGBoost`: 11.11%) achieved **6.845% WAPE** vs. `Ridge` **7.283% WAPE**.

---

## 📈 Model Comparison & Actual Results (Test Holdout: Jul–Dec 2024)

Results below are directly from the latest clean-state run of `python models/model_training.py`.

### 1. Product-Level Test Leaderboard (48 observations: 8 products × 6 months)
**Best test model:** `Holt_Winters` (**3.722% WAPE**, MAE **43.814**, RMSE **55.745**, R² **0.9831**)

| Rank | Model | WAPE (%) | MAE | RMSE | MAPE (%) | sMAPE (%) | R² |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | **Holt_Winters** | **3.722** | **43.814** | **55.745** | **3.775** | **3.820** | **0.9831** |
| 2 | Ridge | 3.962 | 46.639 | 60.337 | 4.139 | 4.190 | 0.9802 |
| 3 | Weighted_Ensemble | 4.291 | 50.510 | 64.554 | 4.285 | 4.296 | 0.9774 |
| 4 | Seasonal_Naive | 5.836 | 68.688 | 90.951 | 5.805 | 6.044 | 0.9551 |
| 5 | Random_Forest | 6.603 | 77.717 | 112.621 | 6.021 | 5.888 | 0.9311 |
| 6 | LightGBM | 6.804 | 80.092 | 138.700 | 6.023 | 5.729 | 0.8955 |
| 7 | XGBoost | 7.558 | 88.958 | 131.680 | 6.517 | 6.300 | 0.9058 |
| 8 | Moving_Average_3M | 9.053 | 106.557 | 184.489 | 7.744 | 7.760 | 0.8151 |
| 9 | Prophet | 9.781 | 115.127 | 163.373 | 9.198 | 9.275 | 0.8550 |
| 10 | Naive | 9.889 | 116.396 | 211.689 | 8.093 | 8.347 | 0.7565 |
| 11 | SARIMAX | 11.203 | 131.868 | 329.127 | 13.794 | 13.587 | 0.4115 |

### 2. Regional-Level Test Leaderboard (240 observations: 40 product-region series × 6 months)
**Best test model:** `Holt_Winters` (**7.994% WAPE**, MAE **18.818**, RMSE **24.973**, R² **0.9560**)

| Rank | Model | WAPE (%) | MAE | RMSE | MAPE (%) | sMAPE (%) | R² |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | **Holt_Winters** | **7.994** | **18.818** | **24.973** | 8.569 | 8.617 | **0.9560** |
| 2 | Random_Forest | 8.266 | 19.459 | 28.676 | **8.259** | **8.222** | 0.9420 |
| 3 | Weighted_Ensemble | 8.371 | 19.708 | 29.212 | 8.352 | 8.361 | 0.9398 |
| 4 | LightGBM | 8.377 | 19.720 | 28.818 | 8.497 | 8.393 | 0.9415 |
| 5 | XGBoost | 8.663 | 20.393 | 31.046 | 8.587 | 8.473 | 0.9321 |
| 6 | Ridge | 8.955 | 21.080 | 30.537 | 9.297 | 9.374 | 0.9343 |
| 7 | Seasonal_Naive | 9.117 | 21.462 | 29.282 | 9.301 | 9.709 | 0.9396 |
| 8 | Moving_Average_3M | 11.525 | 27.132 | 43.812 | 11.067 | 10.884 | 0.8647 |
| 9 | Naive | 13.198 | 31.071 | 50.793 | 12.041 | 12.141 | 0.8181 |
| 10 | SARIMAX | 19.456 | 45.801 | 115.986 | 22.153 | 20.983 | 0.0517 |

### Key Takeaways & Limitations
- **Ensemble vs. Single Model Generalization:** Although `Weighted_Ensemble` beat the best single model on Validation for both levels (`2.965%` vs `3.070%` product; `6.845%` vs `7.283%` regional), `Holt_Winters` achieved the lowest Test WAPE on both product-level (`3.722%`) and regional-level (`7.994%`). This illustrates why ensembles selected on short validation windows must always be checked on untouched holdout test data.
- **Small Sample Size Limitation:** With 36 monthly observations per series (24 train / 6 validation / 6 test), the product-level test set contains only **48 observations** (8 products × 6 months), so small ranking differences between top models should be interpreted cautiously.
- **Regional Prophet Omission:** To keep benchmark runtime practical on Windows, `Prophet` is evaluated across the 8 product-level series but excluded from the 40-series regional benchmark. It remains available on-demand in the Forecasting Studio for individual regional series.

---

## 📦 Inventory Optimization & Streamlit Dashboard

### Inventory Optimization
Using forecasted monthly demand ($\hat{D}$) and out-of-sample residual/historical variability ($\sigma$), with configurable **lead time** and **service level (90%–99%)**:
- **Lead-Time Demand:** $\hat{D}_{\text{avg}} \times L$
- **Safety Stock:** $z_{\alpha} \cdot \sigma \cdot \sqrt{L}$
- **Reorder Point (ROP):** $\text{Lead-Time Demand} + \text{Safety Stock}$
- **Order-Up-To Target:** $\text{ROP} + \hat{D}_{\text{avg}}$ (1-month review cycle)
- **Suggested Replenishment Quantity:** Calculated only when Current On-Hand Stock is supplied by the user (never fabricated).

### 6-Tab Streamlit Dashboard (`dashboard/app.py`)
1. **Executive Overview:** Portfolio KPIs, active scope forecast, best-performing models, and total demand trend.
2. **Demand Analytics:** Historical trend, product-wise demand, regional share, seasonality heatmap, and CoV% volatility with stockouts.
3. **Model Training & Comparison:** Retrain trigger, chronological split details, Validation & Test leaderboards, ensemble decision banner, WAPE bar chart, and actual-vs-predicted comparison.
4. **Forecasting Studio:** Product/region/horizon/model selectors, `Auto (Best Model)` option, honest 80% intervals (omitted for deterministic baselines without intervals), and CSV export.
5. **Inventory Optimization:** Configurable lead time, service level, optional current stock, control thresholds, risk indicators, and documented assumptions.
6. **Model Insights:** Feature importance for pooled ML models, residual distributions, and product/region performance breakdowns.

---

## 🚀 Installation & Execution Instructions

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Generate Model Artifacts & Leaderboards
Trained `.joblib` model bundles (`artifacts/models/`) are **not committed** to keep the repository lightweight. Generate them locally by running:
```bash
python models/model_training.py
```

### 3. Run Unit Tests
```bash
pytest tests/test_pipeline.py -v
```

### 4. Launch the Streamlit Dashboard
```bash
streamlit run dashboard/app.py
```
