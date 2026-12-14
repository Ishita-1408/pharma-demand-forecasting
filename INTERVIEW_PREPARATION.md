# Pharma Demand IQ – Technical Interview Preparation Guide

> **Repository:** https://github.com/Ishita-1408/pharma-demand-forecasting  
> **Project Title:** Pharma Demand IQ – Pharmaceutical Demand Forecasting & Inventory Optimization  
> **Scope Note:** Every metric, feature name, formula, split date, and technical detail in this guide is grounded strictly in the actual repository code, CSVs, notebooks, `artifacts/models/training_metadata.json`, and verified test/training runs. Anything not built or not in the dataset is explicitly marked **Not implemented**, **Not available in the dataset**, or **Future improvement**.

---

## Table of Contents

1. [Project Overview](#section-1-project-overview)
2. [Dataset Understanding](#section-2-dataset-understanding)
3. [Exploratory Data Analysis](#section-3-exploratory-data-analysis)
4. [Feature Engineering](#section-4-feature-engineering)
5. [Forecasting Models](#section-5-forecasting-models)
6. [Multi-Model Training and Validation](#section-6-multi-model-training-and-validation)
7. [Ensemble Forecasting](#section-7-ensemble-forecasting)
8. [Model Evaluation Metrics](#section-8-model-evaluation-metrics)
9. [Actual Project Results](#section-9-actual-project-results)
10. [Recursive Forecasting](#section-10-recursive-forecasting)
11. [Inventory Optimization](#section-11-inventory-optimization)
12. [Streamlit Dashboard](#section-12-streamlit-dashboard)
13. [Python and Libraries](#section-13-python-and-libraries)
14. [Testing and Software Engineering](#section-14-testing-and-software-engineering)
15. [Project Challenges and Decisions](#section-15-project-challenges-and-decisions)
16. [Rapid-Fire Interview Questions (42 Questions)](#section-16-rapid-fire-interview-questions)
17. [Project Defense Questions](#section-17-project-defense-questions)
18. [Interview Answer Cheat Sheet](#section-18-interview-answer-cheat-sheet)

---

## Section 1: Project Overview

### 30-Second Pitch
"Pharma Demand IQ is an end-to-end pharmaceutical demand forecasting and inventory decision-support system built in Python and Streamlit. It uses 36 months of monthly sales data across 8 products and 5 Indian regions to compare 11 forecasting approaches at product level and 10 at regional level—spanning baselines, statistical models like Holt-Winters, SARIMAX, and Prophet, pooled ML models like Ridge, Random Forest, XGBoost, and LightGBM, and a validation-weighted ensemble. On the untouched 6-month test holdout, Holt-Winters achieved the best WAPE at both product level (3.722%) and regional level (7.994%). The forecasts feed into a configurable inventory optimizer that computes safety stock, reorder points, and stockout risk."

### 60-Second Pitch
"I originally built a notebook-based forecasting project using SARIMAX and Prophet on a synthetic pharmaceutical dataset of 8 products across 5 regions over 36 months. I upgraded it into **Pharma Demand IQ**, a modular, leak-free multi-model ML system. I separated data loading, feature engineering, training, evaluation, ensembling, forecasting, and inventory optimization into reusable Python modules with 9 passing unit tests. To handle short 36-month series without leakage, I used strict chronological train/validation/test splits (24/6/6 months), a custom month-grouped expanding-window splitter (`DateTimeSeriesSplit`) for tuning pooled ML models, and recursive multi-step forecasting. I evaluate models with WAPE, MAE, RMSE, MAPE, sMAPE, and R², optimize an SLSQP weighted ensemble strictly on validation predictions, and present everything in a 6-tab Streamlit dashboard with configurable inventory planning."

### 2-Minute Pitch
"Pharmaceutical distributors face a balancing act: ordering too little causes stockouts of essential medicines, while ordering too much ties up capital and increases expiry risk. My project, **Pharma Demand IQ**, tackles this problem on 36 months (Jan 2022 – Dec 2024) of monthly synthetic pharmaceutical sales across 8 products, 4 therapeutic categories, and 5 regions (North, South, East, West, Central).

Instead of stopping at a single model or notebook, I built a structured multi-model pipeline comparing:
- **3 Baselines:** `Naive`, `Seasonal_Naive`, `Moving_Average_3M`
- **3 Statistical Models:** `SARIMAX`, `Holt_Winters`, `Prophet` (Prophet evaluated on product level; available on-demand for regional series)
- **4 Pooled Global ML Models:** `Ridge`, `Random_Forest`, `XGBoost`, `LightGBM`
- **1 Validation-Weighted Ensemble:** SLSQP optimization over the top 3 validation models

Every split is strictly chronological: **Train** (`2022-01` to `2023-12`), **Validation** (`2024-01` to `2024-06`), and **Test** (`2024-07` to `2024-12`). All lag and rolling features are strictly causal, ML models use recursive forecasting to avoid peeking at future actuals, and hyperparameter tuning uses `DateTimeSeriesSplit` so all products/regions in the same month stay together in one fold.

Interestingly, while the `Weighted_Ensemble` won Validation on both levels (2.965% vs. 3.070% product WAPE; 6.845% vs. 7.283% regional WAPE), `Holt_Winters` generalized best on the untouched Test holdout at both product level (3.722% WAPE, R² 0.9831) and regional level (7.994% WAPE, R² 0.9560). That's a great real lesson on why ensembles tuned on short validation windows must still be checked on held-out test data. Finally, the forecasts power an inventory optimization module and a 6-tab Streamlit dashboard."

### Core Overview Q&A

**Question:** What makes this project different from a basic forecasting notebook?  
**Short answer:** It replaces ad-hoc single-model notebooks with a modular, leak-free, testable multi-model pipeline connected to inventory optimization and an interactive dashboard.  
**How it works in my project:** Code is split across `models/`, `forecasting/`, `inventory/`, `dashboard/app.py`, and `tests/test_pipeline.py`. It evaluates both product-level and regional-level series, uses strict chronological Train/Val/Test splits, saves trained ML bundles with `joblib`, and verifies leakage/metrics/inventory logic via 9 `pytest` unit tests.  
**Possible follow-up:** What are the project's current limitations?  
**Answer:** It uses synthetic data (not real distributor sales), has only 36 monthly observations per series (48 product-level test observations), does not have real supplier lead times or unit procurement/holding costs, and is not deployed as a live production API with automated retraining/monitoring (**Not implemented**).

---

## Section 2: Dataset Understanding

### Verified Dataset Statistics

| Property | Regional Dataset (`data/raw/synthetic_sales_data.csv`) | Aggregated Dataset (`data/raw/aggregated_monthly_sales.csv`) |
|---|---|---|
| Rows × Columns | 1,440 × 17 | 288 × 14 |
| Time Span | `2022-01-01` to `2024-12-01` (36 months) | `2022-01-01` to `2024-12-01` (36 months) |
| Granularity | Product × Region × Month (40 series) | Product × Month (8 series) |
| Products / Regions | 8 products / 5 regions | 8 products / aggregated across regions |
| Target Variable | `units_sold` | `total_units_sold` |
| Target Range (min / max / mean) | 59 / 753 / 230.33 | 591 / 2,434 / 1,151.63 |
| Total Units (3 years) | 331,669 | 331,669 |
| Total Revenue (3 years, INR) | ₹1,440,909.0 | ₹1,440,909.0 |
| Zero-Demand Observations | 0 | 0 |
| Duplicate Rows | 0 | 0 |
| Raw Missing Values | `lag_1_units`: 40, `lag_3_units`: 120, `rolling_avg_3`: 80 | `lag_1_total`: 8, `lag_3_total`: 24, `rolling_avg_3`: 16 |
| Recorded Stockout Events | 2 (`Quetinil-100`, Central: Oct 2022 & May 2023) | 2 (sum of `stockout_count`) |

### Product Breakdown (3-Year Aggregated Totals)

| Product | Category | 3-Yr Units | 3-Yr Revenue (INR) | Monthly Mean | CoV (%) |
|---|---|---:|---:|---:|---:|
| `Escitab-10` | Antidepressant | 68,768 | 275,072.0 | 1,910.2 | 16.40% |
| `Fluox-20` | Antidepressant | 57,434 | 201,019.0 | 1,595.4 | 8.90% |
| `Psychoril-25` | Psychotropic | 45,822 | 192,452.4 | 1,272.8 | 6.32% |
| `Alprazone-0.25` | Anxiolytic | 41,763 | 121,112.7 | 1,160.1 | 8.00% |
| `Clonazap-0.5` | Psychotropic | 36,137 | 137,320.6 | 1,003.8 | 7.76% |
| `Lithosun-SR` | Psychotropic | 30,473 | 155,412.3 | 846.5 | 7.44% |
| `Risperidon-2` | Antipsychotic | 26,596 | 180,852.8 | 738.8 | 7.93% |
| `Quetinil-100` | Antipsychotic | 24,676 | 177,667.2 | 685.4 | 7.19% |

### Regional Breakdown (3-Year Totals)

| Region | Total Units | Share (%) |
|---|---:|---:|
| North | 99,735 | 30.07% |
| South | 72,457 | 21.85% |
| West | 66,303 | 19.99% |
| East | 59,902 | 18.06% |
| Central | 33,272 | 10.03% |

### Dataset Q&A

**Question:** Why is the dataset synthetic, and how does that affect generalization?  
**Short answer:** Synthetic data models realistic pharma patterns cleanly, but it cannot capture real-world supply disruptions, prescription policy shifts, or competitor launches.  
**How it works in my project:** Both raw CSVs are synthetic (as documented in `README.md` and `notebooks/01_EDA.ipynb`). There are no real pharmaceutical company sales records, and I never present it as real sales. It lets me demonstrate end-to-end ML engineering and evaluation cleanly, while recognizing that metrics would likely be noisier on real distributor data.  
**Possible follow-up:** How did you handle missing values in the raw data?  
**Answer:** The only missing values in the raw CSVs are expected NaNs in pre-computed lag/rolling columns at the start of each series (e.g., 40 rows for `lag_1_units` = 1 row × 40 series). In the new ML pipeline (`models/ml_models.py`), I ignore the pre-computed CSV lags and recompute lags causally, dropping only the first row per series (`lag_1.isna()`) and fitting `SimpleImputer(strategy="median")` inside the scikit-learn pipeline on training folds only. (In the older `02_Preprocessing.ipynb`, missing lags were filled using full-series median, which is why I deliberately avoided reusing that in the upgraded ML pipeline.)

**Question:** Why did you choose monthly granularity?  
**Short answer:** Monthly granularity aligns with standard pharmaceutical procurement cycles and matches the dataset's native resolution.  
**How it works in my project:** Both CSVs are already monthly (`freq="MS"`, 36 periods from Jan 2022 to Dec 2024). Daily or weekly data is **Not available in the dataset**.

---

## Section 3: Exploratory Data Analysis

The original EDA is preserved in `notebooks/01_EDA.ipynb` and `notebooks/02_Preprocessing.ipynb`, generating figures in `reports/figures/`:
- **Trends & Product Demand:** Total portfolio demand shows an upward trend across 2022–2024. `Escitab-10` has the highest volume (68,768 units) and revenue (₹275,072), while `Quetinil-100` has the lowest volume (24,676 units).
- **Regional Patterns:** North accounts for 30.07% of total units sold (99,735 units), while Central accounts for the smallest share at 10.03% (33,272 units).
- **Seasonality:** The README and notebooks highlight winter peaks (Nov–Feb) for antidepressants (`Escitab-10`, `Fluox-20`), Q4 hospital restocking (Nov–Dec), and an October Diwali dip.
- **Demand Volatility (CoV %):** `Escitab-10` has the highest Coefficient of Variation (16.40%), followed by `Fluox-20` (8.90%). `Psychoril-25` is the most stable (6.32%).
- **Stockouts:** Only 2 stockout events exist in the entire 3-year dataset—both for `Quetinil-100` in the Central region (October 2022 and May 2023).
- **Outliers & Stationarity (`02_Preprocessing.ipynb`):** IQR outlier detection and ADF stationarity testing (`adfuller`) plus ACF/PACF plots were run during preprocessing.

**Question:** How did EDA influence your modeling decisions?  
**Short answer:** Strong seasonality, upward trend, short 36-month history, and regional differences led me to combine seasonal statistical models with pooled ML models using cyclical and lag features.  
**How it works in my project:** Because there are only 36 months per series, complex deep learning models were avoided. I included seasonal encodings (`month_sin`, `month_cos`, `is_q4`, `is_winter`, `is_diwali_month`), `time_idx` for trend, and evaluated both product-level and regional-level forecasting.

---

## Section 4: Feature Engineering

All features in the upgraded ML pipeline (`models/ml_models.py`) are defined in `NUMERIC_FEATURES` (19 numeric features) plus categorical features (`product_name`, `category`, and `region` for regional level):

| Feature | Category | What It Means & Why It Helps | Simple Example |
|---|---|---|---|
| `lag_1`, `lag_2`, `lag_3` | Lag | Sales 1, 2, or 3 months ago; captures short-term momentum | Predicting Apr uses Mar (`lag_1`), Feb (`lag_2`), Jan (`lag_3`) |
| `lag_6`, `lag_12` | Lag | Sales 6 or 12 months ago; captures half-year & same-month-last-year seasonality | Predicting Dec 2024 uses Dec 2023 (`lag_12`) |
| `rolling_mean_3`, `rolling_mean_6`, `rolling_mean_12` | Rolling Mean | Average of past 3, 6, or 12 months (shifted by 1); smooths noise and tracks level | `rolling_mean_3` for Apr = mean(Jan, Feb, Mar) |
| `rolling_std_3` | Rolling Volatility | Std dev of past 3 months (shifted by 1, `fillna(0.0)`); captures recent volatility | Higher when recent 3 months fluctuated sharply |
| `ewm_mean_3` | Exponential Smoothing | Exponentially weighted mean (`span=3`, shifted by 1); weights recent months more than older ones | Recent demand spike lifts `ewm_mean_3` faster than `rolling_mean_3` |
| `diff_1` | Difference | `lag_1 - lag_2`; captures immediate month-over-month direction/acceleration | If Mar=120 and Feb=110, `diff_1 = +10` |
| `month`, `quarter` | Calendar | Integer month (1–12) and quarter (1–4) | October → `month=10, quarter=4` |
| `month_sin`, `month_cos` | Cyclical | `sin(2π·month/12)`, `cos(2π·month/12)`; lets models see Dec (12) is close to Jan (1) | Dec and Jan sit right next to each other on the unit circle |
| `is_q4`, `is_winter`, `is_diwali_month` | Domain Flags | Binary indicators for months `{10,11,12}`, `{11,12,1,2}`, and `{10}` | Captures Q4 restocking, winter spike, and October dip |
| `time_idx` | Trend | Months elapsed since `min_date` (`2022-01-01`) | `2022-01` → `0`, `2023-01` → `12`, `2024-12` → `35` |
| `product_name`, `category`, `region` | Categorical | One-hot encoded (`handle_unknown="ignore"`) so pooled models distinguish each series | `Escitab-10` learns a higher baseline intercept than `Quetinil-100` |

*Note:* `price` / `unit_price_inr` and `revenue_inr` are **not** used as ML features in `models/ml_models.py` (since `revenue_inr = units_sold × unit_price_inr` would leak the target!).

**Question:** How does your project prevent data leakage in feature engineering?  
**Short answer:** Every lag and rolling calculation uses `shift(1)` or earlier, preprocessing is fit only on training folds, and multi-step forecasts update lags recursively with predictions.  
**How it works in my project:** In `compute_causal_lag_features()`, `grp.shift(1)` is applied before rolling means, rolling std, and EWM. `SimpleImputer` and `StandardScaler` live inside a scikit-learn `Pipeline` fit only on training data/CV folds. During validation, test, and future forecasting, `recursive_forecast_ml()` appends predicted values to the history buffer instead of actuals.

---

## Section 5: Forecasting Models

Every model below is actually implemented and executed in the repository:

1. **Naive (`models/baseline_models.py`):** Repeats the last observed value for all future steps. Simple benchmark; ignores trend and seasonality. Product Test WAPE: `9.889%`; Regional: `13.198%`.
2. **Seasonal Naive (`models/baseline_models.py`):** Repeats the value from 12 months earlier (falls back to Naive if `< 12` points). Strong baseline for seasonal data. Product Test WAPE: `5.836%`; Regional: `9.117%`.
3. **Moving Average 3M (`models/baseline_models.py`):** Recursive mean of the trailing 3 months. Smooths noise but lags behind trends and misses seasonality. Product Test WAPE: `9.053%`; Regional: `11.525%`.
4. **SARIMAX (`models/statistical_models.py`):** Classical seasonal autoregressive integrated moving average. Tries `(1,1,1)(1,1,0,12)` first, with fallbacks `(1,1,0)(1,0,0,12)`, `(1,1,1)(0,0,0,0)`, `(0,1,1)(0,0,0,0)` if convergence fails or series `< 24` months. Provides analytical 80% CIs. Struggled on Test (Product WAPE: `11.203%`, Regional: `19.456%`) because fixed differencing/orders can overreact or destabilize on short 24–30 month series with multiplicative seasonality.
5. **Holt-Winters Exponential Smoothing (`models/statistical_models.py`):** State-space smoothing for level, trend, and 12-month seasonality. Tries additive damped trend with multiplicative seasonality first, then additive seasonality, then simpler fallbacks. Produces residual-based 80% intervals. **Best Test model at both levels:** Product WAPE `3.722%` (R² `0.9831`); Regional WAPE `7.994%` (R² `0.9560`).
6. **Prophet (`models/statistical_models.py`):** Additive/multiplicative decomposition with Indian holidays (`Diwali` and `Holi` windows). Uses `seasonality_mode="multiplicative"`, `yearly_seasonality=True`, `changepoint_prior_scale=0.05`, `seasonality_prior_scale=10`. Provides native 80% posterior intervals. Evaluated on product level (Test WAPE `9.781%`); excluded from the 40-series regional benchmark for runtime speed on Windows (available on-demand in Forecasting Studio).
7. **Ridge Regression (`models/ml_models.py`):** Pooled linear regression with L2 regularization (`alpha` tuned over `[0.1, 1, 10, 50, 100]`) and `StandardScaler`. Excels at extrapolating smooth linear trends on short series. Product Test WAPE: `3.962%` (#2); Regional: `8.955%` (#6).
8. **Random Forest (`models/ml_models.py`):** Pooled ensemble of bagged decision trees (`n_estimators`, `max_depth`, `min_samples_leaf` tuned). Good for nonlinear interactions; cannot extrapolate linear trends beyond training range. Product Test WAPE: `6.603%` (#5); Regional: `8.266%` (#2!).
9. **XGBoost (`models/ml_models.py`):** Pooled gradient-boosted trees (`n_estimators`, `max_depth`, `learning_rate` tuned). Strong on structured tabular data; same tree extrapolation limitation on short upward trends. Product Test WAPE: `7.558%` (#7); Regional: `8.663%` (#5).
10. **LightGBM (`models/ml_models.py`):** Pooled histogram-based gradient boosting (`n_estimators`, `max_depth`, `learning_rate`, `num_leaves` tuned). Fast on larger panels; can overfit small datasets. Product Test WAPE: `6.804%` (#6); Regional: `8.377%` (#4).
11. **Weighted Ensemble (`models/ensemble.py`):** SLSQP-optimized non-negative convex combination of the top-3 Validation models. Product Test WAPE: `4.291%` (#3); Regional: `8.371%` (#3).

**Not implemented:** Deep learning models (LSTM, TFT, Transformers) and CatBoost.

---

## Section 6: Multi-Model Training and Validation

- **Chronological Split Dates (`models/model_training.py`):**
  - **Train:** `2022-01-01` to `2023-12-01` (24 months)
  - **Validation:** `2024-01-01` to `2024-06-01` (6 months)
  - **Test Holdout:** `2024-07-01` to `2024-12-01` (6 months)
- **Workflow:**
  1. Pooled ML models are tuned with `GridSearchCV` + `DateTimeSeriesSplit` on **Train only**.
  2. All models predict **Validation** (6-month recursive horizon for ML).
  3. Ensemble weights are fitted via SLSQP on **Validation** predictions only.
  4. Models are refit on **Train + Validation** (30 months) and evaluated on untouched **Test** (6 months).
  5. Final ML models for future forecasting are refit on all 36 months and serialized via `joblib` to `artifacts/models/product_ml_bundle.joblib` and `artifacts/models/regional_ml_bundle.joblib`.

**Question:** Why did you write a custom `DateTimeSeriesSplit` instead of using scikit-learn's `TimeSeriesSplit`?  
**Short answer:** Standard `TimeSeriesSplit` splits by row index, which can split products from the *same month* across training and validation folds in pooled panel data.  
**How it works in my project:** In `models/ml_models.py`, `DateTimeSeriesSplit` extracts `unique_dates = np.sort(self.dates.unique())` and assigns every product/region row from a given date strictly to either `train_idx` or `val_idx`, with `max(train_dates) < min(val_dates)`.  
**Possible follow-up:** Why not use a random 80/20 split?  
**Answer:** Random splitting breaks temporal order—the model would train on future months (e.g., Dec 2024) to predict past months (e.g., Jan 2024), causing severe data leakage and unrealistically optimistic accuracy.

**Question:** Why pooled ML models instead of separate ML models per product?  
**Short answer:** Each individual product has only 24–30 training months, which is far too small for Random Forest, XGBoost, or LightGBM.  
**How it works in my project:** Pooling all 8 products gives 184–280 training rows; pooling all 40 product-region series gives 920–1,400 training rows. Statistical models (`SARIMAX`, `Holt_Winters`, `Prophet`) are fit per series because they are designed for single time series.

---

## Section 7: Ensemble Forecasting

**Question:** What is weighted ensemble forecasting?  
**Short answer:** A technique that combines predictions from multiple models using weights to reduce variance and balance individual model strengths.  
**How it works in my project:** In `models/ensemble.py`, `fit_ensemble_weights()` takes the top 3 models from the **Validation** leaderboard and uses `scipy.optimize.minimize(..., method="SLSQP")` to find weights minimizing Validation WAPE, subject to:
- **Non-negative:** `0 ≤ w_i ≤ 1` (prevents unstable canceling/negative forecasts).
- **Sum to one:** `Σ w_i = 1` (convex combination preserves scale).
- **Initialization:** Inverse-WAPE weights.
- **Retention rule:** Retained only if `ensemble_val_wape < best_single_val_wape`.

Actual weights from `artifacts/models/training_metadata.json`:
- **Product-Level:** `Holt_Winters: 0.7447`, `Random_Forest: 0.2023`, `SARIMAX: 0.0530` (Validation WAPE **2.965%** vs. `Holt_Winters` **3.070%** → retained).
- **Regional-Level:** `Ridge: 0.6091`, `Random_Forest: 0.2798`, `XGBoost: 0.1111` (Validation WAPE **6.845%** vs. `Ridge` **7.283%** → retained).

**Possible follow-up:** Why did the ensemble beat the best single model on Validation, yet finish 3rd on Test at both levels?  
**Answer:** Validation only covers 6 months (`2024-01` to `2024-06`, H1 including winter/Q1-Q2), whereas Test covers `2024-07` to `2024-12` (H2 including the October Diwali dip and Q4 restocking). Weights tuned on H1 (e.g., putting 20% on `Random_Forest` and 5% on `SARIMAX` at product level) slightly overfit that short 6-month window compared to pure `Holt_Winters` in H2.

---

## Section 8: Model Evaluation Metrics

Implemented in `models/model_evaluation.py` (`compute_metrics()`), clipping negative demand predictions to `0.0`:

| Metric | Formula | Direction | Why It Matters / Limitations |
|---|---|---|---|
| **MAE** | $\frac{1}{n}\sum \|y_i - \hat{y}_i\|$ | Lower is better | Easy to interpret in unit counts; scale-dependent. |
| **RMSE** | $\sqrt{\frac{1}{n}\sum (y_i - \hat{y}_i)^2}$ | Lower is better | Penalizes large forecast misses more heavily; scale-dependent. |
| **MAPE** | $\frac{100}{n}\sum \left\|\frac{y_i - \hat{y}_i}{y_i}\right\|$ | Lower is better | Percentage error; explodes or divides by zero when `y_i = 0`. Masked to `y_true != 0` in code. |
| **sMAPE** | $\frac{100}{n}\sum \frac{2\|y_i - \hat{y}_i\|}{\|y_i\| + \|\hat{y}_i\|}$ | Lower is better | Bounded percentage error; handles `0/0` pairs safely in code. |
| **WAPE** | $100 \times \frac{\sum \|y_i - \hat{y}_i\|}{\sum \|y_i\|}$ | Lower is better | **Primary ranking metric.** Volume-weighted so high-volume SKUs matter proportionally and zero-demand rows don't blow up individual percentages. |
| **R²** | $1 - \frac{\sum (y_i - \hat{y}_i)^2}{\sum (y_i - \bar{y})^2}$ | Higher is better (max 1.0) | Measures variance explained relative to mean baseline; returns `NaN` if variance is 0 or `n < 2`. |

**Simple Example (Why WAPE > MAPE in business):** If Product A sells 1,000 units (off by 50 = 5%) and Product B sells 10 units (off by 5 = 50%), MAPE says average error is `27.5%`, while WAPE says `55 / 1,010 = 5.45%`—reflecting actual inventory volume impact.

---

## Section 9: Actual Project Results

All numbers below come directly from the latest clean-state run (`data/processed/*_leaderboard.csv` and `artifacts/models/training_metadata.json`).

### 1. Product-Level Validation Leaderboard (48 obs: Jan–Jun 2024)

| Rank | Model | WAPE (%) | MAE | RMSE | MAPE (%) | sMAPE (%) | R² |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | `Weighted_Ensemble` | **2.965** | 36.628 | 48.534 | 3.089 | 3.086 | 0.9883 |
| 2 | `Holt_Winters` | 3.070 | 37.922 | 49.060 | 3.297 | 3.292 | 0.9880 |
| 3 | `Random_Forest` | 3.850 | 47.559 | 63.858 | 3.533 | 3.569 | 0.9798 |
| 4 | `SARIMAX` | 4.127 | 50.980 | 63.787 | 4.441 | 4.393 | 0.9798 |
| 5 | `Ridge` | 4.257 | 52.588 | 69.314 | 4.189 | 4.143 | 0.9761 |
| 6 | `XGBoost` | 4.463 | 55.131 | 72.189 | 4.177 | 4.199 | 0.9741 |
| 7 | `Seasonal_Naive` | 4.959 | 61.250 | 78.829 | 4.959 | 5.137 | 0.9691 |
| 8 | `Naive` | 6.171 | 76.229 | 128.117 | 5.566 | 5.354 | 0.9185 |
| 9 | `Moving_Average_3M` | 7.313 | 90.335 | 138.026 | 6.348 | 6.354 | 0.9054 |
| 10 | `LightGBM` | 7.389 | 91.272 | 136.974 | 6.482 | 6.653 | 0.9068 |
| 11 | `Prophet` | 9.339 | 115.350 | 149.506 | 9.236 | 9.360 | 0.8890 |

### 2. Product-Level Test Holdout Leaderboard (48 obs: Jul–Dec 2024) — Best Test: `Holt_Winters`

| Rank | Model | WAPE (%) | MAE | RMSE | MAPE (%) | sMAPE (%) | R² |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | `Holt_Winters` | **3.722** | 43.814 | 55.745 | 3.775 | 3.820 | 0.9831 |
| 2 | `Ridge` | 3.962 | 46.639 | 60.337 | 4.139 | 4.190 | 0.9802 |
| 3 | `Weighted_Ensemble` | 4.291 | 50.510 | 64.554 | 4.285 | 4.296 | 0.9774 |
| 4 | `Seasonal_Naive` | 5.836 | 68.688 | 90.951 | 5.805 | 6.044 | 0.9551 |
| 5 | `Random_Forest` | 6.603 | 77.717 | 112.621 | 6.021 | 5.888 | 0.9311 |
| 6 | `LightGBM` | 6.804 | 80.092 | 138.700 | 6.023 | 5.729 | 0.8955 |
| 7 | `XGBoost` | 7.558 | 88.958 | 131.680 | 6.517 | 6.300 | 0.9058 |
| 8 | `Moving_Average_3M` | 9.053 | 106.557 | 184.489 | 7.744 | 7.760 | 0.8151 |
| 9 | `Prophet` | 9.781 | 115.127 | 163.373 | 9.198 | 9.275 | 0.8550 |
| 10 | `Naive` | 9.889 | 116.396 | 211.689 | 8.093 | 8.347 | 0.7565 |
| 11 | `SARIMAX` | 11.203 | 131.868 | 329.127 | 13.794 | 13.587 | 0.4115 |

### 3. Regional-Level Validation Leaderboard (240 obs: Jan–Jun 2024)

| Rank | Model | WAPE (%) | MAE | RMSE | MAPE (%) | sMAPE (%) | R² |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | `Weighted_Ensemble` | **6.845** | 16.911 | 23.661 | 7.084 | 7.014 | 0.9630 |
| 2 | `Ridge` | 7.283 | 17.993 | 24.726 | 7.676 | 7.481 | 0.9596 |
| 3 | `Random_Forest` | 7.600 | 18.776 | 26.401 | 7.615 | 7.765 | 0.9539 |
| 4 | `XGBoost` | 7.641 | 18.876 | 27.331 | 7.472 | 7.604 | 0.9506 |
| 5 | `LightGBM` | 7.744 | 19.130 | 26.906 | 7.505 | 7.562 | 0.9521 |
| 6 | `Holt_Winters` | 8.173 | 20.191 | 26.655 | 8.416 | 8.443 | 0.9530 |
| 7 | `Naive` | 9.059 | 22.379 | 33.650 | 9.298 | 8.957 | 0.9251 |
| 8 | `Seasonal_Naive` | 9.165 | 22.642 | 30.146 | 9.289 | 9.677 | 0.9399 |
| 9 | `Moving_Average_3M` | 9.509 | 23.491 | 34.845 | 9.035 | 9.119 | 0.9197 |
| 10 | `SARIMAX` | 10.640 | 26.285 | 36.191 | 10.956 | 10.947 | 0.9134 |

### 4. Regional-Level Test Holdout Leaderboard (240 obs: Jul–Dec 2024) — Best Test: `Holt_Winters`

| Rank | Model | WAPE (%) | MAE | RMSE | MAPE (%) | sMAPE (%) | R² |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | `Holt_Winters` | **7.994** | 18.818 | 24.973 | 8.569 | 8.617 | 0.9560 |
| 2 | `Random_Forest` | 8.266 | 19.459 | 28.676 | 8.259 | 8.222 | 0.9420 |
| 3 | `Weighted_Ensemble` | 8.371 | 19.708 | 29.212 | 8.352 | 8.361 | 0.9398 |
| 4 | `LightGBM` | 8.377 | 19.720 | 28.818 | 8.497 | 8.393 | 0.9415 |
| 5 | `XGBoost` | 8.663 | 20.393 | 31.046 | 8.587 | 8.473 | 0.9321 |
| 6 | `Ridge` | 8.955 | 21.080 | 30.537 | 9.297 | 9.374 | 0.9343 |
| 7 | `Seasonal_Naive` | 9.117 | 21.462 | 29.282 | 9.301 | 9.709 | 0.9396 |
| 8 | `Moving_Average_3M` | 11.525 | 27.132 | 43.812 | 11.067 | 10.884 | 0.8647 |
| 9 | `Naive` | 13.198 | 31.071 | 50.793 | 12.041 | 12.141 | 0.8181 |
| 10 | `SARIMAX` | 19.456 | 45.801 | 115.986 | 22.153 | 20.983 | 0.0517 |

**Why did `Holt_Winters` and `Ridge` beat tree models at product level?** Product-level series have smooth growth and 12-month seasonality. Tree models (`Random_Forest`, `XGBoost`, `LightGBM`) predict averages of training leaves and **cannot extrapolate** upward trends above the maximum training value. Linear `Ridge` and damped-trend `Holt_Winters` extrapolate smoothly.

**Top Feature Importances (Product-Level Full-Data Models):**
- **Ridge:** `rolling_mean_12` (12.17%), `lag_1` (11.55%), `ewm_mean_3` (7.69%), `rolling_mean_3` (7.36%), `category_Antidepressant` (5.70%).
- **Random Forest:** `rolling_mean_12` (38.07%), `lag_1` (26.23%), `ewm_mean_3` (15.38%), `rolling_mean_6` (6.79%), `rolling_mean_3` (5.26%).

---

## Section 10: Recursive Forecasting

When predicting 3–12 months ahead with an ML model, you do **not** know next month's actual sales when building features for month +2 or +3.

In `models/ml_models.py` (`recursive_forecast_ml()`):
1. Start with a buffer of historical actuals `[..., y_Oct, y_Nov, y_Dec]`.
2. **Step 1 (Jan):** Build features using `lag_1 = y_Dec`, `rolling_mean_3 = mean(y_Oct, y_Nov, y_Dec)`. Predict `ŷ_Jan`. Append `ŷ_Jan` to buffer.
3. **Step 2 (Feb):** Build features using `lag_1 = ŷ_Jan`, `rolling_mean_3 = mean(y_Nov, y_Dec, ŷ_Jan)`. Predict `ŷ_Feb`. Append `ŷ_Feb`.
4. **Step 3 (Mar):** Build features using `lag_1 = ŷ_Feb`, `rolling_mean_3 = mean(y_Dec, ŷ_Jan, ŷ_Feb)`. Predict `ŷ_Mar`.

Error can accumulate over longer horizons, which is why empirical prediction intervals widen with `sqrt(step)` (`Z_80 * resid_std * sqrt(h)`).

---

## Section 11: Inventory Optimization

Implemented in `inventory/inventory_optimizer.py` (`compute_inventory_plan()`):

| Metric | Exact Code Formula | Source / Assumption |
|---|---|---|
| Avg Monthly Forecast ($\hat{D}_{\text{avg}}$) | `np.mean(forecast_df["forecast"])` | From selected forecast model |
| Demand Variability ($\sigma$) | `residual_std` if available (`>=3` test residuals), else historical `std` | Out-of-sample error or historical spread |
| Lead-Time Demand | $\hat{D}_{\text{avg}} \times L$ | $L = \text{lead\_time\_days} / 30$ (configurable; default 30 days) |
| Safety Stock | $z_{\alpha} \cdot \sigma \cdot \sqrt{L}$ | $z_{\alpha} = \text{norm.ppf}(\text{service\_level})$ (configurable; 90/95/98/99%, default 95%) |
| Reorder Point (ROP) | $\text{Lead-Time Demand} + \text{Safety Stock}$ | When to trigger a replenishment order |
| Order-Up-To Target | $\text{ROP} + \hat{D}_{\text{avg}}$ | Assumes 1-month review cycle |
| Suggested Replenishment Qty | $\max(0, \text{Target} - \text{Current Stock})$ if provided, else `None` | **Never fabricated** if user doesn't supply stock |
| Stockout Risk | With stock: High (`<= SS`), Medium (`<= ROP`), Low. Without stock: Elevated (historical stockouts or `CoV >= 15%`), Moderate (`CoV >= 8%`), Low. | Transparent rule-based tier |
| Excess Inventory Risk | With stock: High (`>= 4M` supply), Medium (`>= 2.5M`), Low. Without stock: Moderate if forecast `< 0.90 × hist_mean`, else Low. | Transparent rule-based tier |

**Not available in the dataset:** Supplier lead times, procurement/unit costs, holding costs, expiry dates, and live current warehouse stock.

---

## Section 12: Streamlit Dashboard

Implemented in `dashboard/app.py` with **6 tabs** (`st.tabs`):
1. **Executive Overview:** Total products (8), regions (5), 3-yr units (331,669), revenue (₹1,440,909), best model, active scope forecast KPIs, test KPIs, and total portfolio demand area chart.
2. **Demand Analytics:** Historical trend line (respects product & region filter), product-wise demand bar chart, regional share donut chart, monthly seasonality heatmap, and CoV% volatility vs. historical stockouts.
3. **Model Training & Comparison:** **Train / Retrain All Models** button, split details, Product vs. Regional toggle, Validation & Test leaderboards, ensemble decision banner, WAPE bar chart, and Test actual-vs-predicted comparison.
4. **Forecasting Studio:** Product/Region/Horizon (3–12M)/Model selectors (`Auto (Best Model)` + all individual models + `Weighted_Ensemble`), Plotly forecast chart with 80% interval band (omitted automatically when `NaN` for baselines), table, and CSV download button.
5. **Inventory Optimization:** Uses sidebar configurable Lead Time (7–90 days), Service Level (90–99%), and optional Current On-Hand Stock checkbox; displays thresholds bar chart, risks, and explicit assumptions list.
6. **Model Insights:** Feature importance bar chart for pooled ML models, test residual histogram, product-wise WAPE pivot, and regional WAPE pivot.

**Caching:** `@st.cache_data` caches raw data, saved artifacts, and forecasts so dashboard refreshes do not retrain models. Verified via `AppTest`: **6 tabs, 0 exceptions, 0 errors** (only a deprecation notice for `use_container_width=True` on Streamlit 1.56).

---

## Section 13: Python and Libraries

All listed in `requirements.txt` and actually used in the codebase:
- **pandas / numpy:** Data loading, grouping, lag/rolling features, arrays.
- **scikit-learn:** `Pipeline`, `ColumnTransformer`, `SimpleImputer`, `StandardScaler`, `OneHotEncoder`, `Ridge`, `RandomForestRegressor`, `GridSearchCV`, metrics (`mean_absolute_error`, `mean_squared_error`, `r2_score`).
- **statsmodels:** `SARIMAX`, `ExponentialSmoothing` (Holt-Winters), `adfuller`, `plot_acf`, `plot_pacf`.
- **prophet:** Time-series forecasting with Indian holidays (`Diwali`, `Holi`).
- **xgboost / lightgbm:** Pooled gradient-boosted regression models.
- **scipy:** `scipy.optimize.minimize` (SLSQP ensemble weights) and `scipy.stats.norm.ppf` (service-level z-scores).
- **joblib:** Saving/loading trained ML bundles (`product_ml_bundle.joblib`, `regional_ml_bundle.joblib`).
- **streamlit / plotly:** 6-tab interactive dashboard and charts.
- **matplotlib / seaborn:** Used in preserved EDA/modeling notebooks.
- **pytest:** Automated unit testing (`tests/test_pipeline.py`).

---

## Section 14: Testing and Software Engineering

### Verified Unit Tests (`tests/test_pipeline.py`) — **9/9 Passed (6.30s)**
1. `test_chronological_split_no_overlap` — confirms 24/6/6 month split with strict date ordering.
2. `test_causal_lag_features_no_leakage` — verifies `lag_1`, `lag_3`, and `rolling_mean_3` use only past values.
3. `test_metrics_zero_demand_handling` — verifies safe MAPE/sMAPE/WAPE when actuals contain zeros.
4. `test_leaderboard_ranking` — confirms sorting by WAPE and `Rank` column.
5. `test_baseline_forecasts` — checks Naive, Seasonal Naive, and recursive Moving Average math.
6. `test_recursive_forecast_ml` — uses a dummy `lag_1 + 1` model to verify buffer updates recursively.
7. `test_inventory_optimizer_with_and_without_stock` — confirms `suggested_replenishment_qty` is `None` when stock is omitted and positive when stock is below target.
8. `test_date_time_series_split_no_same_month_leakage` — confirms zero month overlap in panel CV folds.
9. `test_baseline_no_fabricated_intervals` — verifies `Naive` returns `NaN` intervals (`"Not supported"`).

**Engineering practices:** Modular separation of concerns, `.gitignore` excluding large `.joblib` bundles and caches, graceful exception handling per series in training, secret scan clean, reproducible `RANDOM_STATE = 42`.  
**Not implemented:** CI/CD pipelines, Docker, MLflow, FastAPI backend, PostgreSQL, cloud deployment.

---

## Section 15: Project Challenges and Decisions

- **Most difficult challenge:** Preventing subtle panel data leakage during CV. Originally, scikit-learn's `TimeSeriesSplit` split rows by index, allowing the same month's products to appear in both train and val folds. Writing `DateTimeSeriesSplit` fixed this cleanly.
- **Why Prophet was slow regionally:** On Windows, cmdstanpy startup per series took ~20–35s on early fits, so running 80 regional fits would take far too long. Running Prophet on the 8 product series (and keeping it on-demand in Forecasting Studio) kept benchmark runtime practical (`7m12s` total).
- **Future improvements:** Obtain real multi-year distributor data; add supplier lead-time distributions and holding/expiry costs; implement cold-start handling for new products using category-level priors; add quantile regression / conformal prediction intervals for ML models; migrate `use_container_width=True` to `width="stretch"`.

---

## Section 16: Rapid-Fire Interview Questions

1. **What is WAPE?** Volume-weighted absolute error: `sum(|actual - pred|) / sum(|actual|) * 100`.
2. **Why not always use MAPE?** It blows up or divides by zero when actual demand is 0 or tiny.
3. **What is sMAPE?** Symmetric MAPE; divides by `(|y| + |ŷ|)/2` so it stays bounded.
4. **Difference between MAE and RMSE?** RMSE squares errors before averaging, penalizing big misses more heavily.
5. **Can R² be negative?** Yes, if predictions are worse than always predicting the mean.
6. **What is stationarity?** Constant mean, variance, and autocorrelation over time (checked via ADF test in `02_Preprocessing.ipynb`).
7. **What does `(1,1,1)(1,1,0,12)` mean in SARIMAX?** Non-seasonal AR=1, d=1, MA=1; seasonal AR=1, D=1, Q=0, period=12 months.
8. **What is Holt-Winters?** Triple exponential smoothing for level, trend, and seasonality.
9. **Additive vs. multiplicative seasonality?** Additive adds a constant seasonal amount; multiplicative scales seasonality proportionally with trend level.
10. **What is Prophet?** A decomposable time-series model (`trend + seasonality + holidays + error`).
11. **What is Ridge Regression?** Linear regression with L2 penalty (`α·Σw²`) to reduce overfitting and handle collinear lags.
12. **Why scale features for Ridge but not Random Forest?** Ridge penalizes coefficient magnitude; trees only split on thresholds.
13. **Why can't tree models extrapolate trends?** Leaf predictions are averages of seen training targets, bounded by training min/max.
14. **Bagging vs. Boosting?** Bagging (Random Forest) trains trees in parallel to reduce variance; boosting (XGBoost/LightGBM) trains sequentially to reduce bias.
15. **What is `handle_unknown="ignore"` in OneHotEncoder?** Outputs all zeros instead of crashing if an unseen category appears.
16. **What is data leakage?** Using information unavailable at prediction time during training, scaling, or feature creation.
17. **What is `shift(1)` doing?** Shifts the target down by 1 month so rolling/lag calculations only see past rows.
18. **Why use `month_sin` and `month_cos`?** Preserves circular continuity between December (12) and January (1).
19. **What is recursive forecasting?** Using step `t`'s prediction as an input lag for step `t+1`.
20. **What is the downside of recursive forecasting?** Errors compound as horizon increases.
21. **Direct vs. recursive multi-step forecasting?** Direct trains a separate model per horizon step; recursive uses one 1-step model repeatedly. (This project uses recursive.)
22. **What is SLSQP?** Sequential Least Squares Programming—an optimizer supporting bounds and equality constraints.
23. **Why constrain ensemble weights to sum to 1 and be `>= 0`?** Keeps the ensemble a convex combination inside the range of component predictions.
24. **Why tune ensemble weights on Validation and not Test?** Tuning on Test leaks holdout information and overstates performance.
25. **What is a pooled/global forecasting model?** One model trained across multiple series using categorical IDs to share patterns.
26. **What is Coefficient of Variation (CoV)?** `std / mean * 100`—measures relative demand volatility.
27. **What is safety stock?** Extra buffer inventory held against demand variability during replenishment lead time.
28. **How does doubling lead time affect safety stock?** Increases it by `√2 ≈ 1.41×` under the formula `z · σ · √L`.
29. **What is Reorder Point (ROP)?** `Lead-Time Demand + Safety Stock`—the inventory level that triggers a new order.
30. **What is cycle service level?** Probability of not stocking out during a replenishment cycle (95% → `z ≈ 1.645`).
31. **What is the order-up-to target here?** `ROP + 1 month average forecast` (assuming a 1-month review cycle).
32. **Why not fabricate current stock in inventory optimization?** Because real on-hand stock isn't in the dataset; guessing would mislead replenishment orders.
33. **What is `@st.cache_data` in Streamlit?** Caches function outputs in memory so widget changes/refreshes skip redundant work.
34. **What is `joblib` used for?** Efficient serialization of scikit-learn/XGBoost/LightGBM model pipelines containing NumPy arrays.
35. **Why keep `artifacts/models/*.joblib` in `.gitignore`?** Binary model bundles (~11 MB combined) bloat git history and can be regenerated deterministically via `model_training.py`.
36. **What is `TimeSeriesSplit` vs. `DateTimeSeriesSplit`?** Row-based vs. unique-month-grouped expanding-window CV.
37. **What is `AppTest` in Streamlit?** Streamlit's headless testing utility to execute an app and check for exceptions.
38. **What is an 80% prediction interval?** Range expected to contain the actual future demand ~80% of the time under model assumptions.
39. **Why return `NaN` intervals for `Naive`?** Deterministic baselines lack analytical uncertainty bounds; fabricating bands would mislead planners.
40. **How many observations are in the product test set?** 48 (8 products × 6 months: Jul–Dec 2024).
41. **How many observations are in the regional test set?** 240 (40 series × 6 months: Jul–Dec 2024).
42. **What is the difference between a forecasting model and a baseline?** Baselines (Naive, Seasonal Naive, MA) are simple sanity checks that ML/statistical models must beat to justify complexity.

---

## Section 17: Project Defense Questions

**Question:** Why is your dataset synthetic? Can it generalize to real pharma demand?  
**Answer:** It's synthetic because real company-level pharmaceutical sales are proprietary. I treat it honestly as a synthetic benchmark—it validates the engineering pipeline, leakage controls, and modeling workflow, but real pharma data would have sudden shocks, stockouts censoring demand, generic competition, and regulatory changes, so error rates would likely be higher.

**Question:** Is 3.722% WAPE genuinely good?  
**Answer:** On this synthetic dataset, yes—it beats Seasonal Naive (5.836%) by over 2 percentage points and achieves R² = 0.9831. However, on real-world monthly pharma demand, a 3.7% WAPE would be unusually low because synthetic data is smoother and cleaner than actual market demand.

**Question:** Why is the product-level test set only 48 observations?  
**Answer:** With 36 monthly points and 8 products, holding out 6 months gives `8 × 6 = 48` observations. That's a known limitation of short monthly histories—I document it explicitly and also evaluate on the larger 240-observation regional test set.

**Question:** Why did your ensemble not win on the test holdout?  
**Answer:** It won Validation on both levels (2.965% vs. 3.070% product; 6.845% vs. 7.283% regional), but on Test (H2 2024), `Holt_Winters` generalized slightly better than the H1-tuned ensemble weights. That shows why you never assume an ensemble always beats the best single model.

**Question:** Why did SARIMAX underperform?  
**Answer:** A single primary order `(1,1,1)(1,1,0,12)` with only 24–30 monthly training points can produce unstable forecasts when seasonal differencing leaves too few effective observations. `Holt_Winters` handles level, trend, and seasonality more parsimoniously on short series.

**Question:** What happens if demand suddenly doubles?  
**Answer:** Because the models rely solely on historical sales and calendar flags (no promotion, epidemic, or marketing features), they would initially under-forecast the spike and take 1–3 months of new actuals to adjust via `lag_1`, `ewm_mean_3`, and refitting.

**Question:** Can this system be used in production today?  
**Answer:** No—it is a strong portfolio/decision-support prototype, not a production-deployed system. Production use would require real ERP data, automated ingestion/retraining pipelines, monitoring for forecast drift, authentication, API serving, and real supplier/cost parameters.

---

## Section 18: Interview Answer Cheat Sheet

- **30-Second Pitch:** Modular Python + Streamlit pharma forecasting & inventory system; 8 products, 5 regions, 36 months; compares 11 product / 10 regional models with zero leakage; `Holt_Winters` wins Test at both levels (3.722% & 7.994% WAPE); 9/9 pytest passing.
- **Core Tech Stack:** Python, pandas, numpy, scikit-learn, statsmodels, prophet, xgboost, lightgbm, scipy, joblib, streamlit, plotly, pytest.
- **Splits:** Train `2022-01`–`2023-12` (24M) | Val `2024-01`–`2024-06` (6M) | Test `2024-07`–`2024-12` (6M).
- **Best Test Models:**
  - Product (48 obs): `Holt_Winters` — **3.722% WAPE**, 43.814 MAE, 55.745 RMSE, 0.9831 R².
  - Regional (240 obs): `Holt_Winters` — **7.994% WAPE**, 18.818 MAE, 24.973 RMSE, 0.9560 R².
- **Validation Ensembles (SLSQP):**
  - Product: `Holt_Winters` (0.7447) + `Random_Forest` (0.2023) + `SARIMAX` (0.0530) → Val **2.965%** / Test **4.291%** WAPE.
  - Regional: `Ridge` (0.6091) + `Random_Forest` (0.2798) + `XGBoost` (0.1111) → Val **6.845%** / Test **8.371%** WAPE.
- **Key Formulas:**
  - $\text{WAPE} = 100 \cdot \frac{\sum \|y - \hat{y}\|}{\sum \|y\|}$
  - $\text{Safety Stock} = z_{\alpha} \cdot \sigma \cdot \sqrt{L}$
  - $\text{ROP} = (\hat{D}_{\text{avg}} \cdot L) + \text{Safety Stock}$
- **5 Things I Must Never Misrepresent:**
  1. Never claim the dataset is real pharmaceutical company sales—it is synthetic.
  2. Never claim `Weighted_Ensemble` beat every model on Test—it won Validation, while `Holt_Winters` won Test at both levels.
  3. Never claim deep learning (LSTM/TFT) or CatBoost are implemented.
  4. Never claim supplier lead times, costs, or current on-hand stock exist in the dataset.
  5. Never claim the app is deployed in enterprise production with MLOps/CI-CD.
