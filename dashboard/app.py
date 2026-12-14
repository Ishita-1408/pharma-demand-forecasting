"""
Pharma Demand IQ — Pharmaceutical Demand Forecasting & Inventory Optimization Dashboard
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import warnings

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from forecasting.forecast_engine import generate_forecast, get_available_models
from inventory.inventory_optimizer import compute_inventory_plan
from models.model_training import run_full_training_pipeline

st.set_page_config(
    page_title="Pharma Demand IQ",
    page_icon="💊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .main-header {font-size: 2rem; font-weight: 700; color: #1a3c5e; margin-bottom: 0.1rem;}
        .sub-header  {font-size: 1rem; color: #5c6b7a; margin-bottom: 1rem;}
        .kpi-note    {font-size: 0.85rem; color: #6c757d;}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_raw_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    df_raw = pd.read_csv(PROJECT_ROOT / "data" / "raw" / "synthetic_sales_data.csv", parse_dates=["date"])
    df_agg = pd.read_csv(PROJECT_ROOT / "data" / "raw" / "aggregated_monthly_sales.csv", parse_dates=["date"])
    return df_raw, df_agg


@st.cache_data
def load_training_artifacts() -> dict:
    proc = PROJECT_ROOT / "data" / "processed"
    arts = PROJECT_ROOT / "artifacts" / "models"

    def _read_csv(name: str, parse_dates: list[str] | None = None) -> pd.DataFrame:
        p = proc / name
        return pd.read_csv(p, parse_dates=parse_dates) if p.exists() else pd.DataFrame()

    meta_path = arts / "training_metadata.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}

    return {
        "meta": meta,
        "prod_val_lb": _read_csv("product_val_leaderboard.csv"),
        "prod_test_lb": _read_csv("product_test_leaderboard.csv"),
        "prod_test_preds": _read_csv("product_test_predictions.csv", ["date"]),
        "prod_breakdown": _read_csv("product_product_breakdown.csv"),
        "prod_imp": _read_csv("product_feature_importance.csv"),
        "reg_val_lb": _read_csv("regional_val_leaderboard.csv"),
        "reg_test_lb": _read_csv("regional_test_leaderboard.csv"),
        "reg_test_preds": _read_csv("regional_test_predictions.csv", ["date"]),
        "reg_prod_breakdown": _read_csv("regional_product_breakdown.csv"),
        "reg_breakdown": _read_csv("regional_region_breakdown.csv"),
        "reg_imp": _read_csv("regional_feature_importance.csv"),
    }


df_raw, df_agg = load_raw_data()
art = load_training_artifacts()

# ── Sidebar Controls ──────────────────────────────────────────────────────────
st.sidebar.markdown("## 💊 Pharma Demand IQ")
st.sidebar.markdown("---")
st.sidebar.markdown("### 🔧 Global Filters")

products = sorted(df_agg["product_name"].unique().tolist())
regions = ["All Regions"] + sorted(df_raw["region"].unique().tolist())
models_list = get_available_models(include_auto=True)

selected_product = st.sidebar.selectbox("Product", products)
selected_region = st.sidebar.selectbox("Region", regions)
selected_model = st.sidebar.selectbox("Forecasting Model", models_list, index=0)
horizon = st.sidebar.slider("Forecast Horizon (Months)", min_value=3, max_value=12, value=6)

st.sidebar.markdown("---")
st.sidebar.markdown("### 📦 Inventory Parameters")
lead_time_days = st.sidebar.slider("Supplier Lead Time (Days)", min_value=7, max_value=90, value=30, step=5)
service_level_pct = st.sidebar.select_slider(
    "Target Service Level (%)", options=[90, 95, 98, 99], value=95
)
provide_stock = st.sidebar.checkbox("Specify Current On-Hand Stock", value=False)
current_stock_input = (
    st.sidebar.number_input("Current On-Hand Stock (Units)", min_value=0, value=500, step=50)
    if provide_stock
    else None
)

st.sidebar.markdown("---")
st.sidebar.caption("Domain: Pharmaceutical Supply Chain | Monthly Time Series")

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown('<p class="main-header">💊 Pharma Demand IQ</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="sub-header">Multi-Model Pharmaceutical Demand Forecasting & Inventory Optimization Platform</p>',
    unsafe_allow_html=True,
)

# ── Navigation Tabs ───────────────────────────────────────────────────────────
tab_exec, tab_analytics, tab_models, tab_studio, tab_inventory, tab_insights = st.tabs(
    [
        "1. Executive Overview",
        "2. Demand Analytics",
        "3. Model Training & Comparison",
        "4. Forecasting Studio",
        "5. Inventory Optimization",
        "6. Model Insights",
    ]
)

# Helper: run forecast for current sidebar selection (cached per inputs)
@st.cache_data(show_spinner=False)
def cached_forecast(prod: str, reg: str, mod: str, h: int) -> dict:
    return generate_forecast(product_name=prod, region=reg, model_name=mod, horizon=h)


try:
    fc_result = cached_forecast(selected_product, selected_region, selected_model, horizon)
    fc_error = None
except Exception as exc:
    fc_result = None
    fc_error = str(exc)

# ═══════════════════════════════════════════════════════════════════════════════
# TAB 1: EXECUTIVE OVERVIEW
# ═══════════════════════════════════════════════════════════════════════════════
with tab_exec:
    st.subheader("Portfolio & Forecasting Executive Summary")

    total_products = df_agg["product_name"].nunique()
    total_regions = df_raw["region"].nunique()
    total_hist_units = int(df_agg["total_units_sold"].sum())
    total_hist_rev = float(df_agg["total_revenue_inr"].sum())

    meta = art.get("meta", {})
    prod_best = meta.get("product", {}).get("best_model", "Not trained")
    reg_best = meta.get("regional", {}).get("best_model", "Not trained")

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Products", f"{total_products}")
    c2.metric("Regions", f"{total_regions}")
    c3.metric("3-Yr Historical Units", f"{total_hist_units:,}")
    c4.metric("3-Yr Total Revenue", f"₹{total_hist_rev:,.0f}")
    c5.metric("Best Product Model", prod_best)

    st.markdown("---")
    col_l, col_r = st.columns(2)

    with col_l:
        st.markdown(f"#### Selected Scope Forecast ({selected_product} — {selected_region})")
        if fc_result is not None:
            fc_df = fc_result["forecast_df"]
            hist_df = fc_result["history_df"]
            total_fc = float(fc_df["forecast"].sum())
            avg_fc = float(fc_df["forecast"].mean())
            avg_hist = float(hist_df["actual"].mean())
            delta_pct = ((avg_fc / avg_hist) - 1.0) * 100.0 if avg_hist > 0 else 0.0

            k1, k2, k3 = st.columns(3)
            k1.metric(f"{horizon}M Forecasted Demand", f"{total_fc:,.0f} units")
            k2.metric("Avg Monthly Forecast", f"{avg_fc:,.0f} units", f"{delta_pct:+.1f}% vs hist avg")
            k3.metric("Active Model", fc_result["selected_model"])
        else:
            st.warning(f"Forecast unavailable: {fc_error}")

    with col_r:
        st.markdown("#### Test Holdout Performance (Top Models)")
        prod_lb = art["prod_test_lb"]
        if not prod_lb.empty:
            best_row = prod_lb.iloc[0]
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Top Test WAPE", f"{best_row['WAPE']:.2f}%", best_row["model"])
            m2.metric("Top Test MAE", f"{best_row['MAE']:.1f}")
            m3.metric("Top Test RMSE", f"{best_row['RMSE']:.1f}")
            m4.metric("Regional Best", reg_best)
        else:
            st.info("Run the training pipeline in Tab 3 to generate benchmark KPIs.")

    st.markdown("---")
    monthly_tot = df_agg.groupby("date", as_index=False)["total_units_sold"].sum()
    fig_tot = px.area(
        monthly_tot,
        x="date",
        y="total_units_sold",
        title="Total Portfolio Monthly Demand (Jan 2022 – Dec 2024)",
        labels={"date": "Month", "total_units_sold": "Total Units Sold"},
    )
    fig_tot.update_layout(height=360)
    st.plotly_chart(fig_tot, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 2: DEMAND ANALYTICS
# ═══════════════════════════════════════════════════════════════════════════════
with tab_analytics:
    st.subheader(f"Historical Demand Analytics — {selected_product} ({selected_region})")

    if selected_region == "All Regions":
        scope_df = df_agg[df_agg["product_name"] == selected_product].sort_values("date")
        y_col = "total_units_sold"
    else:
        scope_df = df_raw[
            (df_raw["product_name"] == selected_product) & (df_raw["region"] == selected_region)
        ].sort_values("date")
        y_col = "units_sold"

    fig_hist = px.line(
        scope_df,
        x="date",
        y=y_col,
        markers=True,
        title=f"Monthly Demand Trend — {selected_product} ({selected_region})",
        labels={"date": "Month", y_col: "Units Sold"},
    )
    fig_hist.update_layout(height=360)
    st.plotly_chart(fig_hist, use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        prod_totals = (
            df_agg.groupby(["product_name", "category"], as_index=False)["total_units_sold"]
            .sum()
            .sort_values("total_units_sold", ascending=True)
        )
        fig_p = px.bar(
            prod_totals,
            x="total_units_sold",
            y="product_name",
            color="category",
            orientation="h",
            title="Product-Wise 3-Year Demand",
            labels={"total_units_sold": "Total Units Sold", "product_name": "Product"},
        )
        fig_p.update_layout(height=380)
        st.plotly_chart(fig_p, use_container_width=True)

    with c2:
        reg_totals = (
            df_raw.groupby("region", as_index=False)["units_sold"]
            .sum()
            .sort_values("units_sold", ascending=False)
        )
        fig_r = px.pie(
            reg_totals,
            names="region",
            values="units_sold",
            title="Regional Demand Share",
            hole=0.4,
        )
        fig_r.update_layout(height=380)
        st.plotly_chart(fig_r, use_container_width=True)

    c3, c4 = st.columns(2)
    with c3:
        prod_agg = df_agg[df_agg["product_name"] == selected_product]
        pivot = prod_agg.pivot_table(
            index="year", columns="month_name", values="total_units_sold", aggfunc="sum"
        )
        month_order = [
            "January", "February", "March", "April", "May", "June",
            "July", "August", "September", "October", "November", "December",
        ]
        pivot = pivot[[m for m in month_order if m in pivot.columns]]
        fig_hm = px.imshow(
            pivot,
            text_auto=".0f",
            color_continuous_scale="YlOrRd",
            title=f"Monthly Seasonality Heatmap — {selected_product}",
            aspect="auto",
        )
        fig_hm.update_layout(height=340)
        st.plotly_chart(fig_hm, use_container_width=True)

    with c4:
        vol_df = df_agg.groupby("product_name")["total_units_sold"].agg(["mean", "std"]).reset_index()
        vol_df["CoV_%"] = (vol_df["std"] / vol_df["mean"] * 100.0).round(2)
        stockouts = df_agg.groupby("product_name")["stockout_count"].sum().reset_index()
        vol_df = vol_df.merge(stockouts, on="product_name").sort_values("CoV_%", ascending=False)

        fig_v = px.bar(
            vol_df,
            x="product_name",
            y="CoV_%",
            color="stockout_count",
            title="Demand Volatility (CoV %) & Historical Stockouts",
            labels={"CoV_%": "Coefficient of Variation (%)", "product_name": "Product"},
        )
        fig_v.update_layout(height=340)
        st.plotly_chart(fig_v, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 3: MODEL TRAINING & COMPARISON
# ═══════════════════════════════════════════════════════════════════════════════
with tab_models:
    st.subheader("Multi-Model Training, Validation & Leaderboard")

    col_btn, col_info = st.columns([1, 3])
    with col_btn:
        if st.button("🚀 Train / Retrain All Models", type="primary"):
            with st.spinner("Running chronological multi-model training & evaluation pipeline..."):
                run_full_training_pipeline(PROJECT_ROOT)
                load_training_artifacts.clear()
                cached_forecast.clear()
            st.success("Training completed! Leaderboards and model artifacts updated.")
            st.rerun()

    with col_info:
        splits = art.get("meta", {}).get("splits", {})
        if splits:
            st.info(
                f"**Chronological Splits** — Train: `{splits.get('train')}` | "
                f"Val: `{splits.get('validation')}` | Test: `{splits.get('test')}`"
            )
        else:
            st.warning("Models have not been trained yet. Click **Train / Retrain All Models**.")

    level_choice = st.radio(
        "Evaluation Granularity",
        ["Product-Level (Aggregated)", "Regional-Level (Product × Region)"],
        horizontal=True,
    )
    is_prod_lvl = level_choice.startswith("Product")
    val_lb = art["prod_val_lb"] if is_prod_lvl else art["reg_val_lb"]
    test_lb = art["prod_test_lb"] if is_prod_lvl else art["reg_test_lb"]
    test_preds = art["prod_test_preds"] if is_prod_lvl else art["reg_test_preds"]
    lvl_key = "product" if is_prod_lvl else "regional"

    if not test_lb.empty:
        ens_meta = art.get("meta", {}).get(lvl_key, {}).get("ensemble", {})
        if ens_meta:
            status_fn = st.success if ens_meta.get("retain_ensemble") else st.info
            status_fn(f"**Ensemble Decision:** {ens_meta.get('reason', '')}")

        c_val, c_test = st.columns(2)
        with c_val:
            st.markdown("#### Validation Leaderboard (Model Selection)")
            st.dataframe(val_lb, use_container_width=True, hide_index=True)
        with c_test:
            st.markdown("#### Test Holdout Leaderboard (Unbiased Evaluation)")
            st.dataframe(test_lb, use_container_width=True, hide_index=True)

        st.markdown("---")
        c_err, c_act = st.columns(2)
        with c_err:
            fig_wape = px.bar(
                test_lb.sort_values("WAPE"),
                x="WAPE",
                y="model",
                orientation="h",
                color="WAPE",
                color_continuous_scale="Teal",
                title="Test Holdout WAPE (%) — Lower is Better",
            )
            fig_wape.update_layout(height=400, showlegend=False)
            st.plotly_chart(fig_wape, use_container_width=True)

        with c_act:
            avail_models = sorted(test_preds["model"].unique().tolist())
            default_m = art.get("meta", {}).get(lvl_key, {}).get("best_model", avail_models[0])
            idx_m = avail_models.index(default_m) if default_m in avail_models else 0
            cmp_models = st.multiselect(
                "Compare Models on Test Holdout (Actual vs Predicted)",
                avail_models,
                default=[avail_models[idx_m]],
            )
            sub_tp = test_preds[test_preds["product_name"] == selected_product]
            if not is_prod_lvl and selected_region != "All Regions" and "region" in sub_tp.columns:
                sub_tp = sub_tp[sub_tp["region"] == selected_region]

            agg_tp = sub_tp.groupby(["date", "model"], as_index=False)[["actual", "predicted"]].sum()
            fig_avp = go.Figure()
            if not agg_tp.empty:
                act_df = agg_tp.groupby("date", as_index=False)["actual"].first()
                fig_avp.add_trace(
                    go.Scatter(x=act_df["date"], y=act_df["actual"], mode="lines+markers", name="Actual", line=dict(color="#1a3c5e", width=3))
                )
                for m in cmp_models:
                    m_df = agg_tp[agg_tp["model"] == m]
                    fig_avp.add_trace(
                        go.Scatter(x=m_df["date"], y=m_df["predicted"], mode="lines+markers", name=m, line=dict(dash="dash"))
                    )
            fig_avp.update_layout(title=f"Test Actual vs Predicted — {selected_product}", height=360)
            st.plotly_chart(fig_avp, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 4: FORECASTING STUDIO
# ═══════════════════════════════════════════════════════════════════════════════
with tab_studio:
    st.subheader(f"Forecasting Studio — {selected_product} ({selected_region})")

    if fc_error is not None:
        st.error(f"Could not generate forecast: {fc_error}")
    else:
        hist_df = fc_result["history_df"]
        fc_df = fc_result["forecast_df"]

        st.caption(
            f"**Selected Model:** `{fc_result['selected_model']}` "
            f"(requested: `{fc_result['requested_model']}`) | "
            f"**Uncertainty:** {fc_result['interval_method']}"
        )

        fig_fc = go.Figure()
        fig_fc.add_trace(
            go.Scatter(
                x=hist_df["date"],
                y=hist_df["actual"],
                mode="lines+markers",
                name="Historical Demand",
                line=dict(color="#1a3c5e", width=2.5),
            )
        )
        if not fc_df["lower_80"].isna().all() and not fc_df["upper_80"].isna().all():
            fig_fc.add_trace(
                go.Scatter(
                    x=fc_df["date"],
                    y=fc_df["upper_80"],
                    mode="lines",
                    line=dict(width=0),
                    showlegend=False,
                )
            )
            fig_fc.add_trace(
                go.Scatter(
                    x=fc_df["date"],
                    y=fc_df["lower_80"],
                    mode="lines",
                    line=dict(width=0),
                    fill="tonexty",
                    fillcolor="rgba(230, 81, 0, 0.15)",
                    name="80% Prediction Interval",
                )
            )
        fig_fc.add_trace(
            go.Scatter(
                x=fc_df["date"],
                y=fc_df["forecast"],
                mode="lines+markers",
                name=f"Forecast ({fc_result['selected_model']})",
                line=dict(color="#e65100", width=2.5, dash="dash"),
            )
        )
        fig_fc.update_layout(
            title=f"{horizon}-Month Demand Forecast — {selected_product} ({selected_region})",
            xaxis_title="Month",
            yaxis_title="Units",
            height=430,
        )
        st.plotly_chart(fig_fc, use_container_width=True)

        disp_fc = fc_df.copy()
        disp_fc["date"] = disp_fc["date"].dt.strftime("%Y-%m")
        st.dataframe(disp_fc, use_container_width=True, hide_index=True)

        csv_bytes = disp_fc.to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇️ Download Forecast CSV",
            data=csv_bytes,
            file_name=f"{selected_product}_{selected_region.replace(' ', '_')}_{fc_result['selected_model']}_forecast.csv",
            mime="text/csv",
        )


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 5: INVENTORY OPTIMIZATION
# ═══════════════════════════════════════════════════════════════════════════════
with tab_inventory:
    st.subheader(f"Pharmaceutical Inventory Optimization — {selected_product} ({selected_region})")

    if fc_error is not None:
        st.error(f"Inventory optimization requires a valid forecast: {fc_error}")
    else:
        lead_time_months = lead_time_days / 30.0
        service_level = service_level_pct / 100.0

        # Estimate residual std from test predictions for this model & scope if available
        level_preds = art["reg_test_preds"] if selected_region != "All Regions" else art["prod_test_preds"]
        resid_std = None
        if not level_preds.empty and "residual" in level_preds.columns:
            sub_res = level_preds[
                (level_preds["model"] == fc_result["selected_model"])
                & (level_preds["product_name"] == selected_product)
            ]
            if selected_region != "All Regions" and "region" in sub_res.columns:
                sub_res = sub_res[sub_res["region"] == selected_region]
            if len(sub_res) >= 3:
                resid_std = float(np.std(sub_res["residual"], ddof=1))

        inv_plan = compute_inventory_plan(
            forecast_df=fc_result["forecast_df"],
            history_df=fc_result["history_df"],
            lead_time_months=lead_time_months,
            service_level=service_level,
            current_stock=current_stock_input,
            residual_std=resid_std,
        )

        i1, i2, i3, i4 = st.columns(4)
        i1.metric("Avg Monthly Forecast", f"{inv_plan['avg_monthly_forecast']:,.0f} units")
        i2.metric("Lead-Time Demand", f"{inv_plan['lead_time_demand']:,.0f} units")
        i3.metric("Safety Stock", f"{inv_plan['safety_stock']:,.0f} units")
        i4.metric("Reorder Point (ROP)", f"{inv_plan['reorder_point']:,.0f} units")

        j1, j2, j3, j4 = st.columns(4)
        j1.metric("Order-Up-To Target", f"{inv_plan['target_stock_level']:,.0f} units")
        j2.metric(
            "Suggested Replenishment",
            f"{inv_plan['suggested_replenishment_qty']:,.0f} units"
            if inv_plan["suggested_replenishment_qty"] is not None
            else "Enter Current Stock",
        )
        j3.metric("Stockout Risk", inv_plan["stockout_risk"])
        j4.metric("Excess Inventory Risk", inv_plan["excess_inventory_risk"])

        st.markdown("---")
        c_inv1, c_inv2 = st.columns(2)
        with c_inv1:
            st.markdown("#### Inventory Control Thresholds")
            thresh_df = pd.DataFrame(
                {
                    "Control Level": ["Safety Stock", "Lead-Time Demand", "Reorder Point (ROP)", "Order-Up-To Target"],
                    "Units": [
                        inv_plan["safety_stock"],
                        inv_plan["lead_time_demand"],
                        inv_plan["reorder_point"],
                        inv_plan["target_stock_level"],
                    ],
                }
            )
            fig_th = px.bar(
                thresh_df,
                x="Control Level",
                y="Units",
                color="Control Level",
                title="Recommended Inventory Control Levels",
            )
            fig_th.update_layout(height=340, showlegend=False)
            st.plotly_chart(fig_th, use_container_width=True)

        with c_inv2:
            st.markdown("#### Methodology & Explicit Assumptions")
            st.write(f"- **Historical Stockout Events (2022–2024):** `{inv_plan['historical_stockouts']}`")
            st.write(f"- **Demand Variability (Std Dev):** `{inv_plan['demand_variability_std']:,.1f}` units (`CoV: {inv_plan['demand_cov_pct']:.1f}%`)")
            st.write(f"- **Service Level Z-score:** `{inv_plan['z_score']:.2f}`")
            if inv_plan["months_of_supply"] is not None:
                st.write(f"- **Current Months of Supply:** `{inv_plan['months_of_supply']:.2f}` months")
            st.markdown("**Assumptions & Required Inputs:**")
            for a in inv_plan["assumptions"]:
                st.markdown(f"- {a}")


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 6: MODEL INSIGHTS
# ═══════════════════════════════════════════════════════════════════════════════
with tab_insights:
    st.subheader("Model Interpretability, Residuals & Granular Performance")

    insight_lvl = st.radio(
        "Inspect Granularity",
        ["Product-Level", "Regional-Level"],
        horizontal=True,
        key="insight_lvl_radio",
    )
    imp_df = art["prod_imp"] if insight_lvl == "Product-Level" else art["reg_imp"]
    tp_df = art["prod_test_preds"] if insight_lvl == "Product-Level" else art["reg_test_preds"]
    pb_df = art["prod_breakdown"] if insight_lvl == "Product-Level" else art["reg_prod_breakdown"]

    if not imp_df.empty:
        c_imp, c_res = st.columns(2)
        with c_imp:
            ml_model_sel = st.selectbox(
                "Select ML Model for Feature Importance",
                sorted(imp_df["model"].unique().tolist()),
            )
            sub_imp = imp_df[imp_df["model"] == ml_model_sel].head(12).sort_values("importance_pct")
            fig_imp = px.bar(
                sub_imp,
                x="importance_pct",
                y="feature",
                orientation="h",
                title=f"Top Features — {ml_model_sel} ({insight_lvl})",
                labels={"importance_pct": "Relative Importance (%)", "feature": "Feature"},
            )
            fig_imp.update_layout(height=400)
            st.plotly_chart(fig_imp, use_container_width=True)

        with c_res:
            if not tp_df.empty and "residual" in tp_df.columns:
                res_model_sel = st.selectbox(
                    "Select Model for Residual Distribution",
                    sorted(tp_df["model"].unique().tolist()),
                )
                sub_r = tp_df[tp_df["model"] == res_model_sel]
                fig_res = px.histogram(
                    sub_r,
                    x="residual",
                    nbins=20,
                    title=f"Test Residual Distribution (Actual - Predicted) — {res_model_sel}",
                    labels={"residual": "Residual (Units)"},
                )
                fig_res.add_vline(x=0, line_dash="dash", line_color="red")
                fig_res.update_layout(height=400)
                st.plotly_chart(fig_res, use_container_width=True)

        st.markdown("---")
        if not pb_df.empty:
            st.markdown(f"#### Product-Wise Test Performance ({insight_lvl})")
            piv_pb = pb_df.pivot_table(index="product_name", columns="model", values="WAPE", aggfunc="mean").round(2)
            st.dataframe(piv_pb, use_container_width=True)

        if insight_lvl == "Regional-Level" and not art["reg_breakdown"].empty:
            st.markdown("#### Region-Wise Test Performance (WAPE %)")
            piv_rb = art["reg_breakdown"].pivot_table(index="region", columns="model", values="WAPE", aggfunc="mean").round(2)
            st.dataframe(piv_rb, use_container_width=True)

        st.markdown("---")
        st.markdown(
            """
            **Why Pooled ML & Statistical Models Are Combined:**
            - Individual monthly series have 36 observations (24 train / 6 validation / 6 test).
            - Classical statistical models (`SARIMAX`, `Holt-Winters`, `Prophet`) capture per-series trend and 12-month seasonality directly.
            - Pooled ML models (`Ridge`, `Random_Forest`, `XGBoost`, `LightGBM`) learn shared seasonal, calendar, and autoregressive dynamics across all products/regions simultaneously, avoiding overfitting on short single-product histories.
            - Model selection is strictly governed by out-of-sample validation WAPE; the weighted ensemble is retained only when it improves over the best single model on validation.
            """
        )
    else:
        st.info("Train the models in Tab 3 to view feature importances, residuals, and granular breakdowns.")
