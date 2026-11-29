"""
Step 2: Task 2 - March 2026 Sales Forecasting (Zero-Leakage Backtest)
Compares Seasonal Naive, Drift-Adjusted Naive, and Panel Ridge Regression
across all 18 Business Unit x Product Tier-1 series using MAE and WAPE.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from data_prep import load_and_clean


def _evaluate(pred: pd.Series, actual: pd.Series) -> dict:
    """Compute MAE (€) and WAPE (%) overall, by Business Unit, and by Tier-1."""
    err = (pred - actual).abs()
    wape_bu = (err.groupby(level=0).sum() / actual.groupby(level=0).sum() * 100).round(2)
    wape_t1 = (err.groupby(level=1).sum() / actual.groupby(level=1).sum() * 100).round(2)
    return {
        "mae_eur": round(float(err.mean()), 2),
        "wape_pct": round(float(err.sum() / actual.sum() * 100), 2),
        "pred_total_eur": round(float(pred.sum()), 2),
        "wape_by_bu": wape_bu.to_dict(),
        "wape_by_tier1": wape_t1.to_dict(),
    }


def run_march_2026_forecast(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Train strictly on data <= Feb 2026 and evaluate predictions against actual Mar 2026."""
    # 1. Compute active trading days per (year, month)
    td = (
        df.groupby(["year", "month"])["post_date"]
        .nunique()
        .rename("trading_days")
        .reset_index()
    )

    # 2. Aggregate to 18 Business Unit x Tier-1 monthly series
    g = (
        df.groupby(["business_unit", "tier1", "year", "month"])["sales_eur"]
        .sum()
        .reset_index()
        .merge(td, on=["year", "month"], how="left")
    )
    g["daily_rate"] = g["sales_eur"] / g["trading_days"]
    g["series_id"] = g["business_unit"] + "|" + g["tier1"]

    # Hold-out target: March 2026
    test = g[(g["year"] == 2026) & (g["month"] == 3)].copy()
    train = g[~((g["year"] == 2026) & (g["month"] == 3))].copy()
    act = test.set_index(["business_unit", "tier1"])["sales_eur"]
    td_mar26 = int(test["trading_days"].iloc[0])

    # Model 1: Seasonal Naive (March 2025 carried forward)
    m25 = (
        g[(g["year"] == 2025) & (g["month"] == 3)]
        .set_index(["business_unit", "tier1"])["sales_eur"]
        .reindex(act.index)
    )
    pred_naive = m25

    # Model 2: Drift-Adjusted Naive (March 2025 scaled by Jan-Feb YoY growth)
    jf25 = (
        g[(g["year"] == 2025) & (g["month"].isin([1, 2]))]
        .groupby(["business_unit", "tier1"])["sales_eur"]
        .sum()
        .reindex(act.index)
    )
    jf26 = (
        g[(g["year"] == 2026) & (g["month"].isin([1, 2]))]
        .groupby(["business_unit", "tier1"])["sales_eur"]
        .sum()
        .reindex(act.index)
    )
    pred_drift = m25 * (jf26 / jf25)

    # Model 3: Panel Ridge Regression on log1p(daily_rate) with BU x Tier-1 fixed effects
    X_train = train[["series_id", "business_unit", "tier1", "month", "year"]].copy()
    X_train["month"] = X_train["month"].astype(str)
    X_train["year_t"] = X_train["year"] - 2024
    y_train = np.log1p(train["daily_rate"])

    X_test = test[["series_id", "business_unit", "tier1", "month", "year"]].copy()
    X_test["month"] = X_test["month"].astype(str)
    X_test["year_t"] = X_test["year"] - 2024

    ridge_pipe = make_pipeline(
        ColumnTransformer([
            ("cat", OneHotEncoder(handle_unknown="ignore"), ["series_id", "business_unit", "tier1", "month"]),
            ("num", StandardScaler(), ["year_t"]),
        ]),
        Ridge(alpha=0.1),
    )
    ridge_pipe.fit(X_train, y_train)
    pred_daily_rate = np.expm1(ridge_pipe.predict(X_test))
    pred_ridge = pd.Series(
        pred_daily_rate * td_mar26,
        index=test.set_index(["business_unit", "tier1"]).index,
    ).reindex(act.index)

    # Combine predictions into a clean comparison table
    results_df = pd.DataFrame({
        "actual_eur": act,
        "naive_eur": pred_naive,
        "drift_eur": pred_drift,
        "ridge_eur": pred_ridge,
    }).reset_index()
    results_df["ridge_abs_err"] = (results_df["ridge_eur"] - results_df["actual_eur"]).abs()
    results_df["ridge_pct_err"] = (results_df["ridge_eur"] - results_df["actual_eur"]) / results_df["actual_eur"] * 100

    metrics = {
        "actual_total_eur": round(float(act.sum()), 2),
        "trading_days_mar26": td_mar26,
        "models": {
            "Seasonal Naive": _evaluate(pred_naive, act),
            "Drift-Adjusted Naive": _evaluate(pred_drift, act),
            "Panel Ridge (Log Daily Rate)": _evaluate(pred_ridge, act),
        },
    }
    return results_df.round(2), metrics


if __name__ == "__main__":
    out_dir = Path(__file__).resolve().parent.parent / "outputs" / "tables"
    out_dir.mkdir(parents=True, exist_ok=True)

    df = load_and_clean()
    res_df, metrics = run_march_2026_forecast(df)
    res_df.to_csv(out_dir / "task2_march2026_forecasts.csv", index=False)
    with open(out_dir / "task2_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print("=== TASK 2 FORECAST EVALUATION (MARCH 2026) ===")
    for name, m in metrics["models"].items():
        print(f"{name:30s} | MAE: €{m['mae_eur']:9,.2f} | WAPE: {m['wape_pct']:5.2f}%")
