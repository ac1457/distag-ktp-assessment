"""Task 2: No-target-leakage March 2026 sales forecasting across BU x Tier-1 series."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config import CONFIG


def _calendar_trading_days(year: int, month: int) -> int:
    """Return ex-ante Mon-Fri weekday count for a calendar month (no hold-out peeking)."""
    start = f"{year:04d}-{month:02d}-01"
    end = f"{year + 1:04d}-01-01" if month == 12 else f"{year:04d}-{month + 1:02d}-01"
    return int(np.busday_count(start, end))


def _evaluate(pred: pd.Series, actual: pd.Series) -> dict:
    """Compute MAE (EUR), WAPE (%), and signed aggregate bias (%)."""
    abs_err = (pred - actual).abs()
    act_sum = float(actual.sum())
    wape = float(abs_err.sum() / act_sum * 100.0) if act_sum != 0 else 0.0
    bias = float((pred.sum() - act_sum) / act_sum * 100.0) if act_sum != 0 else 0.0
    return {
        "mae_eur": round(float(abs_err.mean()), 2),
        "wape_pct": round(wape, 2),
        "bias_pct": round(bias, 2),
        "pred_total_eur": round(float(pred.sum()), 2),
    }


def run_march_2026_forecast(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Train strictly on data prior to CONFIG.train_end_date and forecast hold-out month."""
    fc_year = CONFIG.forecast_year
    fc_month = CONFIG.forecast_month
    prior_year = fc_year - 1
    cutoff = pd.Timestamp(CONFIG.train_end_date)

    is_holdout_row = (df["year"] == fc_year) & (df["month"] == fc_month)
    df_train_raw = df[~is_holdout_row].copy()
    df_test_raw = df[is_holdout_row].copy()

    if df_test_raw.empty:
        raise ValueError(f"No hold-out rows found for {fc_year}-{fc_month:02d}.")
    if (df_train_raw["post_date"] > cutoff).any():
        raise ValueError(f"Training rows exceed configured cutoff {CONFIG.train_end_date}.")

    # 1. Compute active ERP posting days strictly on training months
    td_train = (
        df_train_raw.groupby(["year", "month"])["post_date"]
        .nunique()
        .rename("trading_days")
        .reset_index()
    )

    # 2. Aggregate training and hold-out over the full BU x Tier-1 grid
    bus = sorted(df["business_unit"].unique().tolist())
    tier1s = sorted(df["tier1"].unique().tolist())
    # Grid contains only dimension keys and calendar dates (no target values)
    full_grid = pd.MultiIndex.from_product([bus, tier1s], names=["business_unit", "tier1"])

    train = (
        df_train_raw.groupby(["business_unit", "tier1", "year", "month"])["sales_eur"]
        .sum()
        .reset_index()
        .merge(td_train, on=["year", "month"], how="left")
    )
    train["daily_rate"] = train["sales_eur"] / train["trading_days"]
    train["series_id"] = train["business_unit"] + "|" + train["tier1"]

    act = (
        df_test_raw.groupby(["business_unit", "tier1"])["sales_eur"]
        .sum()
        .reindex(full_grid, fill_value=0.0)
    )
    test = full_grid.to_frame(index=False)
    test["year"] = fc_year
    test["month"] = fc_month
    test["series_id"] = test["business_unit"] + "|" + test["tier1"]

    td_forecast = _calendar_trading_days(fc_year, fc_month)

    # Historical series mean fallback if a series is absent in prior-year target month
    hist_mean = (
        train.groupby(["business_unit", "tier1"])["sales_eur"]
        .mean()
        .reindex(full_grid)
        .fillna(0.0)
    )

    # Model 1: Seasonal Naive (same month prior year carried forward)
    m_prior = (
        train[(train["year"] == prior_year) & (train["month"] == fc_month)]
        .set_index(["business_unit", "tier1"])["sales_eur"]
        .reindex(full_grid)
    )
    pred_naive = m_prior.fillna(hist_mean)

    # Model 2: Drift-Adjusted Naive (scaled by YTD prior-month YoY growth)
    ytd_months = list(range(1, fc_month))
    jf_prior = (
        train[(train["year"] == prior_year) & (train["month"].isin(ytd_months))]
        .groupby(["business_unit", "tier1"])["sales_eur"]
        .sum()
        .reindex(full_grid)
    )
    jf_curr = (
        train[(train["year"] == fc_year) & (train["month"].isin(ytd_months))]
        .groupby(["business_unit", "tier1"])["sales_eur"]
        .sum()
        .reindex(full_grid)
    )
    valid_drift = jf_prior.notna() & (jf_prior > 0) & jf_curr.notna()
    pred_drift = pd.Series(
        np.where(valid_drift, pred_naive * (jf_curr / jf_prior), pred_naive),
        index=full_grid,
    )

    # Model 3: Panel Ridge Regression on log1p(daily_rate) with BU x Tier-1 fixed effects
    base_year = int(train["year"].min())
    X_train = train[["series_id", "business_unit", "tier1", "month", "year"]].copy()
    X_train["month"] = X_train["month"].astype(str)
    X_train["year_t"] = X_train["year"] - base_year
    y_train = np.log1p(train["daily_rate"].clip(lower=0.0))

    X_test = test[["series_id", "business_unit", "tier1", "month", "year"]].copy()
    X_test["month"] = X_test["month"].astype(str)
    X_test["year_t"] = X_test["year"] - base_year

    ridge_pipe = make_pipeline(
        ColumnTransformer(
            [
                (
                    "cat",
                    OneHotEncoder(handle_unknown="ignore"),
                    ["series_id", "business_unit", "tier1", "month"],
                ),
                ("num", StandardScaler(), ["year_t"]),
            ]
        ),
        Ridge(alpha=CONFIG.ridge_alpha),
    )
    ridge_pipe.fit(X_train, y_train)
    pred_daily_rate = np.expm1(ridge_pipe.predict(X_test))
    pred_ridge = pd.Series(pred_daily_rate * td_forecast, index=full_grid)

    # Combine predictions into a clean comparison table
    results_df = pd.DataFrame(
        {
            "actual_eur": act,
            "naive_eur": pred_naive,
            "drift_eur": pred_drift,
            "ridge_eur": pred_ridge,
        }
    ).reset_index()
    results_df["ridge_abs_err"] = (results_df["ridge_eur"] - results_df["actual_eur"]).abs()
    results_df["ridge_pct_err"] = np.where(
        results_df["actual_eur"] != 0,
        (results_df["ridge_eur"] - results_df["actual_eur"]) / results_df["actual_eur"] * 100.0,
        np.nan,
    )

    _drift_sum = float(results_df["drift_eur"].sum())
    _ridge_sum = float(results_df["ridge_eur"].sum())
    results_df["hybrid_eur"] = results_df["ridge_eur"] * (_drift_sum / _ridge_sum if _ridge_sum != 0 else 1.0)

    metrics = {
        "actual_total_eur": round(float(act.sum()), 2),
        "trading_days_mar26": td_forecast,
        "trading_days_source": "ex-ante calendar weekdays (Mon-Fri)",
        "models": {
            "Seasonal Naive": _evaluate(pred_naive, act),
            "Drift-Adjusted Naive": _evaluate(pred_drift, act),
            "Panel Ridge (Log Daily Rate)": _evaluate(pred_ridge, act),
        },
    }
    return results_df.round(2), {**(metrics), "hybrid": _evaluate(results_df["actual_eur"], results_df["hybrid_eur"])}


def _month_weekdays(year: int, month: int) -> int:
    """Return Mon-Fri weekday count for a given (year, month)."""
    return _calendar_trading_days(int(year), int(month))


def run_posthoc_diagnostics(df: pd.DataFrame) -> dict:
    """Compute post-hoc bias bridge, hybrid share test, and 3-origin rolling backtest."""
    td = (
        df.groupby(["year", "month"])["post_date"]
        .nunique()
        .rename("erp_days")
        .reset_index()
    )
    td["weekdays"] = [_month_weekdays(r.year, r.month) for r in td.itertuples()]

    g = (
        df.groupby(["business_unit", "tier1", "year", "month"])["sales_eur"]
        .sum()
        .reset_index()
        .merge(td, on=["year", "month"], how="left")
    )
    g["series_id"] = g["business_unit"] + "|" + g["tier1"]
    g["month_s"] = g["month"].astype(str)
    g["year_t"] = g["year"] - 2024
    g["is_2026"] = (g["year"] == 2026).astype(float)

    train_mar26 = g[~((g["year"] == 2026) & (g["month"] == 3))].copy()
    test_mar26 = g[(g["year"] == 2026) & (g["month"] == 3)].sort_values(["business_unit", "tier1"]).copy()
    act_mar26 = test_mar26["sales_eur"].values

    def _fit_ridge(
        tr: pd.DataFrame, te: pd.DataFrame, denom: str, smear: bool, step26: bool
    ) -> np.ndarray:
        y_tr = np.log1p(tr["sales_eur"].values / tr[denom].values)
        num_cols = ["year_t", "is_2026"] if step26 else ["year_t"]
        feat_cols = ["series_id", "business_unit", "tier1", "month_s"] + num_cols
        pipe = make_pipeline(
            ColumnTransformer(
                [
                    (
                        "cat",
                        OneHotEncoder(handle_unknown="ignore"),
                        ["series_id", "business_unit", "tier1", "month_s"],
                    ),
                    ("num", StandardScaler(), num_cols),
                ]
            ),
            Ridge(alpha=CONFIG.ridge_alpha),
        )
        pipe.fit(tr[feat_cols], y_tr)
        factor = (
            float(np.mean(np.exp(y_tr - pipe.predict(tr[feat_cols]))))
            if smear
            else 1.0
        )
        pred_log = pipe.predict(te[feat_cols])
        return np.maximum(0.0, (np.exp(pred_log) * factor - 1.0) * te["weekdays"].values)

    bridge = []
    for label, denom, smear, step26 in [
        ("1. Baseline (ERP posting days, no smearing)", "erp_days", False, False),
        ("2. + Weekday training denominators (171 vs 176 days)", "weekdays", False, False),
        ("3. + Weekday denominators + Duan smearing", "weekdays", True, False),
        ("4. + Weekday denom + smearing + 2026 step indicator", "weekdays", True, True),
    ]:
        pred = _fit_ridge(train_mar26, test_mar26, denom, smear, step26)
        bridge.append(
            {
                "step": label,
                "wape_pct": round(
                    float(np.abs(pred - act_mar26).sum() / act_mar26.sum() * 100), 2
                ),
                "bias_pct": round(
                    float((pred.sum() - act_mar26.sum()) / act_mar26.sum() * 100), 2
                ),
            }
        )

    origins = [
        ("Mar 2025", 2025, 3, [1, 2]),
        ("Feb 2026", 2026, 2, [1]),
        ("Mar 2026", 2026, 3, [1, 2]),
    ]
    rolling = []
    feb26_isolation = {}
    for label, yr, mo, ytd_mos in origins:
        tr = g[(g["year"] < yr) | ((g["year"] == yr) & (g["month"] < mo))].copy()
        te = (
            g[(g["year"] == yr) & (g["month"] == mo)]
            .sort_values(["business_unit", "tier1"])
            .copy()
        )
        idx = pd.MultiIndex.from_frame(te[["business_unit", "tier1"]])
        act_v = te["sales_eur"].values

        prev_mo = (
            g[(g["year"] == yr - 1) & (g["month"] == mo)]
            .set_index(["business_unit", "tier1"])["sales_eur"]
            .reindex(idx)
        )
        ytd_prev = (
            g[(g["year"] == yr - 1) & (g["month"].isin(ytd_mos))]
            .groupby(["business_unit", "tier1"])["sales_eur"]
            .sum()
            .reindex(idx)
        )
        ytd_curr = (
            g[(g["year"] == yr) & (g["month"].isin(ytd_mos))]
            .groupby(["business_unit", "tier1"])["sales_eur"]
            .sum()
            .reindex(idx)
        )
        pred_drift = (prev_mo * (ytd_curr / ytd_prev)).values

        pred_base = _fit_ridge(tr, te, "erp_days", False, False)
        pred_wd = _fit_ridge(tr, te, "weekdays", False, False)
        pred_sm = _fit_ridge(tr, te, "erp_days", True, False)
        pred_cal = _fit_ridge(tr, te, "weekdays", True, False)
        pred_hyb = pred_base * (pred_drift.sum() / pred_base.sum())

        def _m(p: np.ndarray) -> tuple[float, float]:
            w = round(float(np.abs(p - act_v).sum() / act_v.sum() * 100), 2)
            b = round(float((p.sum() - act_v.sum()) / act_v.sum() * 100), 2)
            return w, b

        dw, db = _m(pred_drift)
        bw, bb = _m(pred_base)
        ww, wb = _m(pred_wd)
        sw, sb = _m(pred_sm)
        cw, cb = _m(pred_cal)
        hw, hb = _m(pred_hyb)

        rolling.append(
            {
                "origin": label,
                "drift_wape": dw,
                "drift_bias": db,
                "base_wape": bw,
                "base_bias": bb,
                "wd_only_wape": ww,
                "wd_only_bias": wb,
                "smear_only_wape": sw,
                "smear_only_bias": sb,
                "cal_wape": cw,
                "cal_bias": cb,
                "hybrid_wape": hw,
                "hybrid_bias": hb,
            }
        )
        if label == "Feb 2026":
            feb26_isolation = {
                "base": {"wape": bw, "bias": bb},
                "weekday_only": {"wape": ww, "bias": wb},
                "smear_only": {"wape": sw, "bias": sb},
                "calibrated": {"wape": cw, "bias": cb},
            }

    return {
        "bias_bridge": bridge,
        "rolling_origins": rolling,
        "feb2026_isolation": feb26_isolation,
    }
