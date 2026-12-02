"""Behavioral unit tests for Distag QCS ingestion, analytics, and zero-leakage forecasting."""

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest

from config import CONFIG
from dashboard import _fig_html, build_dashboard
from data_prep import by_dimension, load_and_clean, quality_report, yearly_summary
from task2_forecast import _evaluate, run_march_2026_forecast, run_posthoc_diagnostics
from task3_insights import run_task3_insights


def test_fig_html_loads_plotlyjs_once() -> None:
    """Only the first chart should embed Plotly.js; subsequent charts should reuse it."""
    fig = go.Figure(go.Bar(x=["A"], y=[1]))
    first = _fig_html(fig, "first_chart", include_plotlyjs=True)
    subsequent = _fig_html(fig, "second_chart", include_plotlyjs=False)

    assert "plotly.js" in first
    assert "plotly.js" not in subsequent
    assert '"responsive": true' in first
    assert '"responsive": true' in subsequent
    assert '"displayModeBar": false' in first
    assert '"displayModeBar": false' in subsequent


@pytest.fixture
def sample_erp_df() -> pd.DataFrame:
    """Minimal synthetic ERP dataset spanning Q1 2024-2026."""
    rows = []
    for yr, scale in [(2024, 1.0), (2025, 1.1), (2026, 1.2)]:
        for m in (1, 2, 3):
            rows.append(
                {
                    "year": yr,
                    "month": m,
                    "post_date": pd.Timestamp(year=yr, month=m, day=10),
                    "business_unit": "Tullow",
                    "region": "ROI",
                    "sales_manager": "Rep A",
                    "tier1": "1.T",
                    "tier2": "Sub A",
                    "tier3": "Cat 1",
                    "tier1_label": "1.T - Trailer Parts",
                    "customer": "C1",
                    "sales_eur": 1000.0 * scale,
                    "is_credit_note": False,
                    "is_exact_dup": False,
                    "is_zero_val": False,
                }
            )
            rows.append(
                {
                    "year": yr,
                    "month": m,
                    "post_date": pd.Timestamp(year=yr, month=m, day=12),
                    "business_unit": "Ipswich",
                    "region": "UK",
                    "sales_manager": "Rep B",
                    "tier1": "4.P",
                    "tier2": "Sub B",
                    "tier3": "Cat 2",
                    "tier1_label": "4.P - PowerDrive",
                    "customer": "C2",
                    "sales_eur": 500.0 * scale,
                    "is_credit_note": False,
                    "is_exact_dup": False,
                    "is_zero_val": False,
                }
            )
    return pd.DataFrame(rows)


def test_load_and_clean_maps_by_name_and_preserves_nulls(tmp_path: Path) -> None:
    """Shuffled ERP column order must map by header name and keep nulls as NaN."""
    raw = pd.DataFrame(
        {
            "Business Unit": ["Tullow(DEF)"],
            "Customer Sales: Amt (VAT Exc) (€)": [250.0],
            "Customer: \nRegion ": [" ROI "],
            "Customer: Sales Manager": ["Rep A"],
            "Customer: Name": [None],
            "Product Tier 3": ["Cat 1"],
            "Product Tier 2": ["Sub A"],
            "Product  Tier 1": ["1.T"],
            "Post Date": ["2026-01-15"],
        }
    )
    xlsx_path = tmp_path / "synthetic_erp.xlsx"
    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        raw.to_excel(writer, sheet_name=CONFIG.sheet_name, index=False)

    cleaned = load_and_clean(xlsx_path)
    assert cleaned.loc[0, "business_unit"] == "Tullow"
    assert cleaned.loc[0, "region"] == "ROI"
    assert cleaned.loc[0, "sales_eur"] == 250.0
    assert pd.isna(cleaned.loc[0, "customer"])


def test_load_and_clean_raises_on_missing_column(tmp_path: Path) -> None:
    """Missing a required ERP column must raise a descriptive ValueError."""
    raw = pd.DataFrame({"Post Date": ["2026-01-15"], "Business Unit": ["Tullow"]})
    xlsx_path = tmp_path / "bad_erp.xlsx"
    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        raw.to_excel(writer, sheet_name=CONFIG.sheet_name, index=False)

    with pytest.raises(ValueError, match="Missing required columns"):
        load_and_clean(xlsx_path)


def test_evaluate_computes_exact_mae_and_wape() -> None:
    """Verify _evaluate against hand-calculated MAE and aggregate WAPE."""
    idx = pd.MultiIndex.from_tuples(
        [("Tullow", "1.T"), ("Ipswich", "4.P")], names=["business_unit", "tier1"]
    )
    actual = pd.Series([100.0, 300.0], index=idx)
    pred = pd.Series([120.0, 260.0], index=idx)
    res = _evaluate(pred, actual)
    assert res["mae_eur"] == 30.0
    assert res["wape_pct"] == 15.0


def test_forecast_zero_leakage_and_finite_predictions(sample_erp_df: pd.DataFrame) -> None:
    """Perturbing hold-out sales AND changing hold-out date count must not alter predictions."""
    res_base, _ = run_march_2026_forecast(sample_erp_df)

    cutoff = pd.Timestamp(CONFIG.train_end_date)
    perturbed = sample_erp_df.copy()
    mask = perturbed["post_date"] > cutoff
    perturbed.loc[mask, "sales_eur"] *= 10.0
    keep_first_holdout = ~mask | (perturbed.index == perturbed[mask].index[0])
    perturbed = perturbed[keep_first_holdout].reset_index(drop=True)
    res_perturbed, _ = run_march_2026_forecast(perturbed)

    for col in ("naive_eur", "drift_eur", "ridge_eur", "hybrid_eur"):
        assert np.isfinite(res_base[col]).all()
        assert np.allclose(res_base[col].values, res_perturbed[col].values)


def test_task3_pareto_exact_80pct_boundary() -> None:
    """When top 2 customers hit exactly 80.0% of revenue, cutoff must be 2 (not 3)."""
    df = pd.DataFrame(
        {
            "year": [2026, 2026, 2026, 2026],
            "business_unit": ["Tullow"] * 4,
            "tier1_label": ["1.T - Trailer Parts"] * 4,
            "customer": ["C1", "C2", "C3", "C4"],
            "sales_eur": [500.0, 300.0, 100.0, 100.0],
        }
    )
    summary, pareto_df, _, _ = run_task3_insights(df)
    n_80 = summary["pareto_2026"]["customers_for_80pct_rev"]
    assert n_80 == 2
    assert pareto_df.iloc[:n_80]["sales_2026_eur"].sum() / df["sales_eur"].sum() >= 0.80


def test_yearly_summary_reconciles_to_the_euro(sample_erp_df: pd.DataFrame) -> None:
    """Aggregated yearly totals must match raw sales_eur within €0.01."""
    yr = yearly_summary(sample_erp_df)
    assert np.isclose(
        yr["total_eur"].sum(),
        sample_erp_df["sales_eur"].sum(),
        atol=CONFIG.reconciliation_tol_eur,
    )


def test_by_dimension_reconciles_totals(sample_erp_df: pd.DataFrame) -> None:
    """Dimension breakdowns must sum to the exact same total as yearly_summary."""
    bu = by_dimension(sample_erp_df, "business_unit")
    yr = yearly_summary(sample_erp_df)
    for y in CONFIG.report_years:
        assert np.isclose(bu[y].sum(), yr.loc[y, "total_eur"], atol=CONFIG.reconciliation_tol_eur)


def test_quality_report_counts_rows_and_customers(sample_erp_df: pd.DataFrame) -> None:
    """Audit report must accurately count rows and unique customers."""
    report = quality_report(sample_erp_df)
    assert report["rows"] == len(sample_erp_df)
    assert report["unique_customers"] == 2


def test_posthoc_diagnostics_reproduces_bridge_and_rolling(sample_erp_df: pd.DataFrame) -> None:
    """Post-hoc diagnostics must return 4 bridge steps and 3 rolling origins."""
    diag = run_posthoc_diagnostics(sample_erp_df)
    assert len(diag["bias_bridge"]) == 4
    assert len(diag["rolling_origins"]) == 3
    assert "weekday_only" in diag["feb2026_isolation"]


def test_dashboard_renders_offline_with_yoy_tables(
    sample_erp_df: pd.DataFrame, tmp_path: Path
) -> None:
    """Dashboard HTML must bundle Plotly inline and include BU and Region YoY tables."""
    fc_df, fc_metrics = run_march_2026_forecast(sample_erp_df)
    t3_sum, pareto_df, churn_df, ret_df = run_task3_insights(sample_erp_df)
    out_html = build_dashboard(
        df=sample_erp_df,
        forecast_df=fc_df,
        forecast_metrics=fc_metrics,
        task3_summary=t3_sum,
        pareto_df=pareto_df,
        churn_df=churn_df,
        returns_df=ret_df,
        out_path=tmp_path / "dash.html",
    )
    html_text = out_html.read_text(encoding="utf-8")
    assert 'src="https://cdn.plot.ly' not in html_text
    assert "plotly.js" in html_text
    assert "Business Unit YoY Summary" in html_text
    assert "Customer Region YoY Summary" in html_text
