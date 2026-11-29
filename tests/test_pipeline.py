"""Unit tests for Distag QCS analytics, reconciliation, and forecasting invariants."""

import numpy as np
import pandas as pd
import pytest

from config import CONFIG
from data_prep import by_dimension, quality_report, yearly_summary


@pytest.fixture
def sample_erp_df() -> pd.DataFrame:
    """Minimal synthetic ERP dataset matching cleaned schema."""
    return pd.DataFrame(
        {
            "year": [2024, 2024, 2025, 2025, 2026, 2026],
            "month": [1, 2, 1, 2, 1, 2],
            "post_date": pd.to_datetime(
                ["2024-01-10", "2024-02-10", "2025-01-10", "2025-02-10", "2026-01-10", "2026-02-10"]
            ),
            "business_unit": ["Tullow", "Ipswich", "Tullow", "Ipswich", "Tullow", "Ipswich"],
            "region": ["ROI", "UK", "ROI", "UK", "ROI", "UK"],
            "sales_manager": ["Rep A", "Rep B", "Rep A", "Rep B", "Rep A", "Rep B"],
            "tier1": ["1.T", "4.P"] * 3,
            "tier2": ["Sub A", "Sub B"] * 3,
            "tier3": ["Cat 1", "Cat 2"] * 3,
            "tier1_label": ["1.T - Trailer", "4.P - PowerDrive"] * 3,
            "customer": ["C1", "C2", "C1", "C2", "C1", "C3"],
            "sales_eur": [1000.0, 500.0, 1200.0, 400.0, 1500.0, -100.0],
            "is_credit_note": [False, False, False, False, False, True],
            "is_exact_dup": [False, False, False, False, False, False],
            "is_zero_val": [False, False, False, False, False, False],
        }
    )


def test_config_zero_leakage_boundary() -> None:
    """Training cutoff must strictly precede the March 2026 forecast window."""
    train_end = pd.Timestamp(CONFIG.train_end_date)
    forecast_start = pd.Timestamp(year=CONFIG.forecast_year, month=CONFIG.forecast_month, day=1)
    assert train_end < forecast_start
    assert CONFIG.ridge_alpha > 0


def test_yearly_summary_reconciles_to_the_euro(sample_erp_df: pd.DataFrame) -> None:
    """Aggregated yearly totals must match raw sales_eur within €0.01."""
    yr = yearly_summary(sample_erp_df)
    assert np.isclose(
        yr["total_eur"].sum(),
        sample_erp_df["sales_eur"].sum(),
        atol=CONFIG.reconciliation_tol_eur,
    )
    assert np.isclose(yr.loc[2025, "yoy_eur"], 100.0)
    assert np.isclose(yr.loc[2025, "yoy_pct"], 100.0 / 1500.0)


def test_by_dimension_reconciles_totals(sample_erp_df: pd.DataFrame) -> None:
    """Dimension breakdowns must sum to the exact same total as yearly_summary."""
    bu = by_dimension(sample_erp_df, "business_unit")
    yr = yearly_summary(sample_erp_df)
    for y in (2024, 2025, 2026):
        assert np.isclose(bu[y].sum(), yr.loc[y, "total_eur"], atol=CONFIG.reconciliation_tol_eur)


def test_quality_report_counts_credit_notes(sample_erp_df: pd.DataFrame) -> None:
    """Audit report must accurately count rows, credit notes, and unique customers."""
    report = quality_report(sample_erp_df)
    assert report["rows"] == len(sample_erp_df)
    assert report["negative_rows"] == 1
    assert report["unique_customers"] == 3


def test_wape_formula_definition() -> None:
    """Verify aggregate WAPE = sum(|y - y_hat|) / sum(|y|) * 100."""
    actual = np.array([100.0, 200.0, 300.0])
    pred = np.array([110.0, 180.0, 330.0])
    wape = np.sum(np.abs(actual - pred)) / np.sum(np.abs(actual)) * 100.0
    assert np.isclose(wape, (10.0 + 20.0 + 30.0) / 600.0 * 100.0)


def test_pareto_80pct_cutoff_logic() -> None:
    """Verify Pareto concentration calculation on skewed customer revenue."""
    revs = pd.Series([500.0, 300.0, 100.0, 50.0, 50.0]).sort_values(ascending=False)
    cum_share = revs.cumsum() / revs.sum() * 100.0
    n_for_80 = int((cum_share.shift(1, fill_value=0) < 80.0).sum())
    assert n_for_80 == 2
