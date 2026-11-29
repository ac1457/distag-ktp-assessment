"""
Step 1: Data Loading, ERP Hygiene Audit, Calendar Features & Safe Task 1 Aggregations
Distag QCS / University of Essex KTP - Candidate Assessment
"""

from pathlib import Path

import numpy as np
import pandas as pd

from config import CONFIG

SRC_DEFAULT = Path(__file__).resolve().parent.parent / CONFIG.default_input_path

TIER1_LABELS = {
    "1.T": "1.T - Trailer Parts",
    "2.H": "2.H - Hydraulics",
    "3.B": "3.B - Belts",
    "4.P": "4.P - PowerDrive",
    "5.A": "5.A - Agri-Parts",
    "6.O": "6.O - OEM Components",
}


def load_and_clean(path: str | Path = SRC_DEFAULT) -> pd.DataFrame:
    """Load Master Data sheet, validate schema by name, preserve nulls, and add audit flags."""
    df = pd.read_excel(path, sheet_name=CONFIG.sheet_name)

    # Normalise whitespace/newlines in raw headers and validate by name
    df.columns = [" ".join(str(c).split()) for c in df.columns]
    missing = [col for col in CONFIG.column_map if col not in df.columns]
    if missing:
        raise ValueError(
            f"ERP schema validation failed. Missing required columns: {missing}. "
            f"Found columns: {list(df.columns)}"
        )

    df = df[list(CONFIG.column_map.keys())].rename(columns=CONFIG.column_map)
    df["post_date"] = pd.to_datetime(df["post_date"])

    text_cols = [
        "tier1", "tier2", "tier3", "customer",
        "sales_manager", "region", "business_unit",
    ]
    for col in text_cols:
        # Strip whitespace while preserving true NaN values for the quality audit
        df[col] = df[col].where(df[col].isna(), df[col].astype(str).str.strip())

    # Standardise business unit label and add readable Tier-1 names
    df["business_unit"] = df["business_unit"].replace({"Tullow(DEF)": "Tullow"})
    df["tier1_label"] = df["tier1"].map(TIER1_LABELS).fillna(df["tier1"])

    # Calendar fields
    df["year"] = df["post_date"].dt.year
    df["month"] = df["post_date"].dt.month

    # Explicit ERP audit flags (retained for accounting integrity; not dropped)
    df["is_credit_note"] = df["sales_eur"] < 0
    df["is_zero_val"] = df["sales_eur"] == 0
    df["is_exact_dup"] = df.duplicated(keep="first")
    df["manager_type"] = np.where(
        df["sales_manager"].isin(["Inter", "Office"]),
        "Non-Rep Account",
        "Sales Rep",
    )
    return df


def quality_report(df: pd.DataFrame) -> dict:
    """Generate a reproducible ERP data-hygiene audit dictionary."""
    gross_pos = float(df.loc[df["sales_eur"] > 0, "sales_eur"].sum())
    credit_val = float(df.loc[df["is_credit_note"], "sales_eur"].sum())
    dup_val = float(df.loc[df["is_exact_dup"], "sales_eur"].sum())

    trading_days = (
        df.groupby(["year", "month"])["post_date"]
        .nunique()
        .unstack("year")
        .to_dict()
    )

    return {
        "rows": int(len(df)),
        "null_cells": int(df.isna().sum().sum()),
        "date_range": [str(df["post_date"].min().date()), str(df["post_date"].max().date())],
        "negative_rows": int(df["is_credit_note"].sum()),
        "negative_eur": round(credit_val, 2),
        "credit_rate_pct": round(abs(credit_val) / gross_pos * 100, 2) if gross_pos else 0.0,
        "zero_rows": int(df["is_zero_val"].sum()),
        "exact_duplicate_rows": int(df["is_exact_dup"].sum()),
        "exact_duplicate_eur": round(dup_val, 2),
        "unique_customers": int(df["customer"].nunique()),
        "unique_managers": int(df["sales_manager"].nunique()),
        "tier_counts": {t: int(df[t].nunique()) for t in ("tier1", "tier2", "tier3")},
        "trading_days_by_year_month": trading_days,
    }


def yearly_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Task 1.1: Overall Q1 sales, YoY € value, and YoY %."""
    t = df.groupby("year")["sales_eur"].sum()
    return pd.DataFrame({
        "total_eur": t,
        "yoy_eur": t.diff(),
        "yoy_pct": t.pct_change(),
    })


def by_dimension(df: pd.DataFrame, dim: str) -> pd.DataFrame:
    """Task 1.2–1.4: Yearly totals, YoY € value, and safe YoY % (no inf on zero base)."""
    p = df.pivot_table(
        index=dim, columns="year", values="sales_eur", aggfunc="sum", fill_value=0.0
    ).reindex(columns=list(CONFIG.report_years), fill_value=0.0)
    p["yoy_25_vs_24_eur"] = p[2025] - p[2024]
    p["yoy_25_vs_24_pct"] = np.where(p[2024] != 0, p["yoy_25_vs_24_eur"] / p[2024], np.nan)
    p["yoy_26_vs_25_eur"] = p[2026] - p[2025]
    p["yoy_26_vs_25_pct"] = np.where(p[2025] != 0, p["yoy_26_vs_25_eur"] / p[2025], np.nan)
    total_26 = p[2026].sum()
    p["share_2026_pct"] = p[2026] / total_26 if total_26 else 0.0
    return p.sort_values(by=2026, ascending=False)


if __name__ == "__main__":
    df = load_and_clean()
    print("Audit Report:", quality_report(df))
    print("\nOverall Yearly Summary:\n", yearly_summary(df))
    print("\nBusiness Unit Summary:\n", by_dimension(df, "business_unit"))
