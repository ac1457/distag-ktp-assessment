"""
Step 3: Task 3 - Additional Commercial Insights & Risk Diagnostics
1. Customer Pareto / Concentration Risk (Q1 2026)
2. Customer Retention & Revenue Churn by Business Unit (2025 -> 2026)
3. Credit Note / Return Rates by Product Tier-1
"""

import json
from pathlib import Path

import pandas as pd

from config import CONFIG
from data_prep import load_and_clean


def run_task3_insights(df: pd.DataFrame) -> tuple[dict, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compute Pareto concentration, BU retention/churn, and credit-note leakage."""
    fc_year = CONFIG.forecast_year
    prior_year = fc_year - 1

    # 1. Customer Pareto Concentration
    c26 = (
        df[df["year"] == fc_year]
        .groupby("customer")["sales_eur"]
        .sum()
        .sort_values(ascending=False)
    )
    total_26 = float(c26.sum())
    pareto_df = pd.DataFrame({
        "customer": c26.index,
        "sales_2026_eur": c26.values,
        "cum_share_pct": (c26.cumsum().values / total_26) * 100 if total_26 else 0.0,
        "rank": range(1, len(c26) + 1),
    })
    n_80 = min(int((pareto_df["cum_share_pct"] < 80.0).sum()) + 1, len(pareto_df)) if len(pareto_df) else 0

    pareto_summary = {
        "active_customers_2026": int(len(c26)),
        "top10_share_pct": round(float(c26.head(10).sum() / total_26 * 100), 2) if total_26 else 0.0,
        "top20_share_pct": round(float(c26.head(20).sum() / total_26 * 100), 2) if total_26 else 0.0,
        "customers_for_80pct_rev": n_80,
        "pct_customers_for_80pct_rev": round(n_80 / len(c26) * 100, 1) if len(c26) else 0.0,
    }

    # 2. Customer Retention & Revenue Churn by Business Unit (dynamic BU discovery)
    churn_rows = []
    for bu in sorted(df["business_unit"].dropna().unique()):
        sub = df[df["business_unit"] == bu]
        c25 = set(sub[sub["year"] == prior_year]["customer"].dropna().unique())
        c26_set = set(sub[sub["year"] == fc_year]["customer"].dropna().unique())
        retained = c25 & c26_set
        churned = c25 - c26_set
        new_cust = c26_set - c25

        churn_rev = float(sub[(sub["year"] == prior_year) & (sub["customer"].isin(churned))]["sales_eur"].sum())
        new_rev = float(sub[(sub["year"] == fc_year) & (sub["customer"].isin(new_cust))]["sales_eur"].sum())
        retention_pct = round(len(retained) / len(c25) * 100, 1) if c25 else 0.0

        churn_rows.append({
            "business_unit": bu,
            "customers_2025": len(c25),
            "retained_count": len(retained),
            "retention_rate_pct": retention_pct,
            "churned_count": len(churned),
            "churned_rev_eur": round(churn_rev, 2),
            "new_count": len(new_cust),
            "new_rev_eur": round(new_rev, 2),
            "net_customer_rev_delta_eur": round(new_rev - churn_rev, 2),
        })
    churn_df = pd.DataFrame(churn_rows)

    # 3. Credit Note / Return Rate by Product Tier-1 (All Years)
    pos_t1 = df[df["sales_eur"] > 0].groupby("tier1_label")["sales_eur"].sum()
    neg_t1 = df[df["sales_eur"] < 0].groupby("tier1_label")["sales_eur"].sum().abs()
    neg_cnt = df[df["sales_eur"] < 0].groupby("tier1_label")["sales_eur"].count()
    returns_df = pd.DataFrame({
        "gross_sales_eur": pos_t1,
        "credits_eur": neg_t1,
        "credit_rows": neg_cnt,
    }).fillna(0)
    returns_df["credit_rate_pct"] = (returns_df["credits_eur"] / returns_df["gross_sales_eur"] * 100).round(2)
    returns_df = returns_df.sort_values("credit_rate_pct", ascending=False).reset_index()

    summary = {
        "pareto_2026": pareto_summary,
        "churn_by_bu": churn_rows,
        "returns_by_tier1": returns_df.to_dict(orient="records"),
    }
    return summary, pareto_df.round(2), churn_df, returns_df.round(2)


if __name__ == "__main__":
    out_dir = Path(__file__).resolve().parent.parent / "outputs" / "tables"
    out_dir.mkdir(parents=True, exist_ok=True)

    df = load_and_clean()
    summary, pareto_df, churn_df, returns_df = run_task3_insights(df)

    pareto_df.to_csv(out_dir / "task3_pareto_2026.csv", index=False)
    churn_df.to_csv(out_dir / "task3_churn_2025_to_2026.csv", index=False)
    returns_df.to_csv(out_dir / "task3_returns_by_division.csv", index=False)
    with open(out_dir / "task3_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("=== TASK 3: COMMERCIAL INSIGHTS SUMMARY ===")
    print("Pareto (Q1 2026):", summary["pareto_2026"])
    print("\nCustomer Retention & Revenue Churn (2025 -> 2026):\n", churn_df.to_string(index=False))
    print("\nCredit Note / Return Rates by Tier-1:\n", returns_df.to_string(index=False))
