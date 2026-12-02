"""End-to-end execution entry point for the Distag QCS KTP Candidate Assessment."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import pandas as pd  # noqa: E402

from config import CONFIG  # noqa: E402
from dashboard import build_dashboard  # noqa: E402
from data_prep import (  # noqa: E402
    by_dimension,
    compute_dedup_sensitivity,
    load_and_clean,
    quality_report,
    yearly_summary,
)
from task2_forecast import run_march_2026_forecast, run_posthoc_diagnostics  # noqa: E402
from task3_insights import run_task3_insights  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("distag_pipeline")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the Distag QCS sales analytics, forecasting, and dashboard pipeline."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=ROOT / CONFIG.default_input_path,
        help="Path to raw ERP Excel workbook.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / CONFIG.default_output_dir,
        help="Directory for generated tables, manifest, and HTML dashboard.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.input.exists():
        msg = (
            f"Input ERP workbook not found at '{args.input}'. "
            "Place the Excel file in data/ or pass --input <path>."
        )
        logger.error(msg)
        raise FileNotFoundError(msg)

    tables_dir = args.output_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    # Independent pre-cleaning raw Excel audit for end-to-end reconciliation
    raw_xl = pd.read_excel(args.input, sheet_name=CONFIG.sheet_name)
    raw_xl.columns = [" ".join(str(c).split()) for c in raw_xl.columns]
    raw_sales_col = next(k for k, v in CONFIG.column_map.items() if v == "sales_eur")
    raw_xl_rows = int(len(raw_xl))
    raw_xl_total = float(pd.to_numeric(raw_xl[raw_sales_col], errors="raise").sum())

    logger.info("1/4 Loading & validating ERP transactions from %s", args.input.name)
    df = load_and_clean(args.input)
    audit = quality_report(df)

    logger.info("2/4 Exporting Task 1 YoY sales summaries & verifying reconciliation...")
    yr = yearly_summary(df)
    agg_total = float(yr["total_eur"].sum())
    cleaned_total = float(df["sales_eur"].sum())
    row_match = len(df) == raw_xl_rows
    eur_match = (
        abs(raw_xl_total - cleaned_total) <= CONFIG.reconciliation_tol_eur
        and abs(raw_xl_total - agg_total) <= CONFIG.reconciliation_tol_eur
    )
    is_reconciled = bool(row_match and eur_match)
    if not is_reconciled:
        raise ValueError(
            f"Reconciliation failed: raw_excel=({raw_xl_rows}, €{raw_xl_total:,.2f}) vs "
            f"cleaned=({len(df)}, €{cleaned_total:,.2f}) vs agg=€{agg_total:,.2f}"
        )

    yr.to_csv(tables_dir / "task1_overall_yearly.csv")
    for name, col in [
        ("business_unit", "business_unit"),
        ("region", "region"),
        ("sales_manager", "sales_manager"),
        ("tier1", "tier1_label"),
    ]:
        by_dimension(df, col).round(2).to_csv(tables_dir / f"task1_{name}.csv")

    logger.info("3/4 Running March 2026 forecast & post-hoc diagnostics...")
    forecast_df, forecast_metrics = run_march_2026_forecast(df)
    forecast_df.to_csv(tables_dir / "task2_march2026_forecasts.csv", index=False)
    (tables_dir / "task2_metrics.json").write_text(
        json.dumps(forecast_metrics, indent=2), encoding="utf-8"
    )
    diag_metrics = run_posthoc_diagnostics(df)
    (tables_dir / "task2_diagnostics.json").write_text(
        json.dumps(diag_metrics, indent=2), encoding="utf-8"
    )
    ridge_wape = forecast_metrics["models"]["Panel Ridge (Log Daily Rate)"]["wape_pct"]
    drift_m = forecast_metrics["models"]["Drift-Adjusted Naive"]
    logger.info(
        "    Panel Ridge achieved %.2f%% pooled WAPE (Drift Naive: %.2f%% WAPE, %+.2f%% aggregate bias)",
        ridge_wape,
        drift_m["wape_pct"],
        drift_m["bias_pct"],
    )

    logger.info("4/4 Computing Task 3 commercial insights & building HTML dashboard...")
    task3_summary, pareto_df, churn_df, returns_df = run_task3_insights(df)
    pareto_df.to_csv(tables_dir / "task3_pareto_2026.csv", index=False)
    churn_df.to_csv(tables_dir / "task3_churn_2025_to_2026.csv", index=False)
    returns_df.to_csv(tables_dir / "task3_returns_by_division.csv", index=False)
    (tables_dir / "task3_summary.json").write_text(
        json.dumps(task3_summary, indent=2), encoding="utf-8"
    )

    dashboard_path = args.output_dir / "Distag_Sales_Dashboard.html"
    build_dashboard(
        df=df,
        forecast_df=forecast_df,
        forecast_metrics=forecast_metrics,
        task3_summary=task3_summary,
        pareto_df=pareto_df,
        churn_df=churn_df,
        returns_df=returns_df,
        out_path=dashboard_path,
    )

    input_sha256 = hashlib.sha256(args.input.read_bytes()).hexdigest()[:16]
    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "package_versions": {pkg: __import__("importlib.metadata").metadata.version(pkg) for pkg in ("pandas", "numpy", "scikit-learn", "plotly", "openpyxl")},
        "input_file": Path(args.input).name,
        "input_sha256_prefix": input_sha256,
        "config": {
            "train_end_date": CONFIG.train_end_date,
            "forecast_year": CONFIG.forecast_year,
            "forecast_month": CONFIG.forecast_month,
            "ridge_alpha": CONFIG.ridge_alpha,
        },
        "reconciliation": {
            "raw_excel_rows": raw_xl_rows,
            "cleaned_rows": len(df),
            "raw_excel_total_eur": round(raw_xl_total, 2),
            "cleaned_total_eur": round(cleaned_total, 2),
            "aggregated_yearly_total_eur": round(agg_total, 2),
            "reconciled": is_reconciled,
        },
        "data_audit": audit,
    }
    (args.output_dir / "task1_dedup_sensitivity.json").write_text(json.dumps(compute_dedup_sensitivity(df), indent=2) + "\n", encoding="utf-8")
    (tables_dir / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    logger.info("Pipeline complete -> %s", dashboard_path)


if __name__ == "__main__":
    main()
