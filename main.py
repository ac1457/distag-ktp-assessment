"""
Main entry point for the Distag QCS / University of Essex KTP Assessment.
Runs Steps 1–4 end-to-end and generates outputs/Distag_Sales_Dashboard.html
plus an auditable outputs/run_manifest.json.
"""

import argparse
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from config import CONFIG
from dashboard import build_dashboard
from data_prep import by_dimension, load_and_clean, quality_report, yearly_summary
from task2_forecast import run_march_2026_forecast, run_posthoc_diagnostics
from task3_insights import run_task3_insights

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments with defaults sourced from src/config.py."""
    parser = argparse.ArgumentParser(
        description="Distag QCS Sales Analytics & Forecasting Pipeline"
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=ROOT / CONFIG.default_input_path,
        help="Path to the raw ERP Excel workbook.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / CONFIG.default_output_dir,
        help="Directory for generated tables, manifest, and HTML dashboard.",
    )
    return parser.parse_args()


def main() -> None:
    """Execute the full analytics, forecasting, and reporting pipeline."""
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

    logger.info("1/4 Loading and auditing raw ERP data from %s", args.input.name)
    df = load_and_clean(str(args.input))
    audit = quality_report(df)
    (tables_dir / "data_quality_audit.json").write_text(
        json.dumps(audit, indent=2), encoding="utf-8"
    )
    logger.info(
        "    Loaded %s rows (%s credit notes flagged)",
        f"{audit['rows']:,}",
        audit["negative_rows"],
    )

    logger.info("2/4 Exporting Task 1 YoY sales summaries & verifying reconciliation...")
    yr_summary = yearly_summary(df)
    raw_total = float(df["sales_eur"].sum())
    agg_total = float(yr_summary["total_eur"].sum())
    if abs(raw_total - agg_total) > CONFIG.reconciliation_tol_eur:
        raise ValueError(
            f"Euro reconciliation failed: raw (€{raw_total:,.2f}) != aggregated (€{agg_total:,.2f})"
        )
    logger.info("    Reconciled to the euro: €%s", f"{raw_total:,.2f}")

    yr_summary.round(2).to_csv(tables_dir / "task1_overall.csv")
    for name, col in [
        ("business_unit", "business_unit"),
        ("region", "region"),
        ("sales_manager", "sales_manager"),
        ("tier1", "tier1_label"),
    ]:
        by_dimension(df, col).round(2).to_csv(tables_dir / f"task1_{name}.csv")

    logger.info("3/4 Running Task 2 zero-leakage March 2026 forecast...")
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
    logger.info("    Best model (Panel Ridge) achieved %.2f%% WAPE", ridge_wape)

    logger.info("4/4 Running Task 3 commercial insights & rendering HTML dashboard...")
    t3_summary, pareto_df, churn_df, returns_df = run_task3_insights(df)
    pareto_df.to_csv(tables_dir / "task3_pareto_2026.csv", index=False)
    churn_df.to_csv(tables_dir / "task3_churn_by_bu.csv", index=False)
    returns_df.to_csv(tables_dir / "task3_returns_by_tier1.csv", index=False)

    dash_path = build_dashboard(
        df=df,
        forecast_df=forecast_df,
        forecast_metrics=forecast_metrics,
        task3_summary=t3_summary,
        pareto_df=pareto_df,
        churn_df=churn_df,
        returns_df=returns_df,
        out_path=args.output_dir / "Distag_Sales_Dashboard.html",
    )

    manifest = {
        "run_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "input_file": str(args.input),
        "config": {
            "train_end_date": CONFIG.train_end_date,
            "forecast_year": CONFIG.forecast_year,
            "forecast_month": CONFIG.forecast_month,
            "ridge_alpha": CONFIG.ridge_alpha,
            "random_state": CONFIG.random_state,
        },
        "reconciliation": {
            "raw_total_eur": round(raw_total, 2),
            "aggregated_total_eur": round(agg_total, 2),
            "reconciled": True,
        },
        "data_audit_summary": {
            "rows": audit["rows"],
            "negative_rows": audit["negative_rows"],
            "unique_customers": audit["unique_customers"],
        },
        "forecast_models": forecast_metrics["models"],
        "pareto_2026": t3_summary["pareto_2026"],
        "dashboard_path": str(dash_path),
    }
    manifest_path = args.output_dir / "run_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    logger.info("Done! Dashboard saved to: %s", dash_path)
    logger.info("Run manifest saved to: %s", manifest_path)


if __name__ == "__main__":
    main()
