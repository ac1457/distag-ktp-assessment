"""
Main entry point for the Distag QCS / University of Essex KTP Assessment.
Runs Steps 1–4 end-to-end and generates outputs/Distag_Sales_Dashboard.html.
"""

import argparse
import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from data_prep import by_dimension, load_and_clean, quality_report, yearly_summary
from task2_forecast import run_march_2026_forecast
from task3_insights import run_task3_insights
from dashboard import build_dashboard

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Distag QCS Sales Analytics & Forecasting Pipeline"
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=ROOT / "data" / "Distag KTP Candidate Assessment_EssexUni Final.xlsx",
        help="Path to the raw ERP Excel workbook.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "outputs",
        help="Directory for generated tables and HTML dashboard.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    tables_dir = args.output_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    logger.info("1/4 Loading and auditing raw ERP data from %s", args.input.name)
    df = load_and_clean(str(args.input))
    audit = quality_report(df)
    (tables_dir / "data_quality_audit.json").write_text(
        json.dumps(audit, indent=2), encoding="utf-8"
    )
    logger.info("    Loaded %s rows (%s credit notes flagged)", f"{audit['rows']:,}", audit["negative_rows"])

    logger.info("2/4 Exporting Task 1 YoY sales summaries...")
    yearly_summary(df).round(2).to_csv(tables_dir / "task1_overall.csv")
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
    logger.info("Done! Dashboard saved to: %s", dash_path)


if __name__ == "__main__":
    main()