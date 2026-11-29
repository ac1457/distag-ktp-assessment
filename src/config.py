"""Centralised configuration and schema constants for the Distag QCS pipeline."""

from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class PipelineConfig:
    """Immutable configuration for reproducible runs."""

    default_input_path: Path = Path("data/Distag KTP Candidate Assessment_EssexUni Final.xlsx")
    default_output_dir: Path = Path("outputs")
    sheet_name: str = "Master Data "

    # Zero-leakage forecasting window
    train_end_date: str = "2026-02-28"
    forecast_year: int = 2026
    forecast_month: int = 3
    report_years: tuple[int, ...] = (2024, 2025, 2026)

    # Model hyperparameters
    ridge_alpha: float = 0.1
    random_state: int = 42

    # Reconciliation tolerance (€)
    reconciliation_tol_eur: float = 0.01

    # Whitespace-normalised raw ERP header -> internal column name
    column_map: dict[str, str] = field(
        default_factory=lambda: {
            "Post Date": "post_date",
            "Product Tier 1": "tier1",
            "Product Tier 2": "tier2",
            "Product Tier 3": "tier3",
            "Customer: Name": "customer",
            "Customer: Sales Manager": "sales_manager",
            "Customer: Region": "region",
            "Customer Sales: Amt (VAT Exc) (€)": "sales_eur",
            "Business Unit": "business_unit",
        }
    )


CONFIG = PipelineConfig()
