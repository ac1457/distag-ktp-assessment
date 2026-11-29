
"""Centralised configuration and schema constants for the Distag QCS pipeline."""

from dataclasses import dataclass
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

    # Model hyperparameters
    ridge_alpha: float = 0.1
    random_state: int = 42

    # Reconciliation tolerance (€)
    reconciliation_tol_eur: float = 0.01

    # Expected raw ERP columns for load-time schema validation
    required_columns: tuple[str, ...] = (
        "Document Date",
        "Business Unit",
        "Sales Manager",
        "Tier 1",
        "Line Total (EUR)",
    )


CONFIG = PipelineConfig()
