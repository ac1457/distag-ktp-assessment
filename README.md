cat << 'EOF' > README.md
# Distag QCS — Sales Analytics & Forecasting Pipeline

End-to-end reproducible Python pipeline, March 2026 sales forecasting benchmark, commercial risk diagnostics, and interactive HTML management dashboard built for the **University of Essex & Distag QCS KTP Associate (ML Software Engineer)** assessment.

## Quickstart
1. Place the raw workbook in `data/Distag KTP Candidate Assessment_EssexUni Final.xlsx`.
2. Create and activate the virtual environment:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt


## Project Structure

```text
distag_ktp_assessment/
├── main.py                      # Single CLI entry point (runs Steps 1–4 end-to-end)
├── requirements.txt             # Pinned Python dependencies
├── templates/
│   └── dashboard.html           # Jinja2 HTML/CSS/JS dashboard template
├── src/
│   ├── __init__.py
│   ├── data_prep.py             # Step 1: ERP ingestion, quality audit, Task 1 YoY aggregations
│   ├── task2_forecast.py        # Step 2: Zero-leakage March 2026 forecast (Naive vs. Panel Ridge)
│   ├── task3_insights.py        # Step 3: Pareto concentration, BU retention/churn, credit-note rates
│   └── dashboard.py             # Step 4: Plotly chart builder & Jinja2 HTML renderer
├── data/                        # Place raw ERP Excel workbook here (excluded from Git)
└── outputs/                     # Generated CSVs, JSON audits, and Distag_Sales_Dashboard.html