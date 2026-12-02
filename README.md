# Distag QCS — Sales Analytics & Forecasting Pipeline

End-to-end reproducible Python pipeline, March 2026 sales forecasting benchmark, commercial risk diagnostics, and interactive HTML management dashboard built for the **University of Essex & Distag QCS KTP Associate (ML Software Engineer)** assessment.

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
├── data/                        # Raw ERP Excel workbook (excluded from Git)
└── outputs/                     # Generated CSVs, JSON audits, and Distag_Sales_Dashboard.html
```

## Quickstart

1. **Create the local directory (`mkdir -p data`) and place the raw workbook** at `data/Distag KTP Candidate Assessment_EssexUni Final.xlsx`.
2. **Create a virtual environment and install dependencies:**

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

3. **Run the full pipeline:**

```bash
python main.py
```

Optional CLI overrides:

```bash
python main.py --input path/to/workbook.xlsx --output-dir outputs
```

4. **Open the generated dashboard:**

```bash
open outputs/Distag_Sales_Dashboard.html
```

### Key Results Summary
- **Data Audit (196,917 ERP rows, Q1 2024–2026):** Standardised business units (`Tullow(DEF)` → `Tullow`), flagged 2,190 credit notes and non-rep accounts (`Inter`, `Office`) without distorting accounting totals (€30.33M net sales).
- **Task 2 Forecasting (March 2026 Hold-Out, 18 BU × Tier-1 Series):**
  - **Seasonal Naive:** `20.98%` WAPE (`€47,174` MAE)
  - **Drift-Adjusted Naive:** `20.72%` WAPE (`€46,593` MAE; `-0.01%` aggregate bias)
  - **Panel Ridge (Log Daily Rate, α=0.1):** `16.19%` WAPE (`€36,402` MAE — 22.8% error reduction vs. baseline; `-11.95%` aggregate bias)
  - **Provisional Hybrid (Drift-Total × Base-Ridge Shares):** `13.82%` WAPE on March 2026 (`11.84%` mean WAPE across 3 rolling origins) while matching Drift's `-0.01%` aggregate bias
- **Task 3 Commercial Diagnostics:**
  - **Pareto Risk:** `113` accounts (`10.0%` of paying / `9.9%` of active Q1 2026 customers) generate ≥80% of revenue.
  - **Ipswich Churn:** Highest headcount retention (`83.4%`), but lost `-€369.6k` across 81 non-returning accounts (`-€220.2k` net churn-vs-new drag, offset by `+€191.9k` retained expansion).
  - **Credit Notes:** Highest return rate in `4.P - PowerDrive` (`1.42%`); largest euro leakage in `1.T - Trailer Parts` (`€139.7k`).
- **Data Governance:** Raw ERP workbooks (`data/`) and generated customer/manager artifacts (`outputs/`) are excluded via `.gitignore` to protect commercial confidentiality; `make run` reproduces all tables, JSON diagnostics, and the standalone offline dashboard locally.
