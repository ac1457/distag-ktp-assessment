
"""
Step 4: Interactive HTML Dashboard Builder (Jinja2 + Plotly)
Builds all charts and renders templates/dashboard.html -> outputs/Distag_Sales_Dashboard.html
"""

import html
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
from jinja2 import Environment, FileSystemLoader

from data_prep import by_dimension, yearly_summary

NAVY, BLUE, TEAL, ORANGE, RED, GREEN, SLATE = (
    "#1B365D", "#3B82F6", "#0D9488", "#D95F02", "#DC2626", "#16A34A", "#64748B"
)
TEMPLATE_DIR = Path(__file__).resolve().parent.parent / "templates"
def _fig_to_html(fig, include_js: bool = False) -> str:
    return fig.to_html(
        full_html=False,
        include_plotlyjs=include_js,
        config={"responsive": True, "displayModeBar": False},
    )

def _fig_html(fig: go.Figure, div_id: str, include_plotlyjs: bool = False) -> str:
    fig.update_layout(
        font=dict(family="Inter, -apple-system, BlinkMacSystemFont, sans-serif", color="#1E293B"),
        paper_bgcolor="white", plot_bgcolor="white",
        margin=dict(l=50, r=20, t=50, b=45),
        hoverlabel=dict(bgcolor="#1E293B", font_color="white"),
    )
    fig.update_xaxes(showgrid=False, linecolor="#CBD5E1")
    fig.update_yaxes(gridcolor="#F1F5F9", zerolinecolor="#CBD5E1")
    return pio.to_html(
        fig,
        full_html=False,
        include_plotlyjs=include_plotlyjs,
        div_id=div_id,
        config={"responsive": True, "displayModeBar": False},
    )


def _fmt_eur(val: float) -> str:
    return f"€{val:,.0f}"


def _fmt_k(val: float) -> str:
    sign = "-" if val < 0 else ""
    return f"{sign}€{abs(val) / 1e3:.1f}k"


def _fmt_pct(val: float) -> str:
    if pd.isna(val) or np.isinf(val):
        return "New"
    return f"{'+' if val > 0 else ''}{val * 100:.1f}%"


def _pill(val: float) -> str:
    if pd.isna(val) or np.isinf(val):
        return '<span class="pill pill-neutral">New</span>'
    cls = "pill-pos" if val >= 0 else "pill-neg"
    return f'<span class="pill {cls}">{_fmt_pct(val)}</span>'


def build_dashboard(
    df: pd.DataFrame,
    forecast_df: pd.DataFrame,
    forecast_metrics: dict,
    task3_summary: dict,
    pareto_df: pd.DataFrame,
    churn_df: pd.DataFrame,
    returns_df: pd.DataFrame,
    out_path: Path,
) -> Path:
    yr = yearly_summary(df)
    yr_ext = yearly_summary(df[df["sales_manager"] != "Inter"])
    bu = by_dimension(df, "business_unit")
    reg = by_dimension(df, "region")
    mgr = by_dimension(df, "sales_manager")
    t1 = by_dimension(df, "tier1_label")
    years = [2024, 2025, 2026]

    # Dynamic Top Growth & Watchlist Business Units
    top_bu = bu["yoy_26_vs_25_pct"].idxmax()
    watch_bu = bu["yoy_26_vs_25_pct"].idxmin()

    # Dynamic Best Forecasting Model & % error change vs. Seasonal Naive
    models = forecast_metrics["models"]
    best_model_key = min(models, key=lambda k: models[k]["wape_pct"])
    naive_wape = models["Seasonal Naive"]["wape_pct"]
    model_cards = []
    for key, short_label in [
        ("Seasonal Naive", "Seasonal Naive (Baseline)"),
        ("Drift-Adjusted Naive", "Drift-Adjusted Naive"),
        ("Panel Ridge (Log Daily Rate)", "Panel Ridge"),
    ]:
        m = models[key]
        vs_naive = ""
        if key != "Seasonal Naive" and naive_wape > 0:
            delta_pct = (m["wape_pct"] - naive_wape) / naive_wape * 100
            vs_naive = f"{delta_pct:+.1f}% error vs Naive"
        model_cards.append({
            "label": short_label,
            "wape": f"{m['wape_pct']:.2f}",
            "mae": _fmt_eur(m["mae_eur"]),
            "is_best": key == best_model_key,
            "vs_naive": vs_naive,
        })

    # Dynamic Churn & Returns insights
    churn_work = churn_df.copy()
    churn_work["net_drag"] = churn_work["new_rev_eur"] - churn_work["churned_rev_eur"]
    worst_churn = churn_work.loc[churn_work["net_drag"].idxmin()]
    top_ret = returns_df.loc[returns_df["credit_rate_pct"].idxmax()]
    max_leak = returns_df.loc[returns_df["credits_eur"].idxmax()]
    p_s = task3_summary["pareto_2026"]

    # Tab 1 charts
    fig_ov = go.Figure([
        go.Bar(x=[f"Q1 {y}" for y in years], y=[yr.loc[y, "total_eur"] for y in years],
               text=[f"€{yr.loc[y, 'total_eur']/1e6:.2f}M" for y in years],
               textposition="outside", marker_color=[SLATE, BLUE, NAVY], visible=True),
        go.Bar(x=[f"Q1 {y}" for y in years], y=[yr_ext.loc[y, "total_eur"] for y in years],
               text=[f"€{yr_ext.loc[y, 'total_eur']/1e6:.2f}M" for y in years],
               textposition="outside", marker_color=[SLATE, TEAL, NAVY], visible=False),
    ])
    fig_ov.update_layout(
        title="Overall Q1 Sales (Jan–Mar, € VAT Exc.)", yaxis_title="Sales (€)", height=360, showlegend=False,
        updatemenus=[dict(type="buttons", direction="right", x=1.0, y=1.18, xanchor="right", buttons=[
            dict(label="All Sales", method="update", args=[{"visible": [True, False]}]),
            dict(label="Exclude Inter", method="update", args=[{"visible": [False, True]}]),
        ])],
    )

    fig_bu = go.Figure([go.Bar(name=str(y), x=bu.index, y=bu[y], marker_color=c) for y, c in zip(years, [SLATE, BLUE, NAVY])])
    fig_bu.update_layout(title="Sales by Business Unit (2024–2026)", barmode="group", yaxis_title="Sales (€)", height=360, legend=dict(orientation="h", y=1.12, x=1, xanchor="right"))

    fig_reg = go.Figure([go.Bar(name=str(y), x=reg.index, y=reg[y], marker_color=c) for y, c in zip(years, [SLATE, BLUE, NAVY])])
    fig_reg.update_layout(title="Sales by Customer Region (2024–2026)", barmode="group", yaxis_title="Sales (€)", height=360, legend=dict(orientation="h", y=1.12, x=1, xanchor="right"))

    # Tab 2 charts
    mgr_s = mgr.sort_values("yoy_26_vs_25_eur", ascending=True)
    fig_mgr = go.Figure(go.Bar(x=mgr_s["yoy_26_vs_25_eur"], y=mgr_s.index, orientation="h",
                               marker_color=[GREEN if v >= 0 else RED for v in mgr_s["yoy_26_vs_25_eur"]]))
    fig_mgr.update_layout(title="Sales Manager YoY € Change (Q1 2025 → Q1 2026)", xaxis_title="YoY Change (€)", height=480)

    fig_t1 = go.Figure([go.Bar(name=str(y), x=t1.index, y=t1[y], marker_color=c) for y, c in zip(years, [SLATE, BLUE, NAVY])])
    fig_t1.update_layout(title="Sales by Product Division (Tier 1)", barmode="group", yaxis_title="Sales (€)", height=480, legend=dict(orientation="h", y=1.1, x=1, xanchor="right"))

    # Tab 3 charts
    fc_bu = forecast_df.groupby("business_unit")[["actual_eur", "naive_eur", "drift_eur", "ridge_eur"]].sum()
    fig_fc_bu = go.Figure([
        go.Bar(name=lbl, x=fc_bu.index, y=fc_bu[col], marker_color=c)
        for col, lbl, c in [
            ("actual_eur", "Actual Mar-26", NAVY),
            ("naive_eur", "Seasonal Naive", SLATE),
            ("drift_eur", "Drift Naive", ORANGE),
            ("ridge_eur", "Panel Ridge", TEAL),
        ]
    ])
    fig_fc_bu.update_layout(title="March 2026 Forecast vs. Actual by Business Unit", barmode="group", yaxis_title="Sales (€)", height=380, legend=dict(orientation="h", y=1.12, x=1, xanchor="right"))

    max_v = max(forecast_df["actual_eur"].max(), forecast_df["ridge_eur"].max()) * 1.05
    fig_fc_scat = go.Figure([
        go.Scatter(x=[0, max_v], y=[0, max_v], mode="lines", line=dict(dash="dash", color="#94A3B8")),
        go.Scatter(x=forecast_df["actual_eur"], y=forecast_df["ridge_eur"], mode="markers",
                   text=forecast_df["business_unit"] + " | " + forecast_df["tier1"],
                   marker=dict(size=11, color=TEAL, line=dict(width=1, color="white"))),
    ])
    fig_fc_scat.update_layout(title=f"Panel Ridge Accuracy: Predicted vs. Actual ({len(forecast_df)} Cells)", xaxis_title="Actual March 2026 (€)", yaxis_title="Predicted March 2026 (€)", height=380, showlegend=False)

    # Tab 4 charts
    p_sample = pareto_df.iloc[::max(1, len(pareto_df)//200)].copy()
    if pareto_df.index[-1] not in p_sample.index:
        p_sample = pd.concat([p_sample, pareto_df.iloc[[-1]]])
    fig_pareto = go.Figure(go.Scatter(x=p_sample["rank"] / len(pareto_df) * 100, y=p_sample["cum_share_pct"], mode="lines", fill="tozeroy", line=dict(color=NAVY, width=2.5)))
    fig_pareto.add_hline(y=80, line_dash="dash", line_color=ORANGE, annotation_text=f"80% Revenue ({p_s['pct_customers_for_80pct_rev']}% Customers)")
    fig_pareto.update_layout(title="Q1 2026 Customer Concentration (Pareto Curve)", xaxis_title="% of Active Customers (Ranked)", yaxis_title="Cumulative % of Revenue", height=360)

    fig_churn = go.Figure([
        go.Bar(name="New Customer Revenue (+)", x=churn_df["business_unit"], y=churn_df["new_rev_eur"], marker_color=GREEN),
        go.Bar(name="Churned Customer Revenue (-)", x=churn_df["business_unit"], y=-churn_df["churned_rev_eur"], marker_color=RED),
    ])
    fig_churn.update_layout(title="Customer Revenue Churn vs. Acquisition (Q1 2025 → Q1 2026)", barmode="relative", yaxis_title="Revenue Impact (€)", height=360, legend=dict(orientation="h", y=1.12, x=1, xanchor="right"))

    fig_ret = go.Figure(go.Bar(x=returns_df["tier1_label"], y=returns_df["credit_rate_pct"], text=[f"{v:.2f}%" for v in returns_df["credit_rate_pct"]], textposition="outside", marker_color=ORANGE))
    fig_ret.update_layout(title="Credit Note Rate (% of Gross Sales) by Division", yaxis_title="Credit Rate (%)", height=360)

    # Interactive table rows (escaped)
    def _dim_yoy_rows(dim_df: pd.DataFrame) -> str:
        return "".join(
            f"<tr><td><b>{html.escape(str(name))}</b></td>"
            f"<td>{_fmt_eur(r[2024])}</td><td>{_fmt_eur(r[2025])}</td><td>{_fmt_eur(r[2026])}</td>"
            f"<td>{_fmt_eur(r['yoy_26_vs_25_eur'])}</td><td>{_pill(r['yoy_26_vs_25_pct'])}</td></tr>"
            for name, r in dim_df.iterrows()
        )

    bu_rows = _dim_yoy_rows(bu)
    reg_rows = _dim_yoy_rows(reg)
    mgr_rows = "".join(
        f"<tr data-type='{'Non-Rep' if name in ('Inter', 'Office') else 'Sales Rep'}'>"
        f"<td><b>{html.escape(str(name))}</b></td><td><span class='badge'>{'Non-Rep' if name in ('Inter', 'Office') else 'Sales Rep'}</span></td>"
        f"<td data-val='{r[2024]}'>{_fmt_eur(r[2024])}</td><td data-val='{r[2025]}'>{_fmt_eur(r[2025])}</td>"
        f"<td data-val='{r[2026]}'>{_fmt_eur(r[2026])}</td><td data-val='{r['yoy_26_vs_25_eur']}'>{_fmt_eur(r['yoy_26_vs_25_eur'])}</td>"
        f"<td data-val='{r['yoy_26_vs_25_pct'] if pd.notna(r['yoy_26_vs_25_pct']) else 999}'>{_pill(r['yoy_26_vs_25_pct'])}</td></tr>"
        for name, r in mgr.iterrows()
    )
    fc_rows = "".join(
        f"<tr data-bu='{html.escape(str(r['business_unit']))}'><td>{html.escape(str(r['business_unit']))}</td><td><b>{html.escape(str(r['tier1']))}</b></td>"
        f"<td data-val='{r['actual_eur']}'>{_fmt_eur(r['actual_eur'])}</td><td data-val='{r['naive_eur']}'>{_fmt_eur(r['naive_eur'])}</td>"
        f"<td data-val='{r['drift_eur']}'>{_fmt_eur(r['drift_eur'])}</td><td data-val='{r['ridge_eur']}'><b>{_fmt_eur(r['ridge_eur'])}</b></td>"
        f"<td data-val='{r['ridge_abs_err']}'>{_fmt_eur(r['ridge_abs_err'])}</td></tr>"
        for _, r in forecast_df.sort_values("actual_eur", ascending=False).iterrows()
    )

    context = {
        "meta": {
            "n_rows": f"{len(df):,}",
            "n_bus": df["business_unit"].nunique(),
            "n_divisions": df["tier1_label"].nunique(),
            "bu_names": sorted(df["business_unit"].unique().tolist()),
        },
        "kpi": {
            "total_26": f"€{yr.loc[2026, 'total_eur']/1e6:.2f}M",
            "yoy_26_pill": _pill(yr.loc[2026, "yoy_pct"]),
            "yoy_26_eur": f"{'+' if yr.loc[2026, 'yoy_eur'] >= 0 else '-'}€{abs(yr.loc[2026, 'yoy_eur'])/1e6:.2f}M",
            "ext_growth": _fmt_pct(yr_ext.loc[2026, "yoy_pct"]),
            "ext_total_26": f"€{yr_ext.loc[2026, 'total_eur']/1e6:.2f}M",
            "top_bu_name": top_bu,
            "top_bu_pill": _pill(bu.loc[top_bu, "yoy_26_vs_25_pct"]),
            "top_bu_eur": f"+{_fmt_k(bu.loc[top_bu, 'yoy_26_vs_25_eur'])}" if bu.loc[top_bu, "yoy_26_vs_25_eur"] >= 0 else _fmt_k(bu.loc[top_bu, "yoy_26_vs_25_eur"]),
            "watch_bu_name": watch_bu,
            "watch_bu_pill": _pill(bu.loc[watch_bu, "yoy_26_vs_25_pct"]),
            "watch_bu_eur": _fmt_k(bu.loc[watch_bu, "yoy_26_vs_25_eur"]),
        },
        "fc": {
            "actual_total": f"€{forecast_metrics['actual_total_eur']/1e6:.2f}M",
            "n_series": len(forecast_df),
            "trading_days": forecast_metrics["trading_days_mar26"],
            "model_cards": model_cards,
        },
        "t3": {
            "customers_80": p_s["customers_for_80pct_rev"],
            "pct_customers_80": p_s["pct_customers_for_80pct_rev"],
            "active_customers": p_s["active_customers_2026"],
            "top10_share": f"{p_s['top10_share_pct']:.1f}",
            "top20_share": f"{p_s['top20_share_pct']:.1f}",
            "churn_bu": worst_churn["business_unit"],
            "churn_retention_pct": f"{worst_churn['retention_rate_pct']:.1f}",
            "churn_new_count": int(worst_churn["new_count"]),
            "churn_new_rev": _fmt_k(worst_churn["new_rev_eur"]),
            "churn_lost_count": int(worst_churn["churned_count"]),
            "churn_lost_rev": _fmt_k(worst_churn["churned_rev_eur"]),
            "churn_net_drag": _fmt_k(worst_churn["net_drag"]),
            "top_ret_rate": f"{top_ret['credit_rate_pct']:.2f}",
            "top_ret_div": top_ret["tier1_label"],
            "max_leak_div": max_leak["tier1_label"],
            "max_leak_eur": _fmt_k(max_leak["credits_eur"]),
        },
        "charts": {
            "ov": _fig_html(fig_ov, "c_ov", include_plotlyjs=True),
            "bu": _fig_html(fig_bu, "c_bu"),
            "reg": _fig_html(fig_reg, "c_reg"),
            "mgr": _fig_html(fig_mgr, "c_mgr"),
            "t1": _fig_html(fig_t1, "c_t1"),
            "fc_bu": _fig_html(fig_fc_bu, "c_fc_bu"),
            "fc_scat": _fig_html(fig_fc_scat, "c_fc_scat"),
            "pareto": _fig_html(fig_pareto, "c_par"),
            "churn": _fig_html(fig_churn, "c_ch"),
            "ret": _fig_html(fig_ret, "c_ret"),
        },
        "tables": {"bu_rows": bu_rows, "reg_rows": reg_rows, "mgr_rows": mgr_rows, "fc_rows": fc_rows},
    }

    env = Environment(loader=FileSystemLoader(TEMPLATE_DIR))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(env.get_template("dashboard.html").render(**context), encoding="utf-8")
    return out_path
