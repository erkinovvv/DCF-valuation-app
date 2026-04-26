"""
Discounted Cash Flow (DCF) Valuation - Streamlit App
----------------------------------------------------
A single-page Streamlit application that pulls financial statements from
Yahoo Finance via `yfinance`, projects Free Cash Flows for the next 5 years
using user-defined assumptions, computes a Terminal Value, discounts
everything back to present value with a user-defined WACC, and compares the
implied per-share value to the current market price.

Run:
    pip install streamlit yfinance pandas numpy plotly
    streamlit run dcf_valuation_app.py
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
import yfinance as yf

# ---------------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="DCF Valuation Tool",
    page_icon="💰",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Minor visual polish - kept inline so the app stays single-file.
st.markdown(
    """
    <style>
        .main .block-container {padding-top: 2rem; padding-bottom: 2rem;}
        h1, h2, h3 {letter-spacing: -0.5px;}
        div[data-testid="stMetricValue"] {font-size: 1.6rem;}
        .stTabs [data-baseweb="tab-list"] {gap: 8px;}
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Data loading helpers
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False, ttl=60 * 60)
def load_ticker_data(ticker: str) -> dict:
    """Fetch all financial data we need for a ticker in a single pass.

    Returned values are plain pandas/dict objects (cache-friendly).
    Raises ValueError with a friendly message when something is missing.
    """
    tk = yf.Ticker(ticker)

    # `fast_info` is more reliable than `info` and considerably faster.
    try:
        fast = dict(tk.fast_info)
    except Exception:
        fast = {}

    # `info` is occasionally needed for company name / sector. Guard it.
    try:
        info = tk.get_info() if hasattr(tk, "get_info") else tk.info
    except Exception:
        info = {}

    income_stmt = tk.financials            # annual income statement
    balance_sheet = tk.balance_sheet       # annual balance sheet
    cash_flow = tk.cashflow                # annual cash flow statement

    if income_stmt is None or income_stmt.empty:
        raise ValueError(
            f"No income statement data available for '{ticker}'. "
            "The ticker may be invalid or unsupported."
        )
    if cash_flow is None or cash_flow.empty:
        raise ValueError(
            f"No cash flow statement data available for '{ticker}'."
        )

    return {
        "ticker": ticker.upper(),
        "fast": fast,
        "info": info,
        "income_stmt": income_stmt,
        "balance_sheet": balance_sheet if balance_sheet is not None else pd.DataFrame(),
        "cash_flow": cash_flow,
    }


def _first_available(df: pd.DataFrame, candidates: list[str]) -> Optional[pd.Series]:
    """Return the first row in `df` whose index matches any candidate label."""
    if df is None or df.empty:
        return None
    for name in candidates:
        if name in df.index:
            return df.loc[name]
    # Case-insensitive fallback.
    lower_map = {str(idx).lower(): idx for idx in df.index}
    for name in candidates:
        key = name.lower()
        if key in lower_map:
            return df.loc[lower_map[key]]
    return None


def extract_historical_fcf(data: dict) -> pd.Series:
    """Build a historical Free Cash Flow series (most recent year last).

    FCF = Operating Cash Flow - Capital Expenditures.
    yfinance reports CapEx as a negative number, so we ADD it.
    """
    cf = data["cash_flow"]

    ocf = _first_available(
        cf,
        [
            "Operating Cash Flow",
            "Total Cash From Operating Activities",
            "Cash Flow From Continuing Operating Activities",
        ],
    )
    capex = _first_available(
        cf,
        [
            "Capital Expenditure",
            "Capital Expenditures",
            "Purchase Of PPE",
        ],
    )
    # Some tickers expose a pre-computed FCF row.
    fcf_direct = _first_available(cf, ["Free Cash Flow"])

    if fcf_direct is not None:
        fcf = fcf_direct
    elif ocf is not None and capex is not None:
        fcf = ocf + capex  # capex is negative in yfinance
    elif ocf is not None:
        fcf = ocf  # fall back; user will see a warning
    else:
        raise ValueError(
            "Could not derive Free Cash Flow from the available statements."
        )

    fcf = fcf.dropna().astype(float)
    # yfinance returns columns sorted newest -> oldest. Flip to chronological.
    fcf = fcf.sort_index()
    fcf.index = pd.to_datetime(fcf.index).year
    return fcf


def extract_revenue(data: dict) -> Optional[pd.Series]:
    rev = _first_available(
        data["income_stmt"],
        ["Total Revenue", "Revenue", "Operating Revenue"],
    )
    if rev is None:
        return None
    rev = rev.dropna().astype(float).sort_index()
    rev.index = pd.to_datetime(rev.index).year
    return rev


def extract_balance_sheet_items(data: dict) -> Tuple[float, float]:
    """Return (total_debt, cash_and_equivalents) using best-effort lookups."""
    bs = data.get("balance_sheet", pd.DataFrame())
    if bs is None or bs.empty:
        return 0.0, 0.0

    latest = bs.columns[0]

    debt = _first_available(
        bs,
        [
            "Total Debt",
            "Long Term Debt",
            "Long Term Debt And Capital Lease Obligation",
        ],
    )
    cash = _first_available(
        bs,
        [
            "Cash And Cash Equivalents",
            "Cash Cash Equivalents And Short Term Investments",
            "Cash",
        ],
    )

    debt_val = float(debt[latest]) if debt is not None and pd.notna(debt[latest]) else 0.0
    cash_val = float(cash[latest]) if cash is not None and pd.notna(cash[latest]) else 0.0
    return debt_val, cash_val


def get_current_price_and_shares(data: dict) -> Tuple[Optional[float], Optional[float]]:
    fast = data.get("fast", {}) or {}
    info = data.get("info", {}) or {}

    price = (
        fast.get("last_price")
        or fast.get("lastPrice")
        or info.get("currentPrice")
        or info.get("regularMarketPrice")
    )
    shares = (
        fast.get("shares")
        or info.get("sharesOutstanding")
        or info.get("impliedSharesOutstanding")
    )
    try:
        price = float(price) if price is not None else None
    except (TypeError, ValueError):
        price = None
    try:
        shares = float(shares) if shares is not None else None
    except (TypeError, ValueError):
        shares = None
    return price, shares


# ---------------------------------------------------------------------------
# DCF math
# ---------------------------------------------------------------------------
def project_fcf(last_fcf: float, growth_rate: float, years: int = 5) -> np.ndarray:
    """Compound `last_fcf` forward by `growth_rate` for `years` periods."""
    factors = (1 + growth_rate) ** np.arange(1, years + 1)
    return last_fcf * factors


def discount_cash_flows(cash_flows: np.ndarray, wacc: float) -> np.ndarray:
    periods = np.arange(1, len(cash_flows) + 1)
    return cash_flows / ((1 + wacc) ** periods)


def terminal_value(last_projected_fcf: float, terminal_g: float, wacc: float) -> float:
    """Gordon-Growth terminal value at the end of the projection horizon."""
    if wacc <= terminal_g:
        raise ValueError(
            "WACC must be greater than the terminal growth rate for a finite valuation."
        )
    return last_projected_fcf * (1 + terminal_g) / (wacc - terminal_g)


def run_dcf(
    last_fcf: float,
    growth_rate: float,
    terminal_g: float,
    wacc: float,
    net_debt: float,
    shares_outstanding: float,
    horizon: int = 5,
) -> dict:
    projected = project_fcf(last_fcf, growth_rate, horizon)
    tv = terminal_value(projected[-1], terminal_g, wacc)

    # Discount the explicit forecast period.
    pv_projected = discount_cash_flows(projected, wacc)
    # The terminal value sits at the end of year `horizon`, so discount it accordingly.
    pv_terminal = tv / ((1 + wacc) ** horizon)

    enterprise_value = pv_projected.sum() + pv_terminal
    equity_value = enterprise_value - net_debt
    implied_price = equity_value / shares_outstanding if shares_outstanding else float("nan")

    return {
        "projected_fcf": projected,
        "pv_projected_fcf": pv_projected,
        "terminal_value": tv,
        "pv_terminal_value": pv_terminal,
        "enterprise_value": enterprise_value,
        "equity_value": equity_value,
        "implied_price": implied_price,
    }


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------
def fmt_currency_large(value: float) -> str:
    if value is None or not np.isfinite(value):
        return "N/A"
    abs_v = abs(value)
    sign = "-" if value < 0 else ""
    if abs_v >= 1e12:
        return f"{sign}${abs_v / 1e12:,.2f}T"
    if abs_v >= 1e9:
        return f"{sign}${abs_v / 1e9:,.2f}B"
    if abs_v >= 1e6:
        return f"{sign}${abs_v / 1e6:,.2f}M"
    return f"{sign}${abs_v:,.0f}"


def fmt_price(value: float) -> str:
    if value is None or not np.isfinite(value):
        return "N/A"
    return f"${value:,.2f}"


# ---------------------------------------------------------------------------
# Sidebar - inputs
# ---------------------------------------------------------------------------
st.sidebar.title("⚙️ DCF Assumptions")

ticker_input = st.sidebar.text_input(
    "Stock Ticker", value="AAPL", help="Enter a valid Yahoo Finance ticker symbol."
).strip().upper()

st.sidebar.markdown("---")
st.sidebar.subheader("Growth & Discount Rates")

revenue_growth = st.sidebar.slider(
    "Revenue / FCF Growth Rate (Years 1-5)",
    min_value=-10.0,
    max_value=30.0,
    value=8.0,
    step=0.5,
    format="%.1f%%",
    help="Annual growth rate applied to Free Cash Flows over the explicit 5-year horizon.",
) / 100.0

terminal_growth = st.sidebar.slider(
    "Terminal Growth Rate",
    min_value=0.0,
    max_value=6.0,
    value=2.5,
    step=0.1,
    format="%.1f%%",
    help="Long-term perpetual growth rate after Year 5. Typically near long-run GDP / inflation.",
) / 100.0

wacc = st.sidebar.slider(
    "WACC (Discount Rate)",
    min_value=4.0,
    max_value=20.0,
    value=9.0,
    step=0.25,
    format="%.2f%%",
    help="Weighted Average Cost of Capital used to discount future cash flows.",
) / 100.0

st.sidebar.markdown("---")
with st.sidebar.expander("Advanced overrides", expanded=False):
    manual_shares = st.number_input(
        "Override shares outstanding (optional)",
        min_value=0.0,
        value=0.0,
        step=1_000_000.0,
        help="Leave at 0 to use the value reported by Yahoo Finance.",
    )
    manual_net_debt = st.text_input(
        "Override net debt (optional, e.g. 1.2e10)",
        value="",
        help="Leave blank to use Total Debt - Cash from the latest balance sheet.",
    )


# ---------------------------------------------------------------------------
# Main page
# ---------------------------------------------------------------------------
st.title("💰 Discounted Cash Flow (DCF) Valuation")
st.caption(
    "Project Free Cash Flows, apply a Gordon-Growth terminal value, and discount "
    "everything back to today to estimate intrinsic share value."
)

if not ticker_input:
    st.info("Enter a ticker in the sidebar to begin.")
    st.stop()

# Sanity-check assumptions before any expensive work.
if wacc <= terminal_growth:
    st.error(
        f"WACC ({wacc:.2%}) must be greater than the terminal growth rate "
        f"({terminal_growth:.2%}). Please adjust the sliders."
    )
    st.stop()

with st.spinner(f"Fetching financial data for {ticker_input}..."):
    try:
        data = load_ticker_data(ticker_input)
    except ValueError as e:
        st.error(str(e))
        st.stop()
    except Exception as e:  # network / parsing issues
        st.error(f"Failed to load data for '{ticker_input}': {e}")
        st.stop()

# Header / company snapshot --------------------------------------------------
info = data["info"] or {}
company_name = info.get("longName") or info.get("shortName") or data["ticker"]
sector = info.get("sector") or "—"
industry = info.get("industry") or "—"

current_price, shares_outstanding = get_current_price_and_shares(data)
if manual_shares and manual_shares > 0:
    shares_outstanding = manual_shares

if not shares_outstanding or shares_outstanding <= 0:
    st.error(
        "Shares outstanding could not be determined for this ticker. "
        "Enter an override in the sidebar's Advanced section to proceed."
    )
    st.stop()

st.subheader(f"{company_name}  ·  {data['ticker']}")
st.caption(f"{sector} — {industry}")

# Extract historical financial series ---------------------------------------
try:
    historical_fcf = extract_historical_fcf(data)
except ValueError as e:
    st.error(str(e))
    st.stop()

if historical_fcf.empty:
    st.error("No usable Free Cash Flow history available for this ticker.")
    st.stop()

revenue = extract_revenue(data)
total_debt, cash_balance = extract_balance_sheet_items(data)

# Allow manual override of net debt.
net_debt = total_debt - cash_balance
if manual_net_debt.strip():
    try:
        net_debt = float(manual_net_debt)
    except ValueError:
        st.warning("Could not parse the net debt override; using the computed value instead.")

last_fcf = float(historical_fcf.iloc[-1])
if last_fcf <= 0:
    st.warning(
        "The most recent historical Free Cash Flow is non-positive. "
        "DCF results will be unreliable - consider a different ticker or a longer FCF history."
    )

# Run the DCF ---------------------------------------------------------------
try:
    dcf = run_dcf(
        last_fcf=last_fcf,
        growth_rate=revenue_growth,
        terminal_g=terminal_growth,
        wacc=wacc,
        net_debt=net_debt,
        shares_outstanding=shares_outstanding,
    )
except ValueError as e:
    st.error(str(e))
    st.stop()

implied_price = dcf["implied_price"]

# ---------------------------------------------------------------------------
# Top-level metrics
# ---------------------------------------------------------------------------
st.markdown("### Valuation Summary")
col1, col2, col3, col4 = st.columns(4)

col1.metric("Current Market Price", fmt_price(current_price))
col2.metric("Implied DCF Price", fmt_price(implied_price))

if current_price and np.isfinite(implied_price) and current_price > 0:
    upside = (implied_price - current_price) / current_price
    verdict = "Undervalued" if upside > 0 else "Overvalued"
    col3.metric(
        "Upside / (Downside)",
        f"{upside:+.1%}",
        delta=verdict,
        delta_color="normal" if upside >= 0 else "inverse",
    )
else:
    col3.metric("Upside / (Downside)", "N/A")

col4.metric("Enterprise Value", fmt_currency_large(dcf["enterprise_value"]))

# ---------------------------------------------------------------------------
# Free Cash Flow chart (historical + projected)
# ---------------------------------------------------------------------------
st.markdown("### Free Cash Flow: Historical & Projected")

last_year = int(historical_fcf.index.max())
projected_years = list(range(last_year + 1, last_year + 6))
projected_fcf_series = pd.Series(dcf["projected_fcf"], index=projected_years)

fcf_df = pd.concat(
    [
        pd.DataFrame(
            {"Year": historical_fcf.index, "FCF": historical_fcf.values, "Type": "Historical"}
        ),
        pd.DataFrame(
            {"Year": projected_fcf_series.index, "FCF": projected_fcf_series.values, "Type": "Projected"}
        ),
    ],
    ignore_index=True,
)
fcf_df["FCF (Billions)"] = fcf_df["FCF"] / 1e9

fig = px.bar(
    fcf_df,
    x="Year",
    y="FCF (Billions)",
    color="Type",
    text=fcf_df["FCF (Billions)"].map(lambda v: f"{v:,.2f}"),
    color_discrete_map={"Historical": "#1f77b4", "Projected": "#ff9f43"},
    title=f"{data['ticker']} - Free Cash Flow (USD Billions)",
)
fig.update_traces(textposition="outside")
fig.update_layout(
    plot_bgcolor="rgba(0,0,0,0)",
    paper_bgcolor="rgba(0,0,0,0)",
    yaxis_title="Free Cash Flow (USD Billions)",
    xaxis_title="Year",
    legend_title_text="",
    bargap=0.25,
    margin=dict(l=10, r=10, t=60, b=10),
)
fig.update_xaxes(type="category")
st.plotly_chart(fig, use_container_width=True)

# ---------------------------------------------------------------------------
# Detailed breakdown
# ---------------------------------------------------------------------------
st.markdown("### Valuation Breakdown")

breakdown_col, table_col = st.columns([1, 1.2])

with breakdown_col:
    st.markdown("**Inputs**")
    st.write(
        pd.DataFrame(
            {
                "Value": [
                    fmt_currency_large(last_fcf),
                    f"{revenue_growth:.2%}",
                    f"{terminal_growth:.2%}",
                    f"{wacc:.2%}",
                    fmt_currency_large(total_debt),
                    fmt_currency_large(cash_balance),
                    fmt_currency_large(net_debt),
                    f"{shares_outstanding:,.0f}",
                ]
            },
            index=[
                "Latest Historical FCF",
                "Projected FCF Growth (1-5)",
                "Terminal Growth",
                "WACC",
                "Total Debt",
                "Cash & Equivalents",
                "Net Debt",
                "Shares Outstanding",
            ],
        )
    )

with table_col:
    st.markdown("**Discounted Projection**")
    proj_table = pd.DataFrame(
        {
            "Year": projected_years,
            "Projected FCF": [fmt_currency_large(v) for v in dcf["projected_fcf"]],
            "PV of FCF": [fmt_currency_large(v) for v in dcf["pv_projected_fcf"]],
        }
    )
    st.dataframe(proj_table, hide_index=True, use_container_width=True)

    st.write(
        pd.DataFrame(
            {
                "Value": [
                    fmt_currency_large(dcf["terminal_value"]),
                    fmt_currency_large(dcf["pv_terminal_value"]),
                    fmt_currency_large(dcf["pv_projected_fcf"].sum()),
                    fmt_currency_large(dcf["enterprise_value"]),
                    fmt_currency_large(dcf["equity_value"]),
                    fmt_price(dcf["implied_price"]),
                ]
            },
            index=[
                "Terminal Value (Year 5)",
                "PV of Terminal Value",
                "PV of Explicit Forecast",
                "Enterprise Value",
                "Equity Value",
                "Implied Share Price",
            ],
        )
    )

# ---------------------------------------------------------------------------
# Raw statements (collapsible)
# ---------------------------------------------------------------------------
with st.expander("📂 View raw financial statements"):
    tab1, tab2, tab3 = st.tabs(["Income Statement", "Balance Sheet", "Cash Flow"])
    with tab1:
        st.dataframe(data["income_stmt"], use_container_width=True)
    with tab2:
        if data["balance_sheet"] is None or data["balance_sheet"].empty:
            st.info("Balance sheet data unavailable for this ticker.")
        else:
            st.dataframe(data["balance_sheet"], use_container_width=True)
    with tab3:
        st.dataframe(data["cash_flow"], use_container_width=True)

st.markdown("---")
st.caption(
    "Educational use only. Data via Yahoo Finance (yfinance). "
    "DCF outputs are highly sensitive to assumptions - always sanity-check the inputs."
)
