# DCF Valuation Tool

A single-page **Streamlit** web application that performs a Discounted Cash Flow (DCF) valuation for any publicly listed stock. It pulls live financial statements from Yahoo Finance via `yfinance`, projects 5 years of Free Cash Flows using your assumptions, applies a Gordon-Growth terminal value, discounts everything to present value at your chosen WACC, and compares the implied per-share price against the current market price.

## Features

- **Live financials** — Income Statement, Balance Sheet, and Cash Flow Statement fetched on demand and cached for one hour.
- **Interactive sidebar assumptions**
  - Stock ticker (default `AAPL`)
  - Revenue / FCF Growth Rate (Years 1-5)
  - Terminal Growth Rate
  - WACC (Discount Rate)
  - Optional overrides for shares outstanding and net debt
- **Robust DCF engine**
  - Free Cash Flow = Operating Cash Flow − CapEx (with fallback to a pre-computed FCF row when available)
  - Gordon-Growth terminal value at the end of Year 5
  - Equity Value = Enterprise Value − Net Debt
  - Implied Share Price = Equity Value ÷ Shares Outstanding
- **Valuation summary** — Streamlit metrics for current price, implied DCF price, upside/(downside), and enterprise value.
- **Interactive Plotly chart** — historical + projected Free Cash Flows in USD billions.
- **Detailed breakdown** — inputs table, year-by-year projected and discounted FCFs, and the EV → Equity → Implied Price walk.
- **Raw statements viewer** — collapsible tabs showing the underlying yfinance data.
- **Graceful error handling** — invalid tickers, missing data, and the `WACC > terminal growth` constraint are surfaced as friendly messages.

## Project structure

```
.
├── dcf_valuation_app.py    # Streamlit application (single-file)
├── requirements.txt        # Python dependencies
└── README.md               # This file
```

## Setup

> Requires **Python 3.10+**.

```powershell
# 1. (Recommended) create a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt
```

On macOS / Linux activate the venv with `source .venv/bin/activate` instead.

## Run the app

```powershell
streamlit run dcf_valuation_app.py
```

Streamlit will open `http://localhost:8501` in your browser.

> **First-run note:** Streamlit asks for an email address the first time it runs. Either type one in or just press **Enter** to skip. To suppress the prompt entirely, create `~/.streamlit/credentials.toml` containing:
>
> ```toml
> [general]
> email = ""
> ```

## How to use

1. Enter a Yahoo Finance ticker in the sidebar (e.g. `AAPL`, `MSFT`, `GOOGL`, `TSLA`).
2. Adjust the three core sliders to match your view of the company:
   - **Revenue / FCF Growth Rate** — applied to the latest historical FCF for each of the next 5 years.
   - **Terminal Growth Rate** — perpetual growth after Year 5 (typically 2-3%).
   - **WACC** — discount rate used for both the explicit forecast and the terminal value. **Must be greater than the terminal growth rate.**
3. (Optional) Open **Advanced overrides** to manually set shares outstanding or net debt if the values reported by Yahoo look wrong.
4. Read off the **Implied DCF Price** vs. the **Current Market Price** in the metrics row.
5. Inspect the **Free Cash Flow chart** to sanity-check the projection trajectory.
6. Expand **View raw financial statements** to audit the source data.

## DCF methodology (in brief)

For each forecast year *t* ∈ {1, …, 5}:

```
FCFₜ = FCF₀ × (1 + g)ᵗ
PVₜ  = FCFₜ / (1 + WACC)ᵗ
```

Terminal value at the end of Year 5 (Gordon Growth):

```
TV  = FCF₅ × (1 + g_terminal) / (WACC − g_terminal)
PV(TV) = TV / (1 + WACC)⁵
```

Putting it together:

```
Enterprise Value = Σ PVₜ + PV(TV)
Equity Value     = Enterprise Value − Net Debt
Implied Price    = Equity Value / Shares Outstanding
```

## Caveats

- Educational use only — **not** investment advice.
- yfinance scrapes Yahoo Finance, which occasionally returns stale, partial, or restated data. The app guards against the most common gaps but always cross-check critical figures.
- DCF outputs are **highly sensitive** to assumptions; small WACC or growth changes can swing the implied price materially. Use the sliders to stress-test scenarios.
- Companies with negative or volatile FCF (early-stage tech, deep cyclicals) are poor candidates for a simple DCF — the app will warn but still compute a number.

## License

MIT
