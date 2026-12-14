# Stock Intelligence & Swing Trading Scanner (NSE)

Self-hosted personal stock intelligence platform for Indian NSE equities (research and decision support only; never executes trades automatically).

See [AUDIT_REPORT.md](AUDIT_REPORT.md) and [ARCHITECTURE.md](ARCHITECTURE.md) for the codebase audit and system design.

## Capabilities

1. **Main Dashboard & Settings**: Watchlist scan overview, Top 5 technical candidates with TradingView links, strong fundamentals, high-impact market news, and runtime parameter/weight configuration.
2. **Watchlists & Upstox v3 Market Data**: Flexible CSV upload (`Symbol`, `Company Name`, `Exchange`, `TradingView Symbol`, `Category`) with duplicate/invalid validation, `create`/`replace`/`update` modes, Upstox v3 `4h`/`1d` historical + intraday adapter (`UPSTOX_ACCESS_TOKEN` or `UPSTOX_ANALYTICS_TOKEN`), NSE session boundary tagging (`09:15–13:15`, `13:15–15:30` IST), and strict error propagation (zero fabricated data).
3. **Technical Scanner & TradingView Validation Utility**: TradingView-faithful `PVT`, SMA-seeded `EMA 50` of PVT, `RSI 14`, `EMA 20/50/200`, `MACD`, `Avg Vol 20`, `Relative Volume`, `52W High/Low`, `RS vs Nifty 500`, Signals **A–F** (including bearish crossovers and Recovery Candidates), alert deduplication, and a CSV TradingView Validation Utility (`tv_validator.py`).
4. **NVIDIA AI Research Assistant**: Configurable NVIDIA NIM endpoint/model (`NVIDIA_API_KEY`, `NVIDIA_MODEL`), strictly on-demand for shortlisted stocks and news explanations—never used for technical math or bulk scanning.
5. **BAC Analysis (Independent)**: Preserves `bse_scans/` reports and Apify BSE Corporate Announcements integration (`guiltless_baluster~india-corporate-announcements`) as a standalone module decoupled from technical scoring.
6. **Market News Intelligence (Independent + Stock Detail Linked)**: Permitted RSS & official RBI/SEBI feeds, 12-category classifier, 0–100 impact scoring, sentiment/confirmed tagging, macro/commodities tab, deduplication, and non-blocking Stock Detail matching.
7. **Fundamental Analysis**: 10 core metrics + quarterly/annual records with mandatory `(source, reporting_period, retrieved_at)` provenance, configurable filters, and 4-tier classification (`Strong`, `Average`, `Weak`, `Insufficient data`).
8. **Historical Backtesting**: No-lookahead PVT/EMA50 crossover simulator reporting 5/10/20/40-session net returns, win rate, median/average return, MFE, MAE, max drawdown, transaction costs, slippage, and in-sample/out-of-sample splits.

## Quick Start (Local)

```powershell
# 1. Create virtual environment and install dependencies
uv venv .venv
.\.venv\Scripts\Activate.ps1
uv pip install -e ".[dev]"

# 2. Configure environment
copy .env.example .env
# Edit .env and set UPSTOX_ACCESS_TOKEN (or UPSTOX_ANALYTICS_TOKEN), NVIDIA_API_KEY, APIFY_TOKEN

# 3. Run full QA suite
.\.venv\Scripts\pytest.exe

# 4. Start FastAPI backend
.\.venv\Scripts\uvicorn.exe stock_intel.api.main:app --host 127.0.0.1 --port 8000 --reload

# 5. Start Streamlit 8-page dashboard (in a second terminal)
.\.venv\Scripts\streamlit.exe run frontend/app.py
```

## Docker Compose

```powershell
copy .env.example .env
docker compose up --build
```
