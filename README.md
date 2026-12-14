# Stock Intelligence & Swing Trading Scanner (NSE)

Self-hosted personal stock intelligence platform for Indian NSE equities (research and decision support only; never executes trades automatically).

See [ARCHITECTURE.md](ARCHITECTURE.md) for the complete system design and 7-phase implementation roadmap.

## Implemented Scope (Phase 1 & Phase 2)

- **Phase 1 — Watchlists & Market Data Integration**
  - CSV upload with flexible column mapping (`Symbol`, `Company Name`, `Exchange`, `TradingView Symbol`, `Category`)
  - NSE/BSE symbol normalization, validation, and duplicate detection
  - Persistent SQLite watchlists with `create`, `replace`, and `update` modes
  - `MarketDataProvider` abstraction + **Upstox API v3** adapter (`1d` and `4h` with automatic quarterly chunking for 1+ year history, plus intraday endpoint)
  - Upstox instrument master (`NSE.json.gz`) cache & resolver (`NSE_EQ|<ISIN>`, `NSE_INDEX|...`)
  - Explicit freshness metadata (`current`, `intraday_live`, `end_of_day`, `delayed`, `error`) and strict error propagation (never fabricates prices)

- **Phase 2 — PVT, EMA 50 & Technical Signal Engine**
  - TradingView-faithful `PVT`, SMA-seeded `EMA 50` of PVT, `RSI 14` (Wilder RMA), `EMA 20/50/200`, `MACD (12,26,9)`, `Avg Vol 20`, `Relative Volume`, `52W High/Low` distances, and `Relative Strength vs Nifty 500`
  - Signals A–E on completed candles by default:
    - **Signal A**: Early Accumulation
    - **Signal B**: Bullish PVT Crossover (exact crossover timestamp, 1/3/5 completed candle recency, `%` price change since crossover)
    - **Signal C**: Confirmed Bullish Trend
    - **Signal D**: Volume Accumulation (`1.5x` and `2.0x` with candle-range quality check)
    - **Signal E**: Breakout (plus false breakout and failed retest detection)
  - Alert deduplication (`alert_deduplication`) and configurable 0–100 technical scoring

## Quick Start (Local)

```bash
# 1. Create virtual environment and install dependencies
uv venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
uv pip install -e ".[dev]"

# 2. Configure environment
copy .env.example .env
# Edit .env and set UPSTOX_ACCESS_TOKEN

# 3. Run verification tests
pytest

# 4. Start FastAPI backend
uvicorn stock_intel.api.main:app --host 127.0.0.1 --port 8000 --reload

# 5. Start Streamlit frontend (in a second terminal)
streamlit run frontend/app.py
```

## Docker Compose

```bash
copy .env.example .env
docker compose up --build
```

- FastAPI docs: `http://127.0.0.1:8000/docs`
- Streamlit UI: `http://127.0.0.1:8501`
