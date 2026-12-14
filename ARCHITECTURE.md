# Stock Intelligence & Swing Trading Scanner — Architecture & Implementation Plan

> **Disclaimer:** This platform is strictly a research and decision-support system for Indian NSE equities. It **never** places, modifies, or routes live orders automatically.

---

## 1. System Architecture

```
+-----------------------------------------------------------------------------+
|                        Streamlit Frontend (Port 8501)                       |
|  Pages: Watchlists & Market Data | Technical Scanner | Stock Detail (Plotly)|
|         [Phase 3+: Dashboard, Ranking] [Phase 4: Fundamentals]              |
|         [Phase 5: News] [Phase 6: AI Report] [Phase 7: Backtest & Settings] |
+--------------------------------------+--------------------------------------+
                                       | HTTP + JSON (no secrets in frontend)
                                       v
+-----------------------------------------------------------------------------+
|                         FastAPI Backend (Port 8000)                         |
|  Optional HTTP Basic Auth | Pydantic Validation | Dependency Injection      |
+----+------------------+------------------+------------------+---------------+
     |                  |                  |                  |
     v                  v                  v                  v
+------------+   +---------------+   +--------------+   +--------------------+
| Watchlist  |   | Market Data   |   |  Technical   |   | Future Phases:     |
| Service    |   | Abstraction   |   |  Engine      |   | - Fundamentals (4) |
| (CSV/Valid)|   | - Upstox v3   |   | - PVT/EMA50  |   | - News Intel   (5) |
|            |   | - Kite (stub) |   | - Signals A-E|   | - AI Research  (6) |
|            |   | - Inst. Cache |   | - Scoring    |   | - Backtest     (7) |
+-----+------+   +-------+-------+   +------+-------+   | - APScheduler  (7) |
      |                  |                  |           +---------+----------+
      +------------------+------------------+---------------------+
                         |
                         v
+-----------------------------------------------------------------------------+
|                     SQLite Persistence (WAL Mode)                           |
|  watchlists | watchlist_items | instruments | ohlcv_candles |               |
|  technical_scan_runs | technical_results | alert_deduplication              |
|  [Phase 4+: fundamentals, news_articles, ai_reports, backtest_runs]         |
+-----------------------------------------------------------------------------+
```

### Core Architectural Principles

1. **Strict Separation of Secrets & UI**: All brokerage credentials (`UPSTOX_ACCESS_TOKEN`, `UPSTOX_API_KEY`, `GEMINI_API_KEY`) live exclusively in backend environment variables. The Streamlit UI communicates solely with the FastAPI backend via HTTP.
2. **Zero Fabricated Data**: If Upstox credentials are missing, expired, or an API call fails, the provider raises a typed `MarketDataError` with the exact diagnostic reason. The engine never substitutes synthetic or placeholder prices, fundamentals, or news.
3. **Completed-Candle Determinism**: Every NSE bar is tagged with exact IST session boundaries (`09:15–13:15` and `13:15–15:30` for `4h`; `09:15–15:30` for `1d`). By default, indicators and signals operate strictly on completed bars to avoid repainting.
4. **TradingView-Faithful Mathematics**:
   - `PVT(t) = PVT(t-1) + ((Close(t) - Close(t-1)) / Close(t-1)) * Volume(t)`
   - `EMA(source, N)` initialized with the SMA of the first `N` valid values, then smoothed using `alpha = 2 / (N + 1)` (matching Pine Script `ta.ema`).
   - `RSI(14)` uses Wilder's RMA smoothing (`alpha = 1 / 14`, matching Pine Script `ta.rsi`).
5. **Deterministic Shortlisting Before AI**: Technical and fundamental screening runs purely in deterministic Python/NumPy/Pandas. Optional AI synthesis (Phase 6) runs only on shortlisted candidates using persisted factual records.

---

## 2. Module Layout (`src/stock_intel/`)

| Module | Responsibility | Phase |
| :--- | :--- | :--- |
| `config.py` | Typed `pydantic-settings` configuration for provider, indicators, weights, and security | 1–2 |
| `db/` | SQLAlchemy 2.0 ORM models & SQLite WAL session management | 1–7 |
| `watchlist/` | CSV parsing, flexible header mapping, NSE symbol validation, duplicate detection, create/replace/update watchlists | 1 |
| `market_data/` | `MarketDataProvider` ABC, Upstox instrument master (`NSE.json.gz`) resolver, Upstox v3 historical (quarterly chunking for `4h`) + intraday adapter, freshness status, SQLite candle cache | 1 |
| `technical/` | PVT, EMA50 of PVT, RSI14, EMA20/50/200, MACD, AvgVol20, RVol, 52W High/Low, RS vs Nifty 500, Signals A–E, alert deduplication, configurable 0–100 scoring | 2 |
| `api/` | FastAPI routes (`/health`, `/api/watchlists`, `/api/market-data`, `/api/technical`) | 1–2 |
| `fundamentals/` | Financial statements, YoY growth, ROE/ROCE, D/E, CFO/FCF, pledging, quality tiering | 4 |
| `news/` | NSE/BSE corporate filings & reliable news ingestion, deduplication, sentiment/impact tagging | 5 |
| `ai_assistant/` | Configurable LLM (Gemini / OpenAI-compatible) synthesis grounded in retrieved facts | 6 |
| `backtest/` | Point-in-time historical crossover simulation (5/10/20/40 sessions, MFE/MAE, costs/slippage) | 7 |
| `scheduler/` | APScheduler post-market cron jobs (`15:45 IST Mon–Fri`), diff detection, daily summary | 7 |

---

## 3. Incremental Implementation Plan (Phases 1–7)

### Phase 1: CSV Upload, Stock Validation & Market-Data Integration *(Implemented)*
- Flexible CSV parser accepting `Symbol`, `Company Name`, `Exchange`, `TradingView Symbol`, `Category`.
- Symbol normalization, duplicate detection with row numbers, invalid row reporting.
- Persistent watchlists with `create`, `replace`, and `update` modes.
- `MarketDataProvider` abstraction + `UpstoxProvider` (Upstox API v3):
  - Downloads & caches `NSE.json.gz` instrument master to resolve `NSE_EQ|<ISIN>` and `NSE_INDEX|Nifty 500`.
  - Fetches 1+ year of `1d` and `4h` candles (automatic ~85-day chunking for `4h` due to Upstox's 1-quarter-per-request limit) + current-day intraday candles.
  - Tags `is_completed`, `fetched_at`, `latest_candle_timestamp`, and `data_status` (`current`, `intraday_live`, `end_of_day`, `delayed`, `error`).
  - Explicit error propagation with zero fabricated data.

### Phase 2: PVT, EMA 50 & Technical Signal Engine *(Implemented)*
- TradingView-compatible `compute_pvt` and SMA-seeded `compute_ema`.
- Additional indicators: `RSI 14`, `EMA 20/50/200`, `MACD (12,26,9)`, `Avg Volume 20`, `Relative Volume`, `52W High/Low` distance, `Relative Strength vs Nifty 500`.
- Signal detectors:
  - **Signal A (Early Accumulation)**: PVT below & converging toward EMA 50, price consolidation, improving volume balance, weakening selling pressure.
  - **Signal B (Bullish PVT Crossover)**: Exact crossover candle timestamp, recency flags (within last `1`, `3`, `5` completed candles), `% price change` since crossover.
  - **Signal C (Confirmed Bullish Trend)**: PVT > EMA 50, price > EMA 20 (and preferably EMA 50), volume confirmation.
  - **Signal D (Volume Accumulation)**: `1.5x` and `2.0x` volume spikes on modest price change with rising PVT, plus candle-close quality check to avoid naively assuming high volume = buying.
  - **Signal E (Breakout)**: Resistance break with volume & PVT confirmation, plus explicit detection of **false breakouts** and **failed retests**.
- Alert deduplication table (`alert_deduplication`) keyed by `(symbol, exchange, timeframe, signal_type, crossover_timestamp)`.
- Configurable 0–100 technical scoring engine distinguishing `early` vs `confirmed` setups without rewarding oversold RSI blindly.
- Unit & integration tests verifying exact PVT/EMA50 values and crossover dates on deterministic OHLCV series.

### Phase 3: Technical Scanner & Ranking Dashboard *(Next)*
- Full multi-page Streamlit UI (Overview, Technical Scanner, Stock Detail with interactive Plotly candlestick + PVT/EMA50 + volume subplots, Settings).
- Composite ranking framework (`50%` Technical / `30%` Fundamental / `20%` News) with separate data-completeness & confidence indicators.
- Buckets: Top 5, Next 10, Early Accumulation, Fresh PVT Crossovers, Confirmed Breakouts, Caution/Avoid.

### Phase 4: Fundamental Analysis
- Separate `fundamentals` module ingesting quarterly & annual financial metrics with reporting period, source, and retrieval date.
- Configurable screening thresholds and tier classification (`Strong`, `Average`, `Weak`, `Insufficient data`).

### Phase 5: News Intelligence
- NSE/BSE corporate announcements & reliable news aggregation for shortlisted symbols only.
- URL/title deduplication, business impact classification, confirmed vs speculative tagging.

### Phase 6: AI Research Reports
- Pluggable AI provider (`Gemini` default) generating the 9-section structured research brief strictly from retrieved technical, fundamental, and news records.

### Phase 7: Historical Backtesting & Scheduled Automation
- No-lookahead backtesting engine measuring 5/10/20/40-session forward returns, MFE, MAE, win rate, drawdown, and brokerage/slippage impact.
- APScheduler post-market NSE scan (`15:45 IST`), historical scan comparison, newly emerging signal diffs, and daily summary generation.
