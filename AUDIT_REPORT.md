# Complete Codebase Audit Report — Stock Intelligence & Swing Trading Scanner

**Audit Date:** 2026-12-14  
**Scope:** Full repository inspection (`a:\stocks`: 50 project files, 4,364 Python lines, plus pre-existing `bse_scans/` Apify BSE catalyst outputs).

---

## 1. Existing Architecture & Integrations Inventory

| Area | Current Location | Status | Notes |
| :--- | :--- | :--- | :--- |
| **FastAPI Backend** | `src/stock_intel/api/` (`main.py`, `dependencies.py`, `routes/`) | **Working** | `/health`, `/api/watchlists`, `/api/market-data`, `/api/technical`. Optional HTTP Basic auth (`AUTH_ENABLED`). |
| **SQLite Persistence** | `src/stock_intel/db/` (`database.py`, `models.py`) | **Working** | WAL mode + foreign keys enabled; 8 ORM tables for watchlists, instruments, OHLCV candles, fetch logs, scan runs/results, and alert deduplication. |
| **CSV Watchlist Module** | `src/stock_intel/watchlist/` | **Working** | Flexible header normalization, `NSE:`/`.NS`/`.BO` normalization, duplicate & invalid row reporting, `create`/`replace`/`update` modes. |
| **Upstox Integration** | `src/stock_intel/market_data/` (`upstox.py`, `instruments.py`, `candles.py`) | **Working (needs hardening)** | Uses Upstox v3 historical + intraday endpoints, `NSE.json.gz` master cache, 85-day chunking for `4h`, NSE `09:15–13:15` / `13:15–15:30` completion tagging. |
| **Technical Engine** | `src/stock_intel/technical/` (`indicators.py`, `signals.py`, `scoring.py`, `engine.py`) | **Working (partial)** | PVT, SMA-seeded EMA 50, RSI 14 (Wilder), MACD, EMA 20/50/200, 52W, RS vs Nifty 500, Signals A–E, alert dedup, 0–100 scoring. |
| **Frontend (Streamlit)** | `frontend/app.py`, `frontend/api_client.py` | **Partial (3 of 8 pages)** | Has CSV Watchlists, Technical Scanner, and Stock Detail + Plotly chart. Missing Dashboard overview, Fundamentals, Market News, BAC Analysis, Backtesting, Settings. |
| **NVIDIA AI Integration** | `src/stock_intel/ai_assistant/__init__.py` | **Missing / Stub** | Config had `AI_PROVIDER=gemini` / `GEMINI_API_KEY`; no NVIDIA NIM API client, retry, or JSON validation implemented yet. |
| **BAC Scraper (Apify)** | `bse_scans/` (`bse_raw_*.json`, `bse_ranked_*.md`) + `apify-bse` MCP | **External Artifacts Only** | Historical Apify BSE outputs exist on disk, but no Python module, API route, or "BAC Analysis" UI view exists yet. |
| **Market News Intelligence** | `src/stock_intel/news/__init__.py` | **Missing / Stub** | Empty stub; no RSS/official feed fetcher, classifier, impact scorer, macro view, or Stock Detail connection. |
| **Fundamental Analysis** | `src/stock_intel/fundamentals/__init__.py` | **Missing / Stub** | Empty stub; no ORM models, ingestion, metrics, or 4-tier classification. |
| **Historical Backtesting** | `src/stock_intel/backtest/__init__.py` | **Missing / Stub** | Empty stub; no historical crossover simulator, MFE/MAE, or in-sample/out-of-sample split. |
| **Scheduler / Automation** | `src/stock_intel/scheduler/__init__.py` | **Missing / Stub** | `apscheduler` installed in `pyproject.toml`, config flags exist, no scheduler service wired yet. |

---

## 2. Bugs, Gaps & Inconsistencies Discovered

1. **Bug in `evaluate_data_freshness()` (`src/stock_intel/market_data/candles.py`, lines 161–195):**
   - Line 170 checks `if days_gap == 1 and now.weekday() == 0:` (on Monday `weekday == 0`, `days_gap == 1` is Sunday, not Friday), while after-hours weekdays (`16:00` IST) with yesterday's candle (`days_gap == 1`) fell through to `"current"` instead of `"delayed"`.
2. **Upstox Token & Rate-Limit Resilience (`src/stock_intel/config.py`, `upstox.py`):**
   - Needs explicit support for `UPSTOX_ANALYTICS_TOKEN` alongside `UPSTOX_ACCESS_TOKEN`, plus bounded retry/backoff on HTTP `429`/`502`/`503` and explicit error reporting on empty/holiday windows.
3. **PVT / EMA 50 & Signal Coverage Gaps (`src/stock_intel/technical/signals.py`):**
   - Missing **bearish crossover** detection (`PVT` crossing below `EMA 50`).
   - Missing **Signal F: Recovery Candidates** (stocks substantially below 52W highs whose downtrend is stabilizing with improving RS & momentum).
   - Missing automated unit tests for: bearish crossover, no crossover, multiple crossovers, missing candles / NaN gaps, zero-volume candles, and insufficient history (`< 50` bars).
   - Missing **TradingView Validation Utility** to ingest exported TradingView OHLCV CSVs (e.g., Force Motors `4h`), compute PVT & EMA 50, list crossover candles, and export comparison CSVs.
4. **AI Provider Mismatch (`config.py`, `.env.example`, `ai_assistant/`):**
   - Configured for `gemini` instead of **NVIDIA NIM API** (`NVIDIA_API_KEY`, `NVIDIA_BASE_URL`, `NVIDIA_MODEL`), with no client implementation.
5. **BAC Analysis Not Exposed (`bse_scans/`):**
   - Pre-existing Apify BSE scan artifacts in `bse_scans/` are not wired into the backend or UI as an independent "BAC Analysis" module/page.
6. **Frontend Auth Support & Navigation (`frontend/api_client.py`, `frontend/app.py`):**
   - `BackendClient` did not pass Basic Auth credentials when `AUTH_ENABLED=true`.
   - Navigation only exposes 3 views instead of the required 8 sections + TradingView chart links.
7. **Missing Modules (Phases 4–7):**
   - `fundamentals`, `news`, `backtest`, and `scheduler` are stubs with no tests.

---

## 3. Security Findings

- **Good:** `.env` is in `.gitignore`; no secrets are hardcoded in code or sent to Streamlit; `auto_trade_execution` is strictly `False`.
- **To Improve:**
  - Wire optional Basic Auth cleanly between Streamlit and FastAPI when `AUTH_ENABLED=true`.
  - Mask API keys (`UPSTOX_*`, `NVIDIA_API_KEY`, `APIFY_TOKEN`) in `/health` and Settings API responses (expose boolean `configured: true/false` only).
  - Restrict CORS to configured origins rather than wildcarding.

---

## 4. Recommended & Scheduled Remediation Order

1. Fix `candles.py` freshness logic, Upstox `UPSTOX_ANALYTICS_TOKEN` + retry/holiday handling.
2. Validate PVT/EMA50 against an independent reference implementation; add bearish crossovers, Signal F, TradingView CSV validation utility, and full edge-case tests.
3. Implement NVIDIA NIM AI client (`ai_assistant/`) with strict factual grounding and zero LLM usage in scanning math.
4. Expose `bac/` ("BAC Analysis") preserving `bse_scans/` and Apify integration completely separate from technical scoring.
5. Build independent `news/` ("Market News Intelligence") + macro view + non-blocking Stock Detail news relevance.
6. Build `fundamentals/` with strict `(source, reporting_period, retrieved_at)` provenance and zero fabrication.
7. Build no-lookahead `backtest/` engine (5/10/20/40 sessions, MFE/MAE, drawdown, costs/slippage, IS/OOS).
8. Upgrade Streamlit to the full 8-page dashboard with TradingView links and run full QA suite.
