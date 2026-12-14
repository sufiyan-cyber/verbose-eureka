"""Phase 2 Technical Analysis & Watchlist Scanner endpoints."""

from datetime import datetime, timedelta, timezone
from typing import Annotated, Any

import pandas as pd
from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile, status
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from stock_intel.api.dependencies import get_provider, verify_auth
from stock_intel.config import Settings, TechnicalWeights, get_settings
from stock_intel.db.database import get_db
from stock_intel.db.models import TechnicalScanRun, Watchlist
from stock_intel.market_data.base import MarketDataError, MarketDataProvider, Timeframe
from stock_intel.market_data.candles import (
    IST,
    evaluate_data_freshness,
    load_cached_candles,
    log_market_fetch,
    upsert_candles,
)
from stock_intel.technical.engine import (
    TechnicalSnapshot,
    analyze_ohlcv,
    build_indicator_config,
    persist_scan_result,
    record_deduplicated_alerts,
)
from stock_intel.technical.tv_validator import (
    TVValidationResult,
    parse_tradingview_ohlcv_csv,
    validate_tradingview_df,
)

router = APIRouter(prefix="/api/technical", tags=["technical"], dependencies=[Depends(verify_auth)])


class AnalyzeSymbolRequest(BaseModel):
    exchange: str = "NSE"
    timeframe: Timeframe = "4h"
    refresh_market_data: bool = False
    only_completed_candles: bool = True
    weights: TechnicalWeights | None = None


class IndicatorSeriesPoint(BaseModel):
    timestamp: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float
    pvt: float | None = None
    ema_pvt: float | None = None
    ema_20: float | None = None
    ema_50: float | None = None
    ema_200: float | None = None
    rsi_14: float | None = None
    macd: float | None = None
    macd_signal: float | None = None
    macd_hist: float | None = None
    relative_volume: float | None = None


class AnalyzeSymbolResponse(BaseModel):
    snapshot: TechnicalSnapshot
    series: list[IndicatorSeriesPoint]


class ScanWatchlistRequest(BaseModel):
    timeframe: Timeframe = "4h"
    refresh_market_data: bool = False
    only_completed_candles: bool = True
    weights: TechnicalWeights | None = None


class ScanFailureItem(BaseModel):
    symbol: str
    exchange: str
    error: str


class ScanWatchlistResponse(BaseModel):
    scan_run_id: int
    watchlist_id: int
    watchlist_name: str
    timeframe: Timeframe
    started_at: datetime
    completed_at: datetime
    total_symbols: int
    succeeded_count: int
    failed_count: int
    signals_detected_count: int
    fresh_crossover_count: int
    results: list[TechnicalSnapshot]
    failures: list[ScanFailureItem]


def _clean(val: Any) -> float | None:
    if val is None or pd.isna(val):
        return None
    return float(val)


def _load_or_fetch_candles(
    *,
    symbol: str,
    exchange: str,
    timeframe: Timeframe,
    refresh: bool,
    db: Session,
    provider: MarketDataProvider,
    settings: Settings,
) -> tuple[pd.DataFrame, str]:
    if not refresh:
        cached = load_cached_candles(db, symbol=symbol, exchange=exchange, timeframe=timeframe)
        if not cached.empty:
            latest_ts = cached["timestamp"].iloc[-1]
            latest_dt = latest_ts.to_pydatetime() if hasattr(latest_ts, "to_pydatetime") else latest_ts
            data_status, _, _ = evaluate_data_freshness(latest_dt, timeframe=timeframe)
            return cached, data_status

    end_dt = datetime.now(IST).date()
    start_dt = end_dt - timedelta(days=settings.ohlcv_lookback_days)
    res = provider.fetch_ohlcv(
        symbol=symbol,
        exchange=exchange,
        timeframe=timeframe,
        start_date=start_dt,
        end_date=end_dt,
        include_intraday=True,
    )
    upsert_candles(db, res)
    log_market_fetch(
        db,
        symbol=res.symbol,
        exchange=res.exchange,
        timeframe=res.timeframe,
        provider=res.provider,
        status=res.data_status,
        candle_count=res.total_candle_count,
        latest_candle_timestamp=res.latest_candle_timestamp,
    )
    return res.candles, res.data_status


@router.post("/analyze/{symbol}", response_model=AnalyzeSymbolResponse)
def analyze_single_symbol(
    symbol: str,
    req: AnalyzeSymbolRequest,
    db: Session = Depends(get_db),
    provider: MarketDataProvider = Depends(get_provider),
    settings: Settings = Depends(get_settings),
) -> AnalyzeSymbolResponse:
    try:
        candles_df, data_status = _load_or_fetch_candles(
            symbol=symbol,
            exchange=req.exchange,
            timeframe=req.timeframe,
            refresh=req.refresh_market_data,
            db=db,
            provider=provider,
            settings=settings,
        )
    except MarketDataError as exc:
        http_code = exc.status_code if exc.status_code in (400, 401, 403, 404, 429) else status.HTTP_502_BAD_GATEWAY
        raise HTTPException(status_code=http_code, detail=exc.message) from exc

    # Load benchmark Nifty 500 if cached or refresh requested
    bench_df: pd.DataFrame | None = None
    try:
        bench_df, _ = _load_or_fetch_candles(
            symbol=settings.benchmark_symbol,
            exchange="NSE",
            timeframe=req.timeframe,
            refresh=req.refresh_market_data,
            db=db,
            provider=provider,
            settings=settings,
        )
    except MarketDataError:
        bench_df = load_cached_candles(db, symbol=settings.benchmark_symbol, exchange="NSE", timeframe=req.timeframe)
        if bench_df.empty:
            bench_df = None

    try:
        snapshot, enriched = analyze_ohlcv(
            symbol=symbol,
            exchange=req.exchange,
            timeframe=req.timeframe,
            candles_df=candles_df,
            data_status=data_status,
            benchmark_df=bench_df,
            only_completed=req.only_completed_candles,
            indicator_config=build_indicator_config(settings),
            weights=req.weights or settings.technical_weights(),
            breakout_lookback_bars=settings.breakout_lookback_bars,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    series = [
        IndicatorSeriesPoint(
            timestamp=row.timestamp.to_pydatetime() if hasattr(row.timestamp, "to_pydatetime") else row.timestamp,
            open=float(row.open),
            high=float(row.high),
            low=float(row.low),
            close=float(row.close),
            volume=float(row.volume),
            pvt=_clean(row.pvt),
            ema_pvt=_clean(row.ema_pvt),
            ema_20=_clean(row.ema_20),
            ema_50=_clean(row.ema_50),
            ema_200=_clean(row.ema_200),
            rsi_14=_clean(row.rsi_14),
            macd=_clean(row.macd),
            macd_signal=_clean(row.macd_signal),
            macd_hist=_clean(row.macd_hist),
            relative_volume=_clean(row.relative_volume),
        )
        for row in enriched.itertuples(index=False)
    ]
    return AnalyzeSymbolResponse(snapshot=snapshot, series=series)


@router.post("/scan/{watchlist_id}", response_model=ScanWatchlistResponse)
def scan_watchlist(
    watchlist_id: int,
    req: ScanWatchlistRequest,
    db: Session = Depends(get_db),
    provider: MarketDataProvider = Depends(get_provider),
    settings: Settings = Depends(get_settings),
) -> ScanWatchlistResponse:
    wl = db.execute(
        select(Watchlist).options(selectinload(Watchlist.items)).where(Watchlist.id == watchlist_id)
    ).scalar_one_or_none()
    if wl is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Watchlist {watchlist_id} not found.")

    started_at = datetime.now(timezone.utc)
    scan_run = TechnicalScanRun(
        watchlist_id=wl.id,
        timeframe=req.timeframe,
        provider=provider.provider_name,
        total_symbols=len(wl.items),
        status="running",
        started_at=started_at,
    )
    db.add(scan_run)
    db.commit()
    db.refresh(scan_run)

    # Benchmark candles (best-effort)
    bench_df: pd.DataFrame | None = None
    try:
        bench_df, _ = _load_or_fetch_candles(
            symbol=settings.benchmark_symbol,
            exchange="NSE",
            timeframe=req.timeframe,
            refresh=req.refresh_market_data,
            db=db,
            provider=provider,
            settings=settings,
        )
    except MarketDataError:
        cached_bench = load_cached_candles(db, symbol=settings.benchmark_symbol, exchange="NSE", timeframe=req.timeframe)
        bench_df = cached_bench if not cached_bench.empty else None

    results: list[TechnicalSnapshot] = []
    failures: list[ScanFailureItem] = []
    signals_detected = 0
    fresh_crossovers = 0

    ind_cfg = build_indicator_config(settings)
    weights = req.weights or settings.technical_weights()

    for item in wl.items:
        try:
            candles_df, data_status = _load_or_fetch_candles(
                symbol=item.symbol,
                exchange=item.exchange,
                timeframe=req.timeframe,
                refresh=req.refresh_market_data,
                db=db,
                provider=provider,
                settings=settings,
            )
            snapshot, _ = analyze_ohlcv(
                symbol=item.symbol,
                exchange=item.exchange,
                timeframe=req.timeframe,
                candles_df=candles_df,
                data_status=data_status,
                benchmark_df=bench_df,
                only_completed=req.only_completed_candles,
                indicator_config=ind_cfg,
                weights=weights,
                breakout_lookback_bars=settings.breakout_lookback_bars,
            )
            record_deduplicated_alerts(db, scan_run.id, snapshot)
            persist_scan_result(db, scan_run.id, snapshot)
            results.append(snapshot)
            if snapshot.score.signal_stage != "neutral":
                signals_detected += 1
            if snapshot.signals.signal_b.triggered:
                fresh_crossovers += 1
        except (MarketDataError, ValueError) as exc:
            msg = exc.message if isinstance(exc, MarketDataError) else str(exc)
            failures.append(ScanFailureItem(symbol=item.symbol, exchange=item.exchange, error=msg))

    results.sort(key=lambda s: s.score.total_score, reverse=True)
    completed_at = datetime.now(timezone.utc)

    scan_run.succeeded_count = len(results)
    scan_run.failed_count = len(failures)
    scan_run.signals_detected_count = signals_detected
    scan_run.fresh_crossover_count = fresh_crossovers
    scan_run.status = "completed"
    scan_run.completed_at = completed_at
    db.commit()

    return ScanWatchlistResponse(
        scan_run_id=scan_run.id,
        watchlist_id=wl.id,
        watchlist_name=wl.name,
        timeframe=req.timeframe,
        started_at=started_at,
        completed_at=completed_at,
        total_symbols=len(wl.items),
        succeeded_count=len(results),
        failed_count=len(failures),
        signals_detected_count=signals_detected,
        fresh_crossover_count=fresh_crossovers,
        results=results,
        failures=failures,
    )


@router.post("/validate-tv-csv", response_model=TVValidationResult)
async def validate_tradingview_csv_endpoint(
    file: Annotated[UploadFile, File(...)],
    symbol: Annotated[str, Form()] = "FORCEMOT",
    timeframe: Annotated[str, Form()] = "4h",
    ema_period: Annotated[int, Form()] = 50,
) -> TVValidationResult:
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Uploaded TradingView CSV is empty.")
    try:
        df = parse_tradingview_ohlcv_csv(raw)
        return validate_tradingview_df(
            df,
            symbol=symbol,
            timeframe=timeframe,
            ema_period=ema_period,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

