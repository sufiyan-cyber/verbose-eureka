"""Market data retrieval, instrument resolution, and freshness endpoints."""

from datetime import date, datetime, timedelta
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from stock_intel.api.dependencies import get_provider, verify_auth
from stock_intel.config import Settings, get_settings
from stock_intel.db.database import get_db
from stock_intel.db.models import MarketFetchLog
from stock_intel.market_data.base import MarketDataError, MarketDataProvider, Timeframe
from stock_intel.market_data.candles import (
    IST,
    evaluate_data_freshness,
    load_cached_candles,
    log_market_fetch,
    upsert_candles,
)

router = APIRouter(prefix="/api/market-data", tags=["market-data"], dependencies=[Depends(verify_auth)])


class FetchOHLCVRequest(BaseModel):
    symbol: str
    exchange: str = "NSE"
    timeframe: Timeframe = "4h"
    lookback_days: int = Field(default=365, ge=30, le=3650)
    include_intraday: bool = True


class CandleOut(BaseModel):
    timestamp: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float
    oi: float
    is_completed: bool


class MarketDataResponse(BaseModel):
    symbol: str
    exchange: str
    instrument_key: str | None = None
    timeframe: Timeframe
    provider: str
    fetched_at: datetime
    latest_candle_timestamp: datetime | None = None
    data_status: str
    is_delayed: bool
    freshness_note: str
    completed_candle_count: int
    total_candle_count: int
    warnings: list[str] = Field(default_factory=list)
    candles: list[CandleOut] = Field(default_factory=list)


@router.post("/fetch", response_model=MarketDataResponse)
def fetch_symbol_ohlcv(
    req: FetchOHLCVRequest,
    db: Session = Depends(get_db),
    provider: MarketDataProvider = Depends(get_provider),
) -> MarketDataResponse:
    end_dt = datetime.now(IST).date()
    start_dt = end_dt - timedelta(days=req.lookback_days)

    try:
        result = provider.fetch_ohlcv(
            symbol=req.symbol,
            exchange=req.exchange,
            timeframe=req.timeframe,
            start_date=start_dt,
            end_date=end_dt,
            include_intraday=req.include_intraday,
        )
    except MarketDataError as exc:
        log_market_fetch(
            db,
            symbol=req.symbol,
            exchange=req.exchange,
            timeframe=req.timeframe,
            provider=provider.provider_name,
            status="error",
            error_message=exc.message,
        )
        http_status = exc.status_code if exc.status_code in (400, 401, 403, 404, 429) else status.HTTP_502_BAD_GATEWAY
        raise HTTPException(status_code=http_status, detail=exc.message) from exc

    upsert_candles(db, result)
    log_market_fetch(
        db,
        symbol=result.symbol,
        exchange=result.exchange,
        timeframe=result.timeframe,
        provider=result.provider,
        status=result.data_status,
        candle_count=result.total_candle_count,
        latest_candle_timestamp=result.latest_candle_timestamp,
    )

    candles_out = [
        CandleOut(
            timestamp=row.timestamp.to_pydatetime() if hasattr(row.timestamp, "to_pydatetime") else row.timestamp,
            open=float(row.open),
            high=float(row.high),
            low=float(row.low),
            close=float(row.close),
            volume=float(row.volume),
            oi=float(row.oi),
            is_completed=bool(row.is_completed),
        )
        for row in result.candles.itertuples(index=False)
    ]

    return MarketDataResponse(
        symbol=result.symbol,
        exchange=result.exchange,
        instrument_key=result.instrument_key,
        timeframe=result.timeframe,
        provider=result.provider,
        fetched_at=result.fetched_at,
        latest_candle_timestamp=result.latest_candle_timestamp,
        data_status=result.data_status,
        is_delayed=result.is_delayed,
        freshness_note=result.freshness_note,
        completed_candle_count=result.completed_candle_count,
        total_candle_count=result.total_candle_count,
        warnings=result.warnings,
        candles=candles_out,
    )


@router.get("/{symbol}", response_model=MarketDataResponse)
def get_cached_symbol_ohlcv(
    symbol: str,
    exchange: str = Query(default="NSE"),
    timeframe: Timeframe = Query(default="4h"),
    completed_only: bool = Query(default=False),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> MarketDataResponse:
    df = load_cached_candles(db, symbol=symbol, exchange=exchange, timeframe=timeframe, completed_only=completed_only)
    if df.empty:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No cached {timeframe} candles found for {exchange}:{symbol.upper()}. Fetch from provider first.",
        )

    latest_log = db.execute(
        select(MarketFetchLog)
        .where(
            MarketFetchLog.symbol == symbol.upper(),
            MarketFetchLog.exchange == exchange.upper(),
            MarketFetchLog.timeframe == timeframe,
        )
        .order_by(MarketFetchLog.fetched_at.desc())
        .limit(1)
    ).scalar_one_or_none()

    latest_ts = df["timestamp"].iloc[-1]
    latest_dt = latest_ts.to_pydatetime() if hasattr(latest_ts, "to_pydatetime") else latest_ts
    data_status, is_delayed, freshness_note = evaluate_data_freshness(latest_dt, timeframe=timeframe)

    candles_out = [
        CandleOut(
            timestamp=row.timestamp.to_pydatetime() if hasattr(row.timestamp, "to_pydatetime") else row.timestamp,
            open=float(row.open),
            high=float(row.high),
            low=float(row.low),
            close=float(row.close),
            volume=float(row.volume),
            oi=float(row.oi),
            is_completed=bool(row.is_completed),
        )
        for row in df.itertuples(index=False)
    ]

    return MarketDataResponse(
        symbol=symbol.upper(),
        exchange=exchange.upper(),
        instrument_key=None,
        timeframe=timeframe,
        provider=latest_log.provider if latest_log else settings.market_data_provider,
        fetched_at=latest_log.fetched_at if latest_log else datetime.now(IST),
        latest_candle_timestamp=latest_dt,
        data_status=data_status,
        is_delayed=is_delayed,
        freshness_note=freshness_note,
        completed_candle_count=int(df["is_completed"].sum()),
        total_candle_count=len(df),
        candles=candles_out,
    )
