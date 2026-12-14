"""Backtesting endpoints (Part 12)."""

from datetime import datetime, timedelta

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel
from sqlalchemy.orm import Session

from stock_intel.api.dependencies import get_provider, verify_auth
from stock_intel.backtest.engine import BacktestConfig, BacktestReport, run_pvt_crossover_backtest
from stock_intel.config import Settings, get_settings
from stock_intel.db.database import get_db
from stock_intel.db.models import BacktestRunRecord
from stock_intel.market_data.base import MarketDataError, MarketDataProvider, Timeframe
from stock_intel.market_data.candles import IST, load_cached_candles, upsert_candles

router = APIRouter(prefix="/api/backtest", tags=["backtesting"], dependencies=[Depends(verify_auth)])


class BacktestRequest(BaseModel):
    exchange: str = "NSE"
    timeframe: Timeframe = "4h"
    refresh_market_data: bool = False
    config: BacktestConfig = BacktestConfig()


@router.post("/{symbol}", response_model=BacktestReport)
def run_symbol_backtest(
    symbol: str,
    req: BacktestRequest,
    db: Session = Depends(get_db),
    provider: MarketDataProvider = Depends(get_provider),
    settings: Settings = Depends(get_settings),
) -> BacktestReport:
    df = load_cached_candles(db, symbol=symbol, exchange=req.exchange, timeframe=req.timeframe, completed_only=True)
    if df.empty or req.refresh_market_data:
        end_dt = datetime.now(IST).date()
        start_dt = end_dt - timedelta(days=max(settings.ohlcv_lookback_days, 365))
        try:
            res = provider.fetch_ohlcv(
                symbol=symbol,
                exchange=req.exchange,
                timeframe=req.timeframe,
                start_date=start_dt,
                end_date=end_dt,
                include_intraday=False,
            )
            upsert_candles(db, res)
            df = res.candles
        except MarketDataError as exc:
            code = exc.status_code if exc.status_code in (400, 401, 403, 404, 429) else status.HTTP_502_BAD_GATEWAY
            raise HTTPException(status_code=code, detail=exc.message) from exc

    try:
        report = run_pvt_crossover_backtest(
            symbol=symbol,
            exchange=req.exchange,
            timeframe=req.timeframe,
            candles_df=df,
            config=req.config,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    rec = BacktestRunRecord(
        symbol=report.symbol,
        exchange=report.exchange,
        timeframe=report.timeframe,
        ema_period=report.config.ema_period,
        total_signals=report.overall.total_signals,
        summary_json=report.model_dump_json(),
    )
    db.add(rec)
    db.commit()
    return report
