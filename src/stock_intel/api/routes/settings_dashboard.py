"""Dashboard overview aggregation and non-secret Settings routes."""

import json
from datetime import datetime, timedelta, timezone
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from stock_intel.api.dependencies import verify_auth
from stock_intel.config import Settings, TechnicalWeights, get_settings
from stock_intel.db.database import get_db
from stock_intel.db.models import (
    FundamentalProfile,
    NewsArticle,
    TechnicalScanResult,
    TechnicalScanRun,
)

router = APIRouter(prefix="/api", tags=["dashboard-settings"], dependencies=[Depends(verify_auth)])


class DashboardSummaryResponse(BaseModel):
    latest_scan_run_id: int | None = None
    latest_scan_timestamp: datetime | None = None
    timeframe: str | None = None
    total_stocks_scanned: int = 0
    fresh_pvt_crossovers: int = 0
    early_accumulation_count: int = 0
    confirmed_bullish_count: int = 0
    recovery_candidates_count: int = 0
    top_5_technical: list[dict[str, Any]] = Field(default_factory=list)
    strong_fundamentals: list[dict[str, Any]] = Field(default_factory=list)
    important_market_news: list[dict[str, Any]] = Field(default_factory=list)


class RuntimeSettingsOut(BaseModel):
    market_data_provider: str
    upstox_token_configured: bool
    default_timeframe: str
    only_completed_candles: bool
    ohlcv_lookback_days: int
    pvt_ema_period: int
    rsi_period: int
    ema_fast_period: int
    ema_mid_period: int
    ema_slow_period: int
    breakout_lookback_bars: int
    weights: TechnicalWeights
    ai_provider: str
    nvidia_configured: bool
    nvidia_model: str
    nvidia_base_url: str
    apify_configured: bool
    auth_enabled: bool


class UpdateRuntimeSettingsRequest(BaseModel):
    default_timeframe: str | None = None
    only_completed_candles: bool | None = None
    pvt_ema_period: int | None = Field(default=None, ge=5, le=200)
    rsi_period: int | None = Field(default=None, ge=2, le=50)
    ema_fast_period: int | None = Field(default=None, ge=2, le=100)
    ema_mid_period: int | None = Field(default=None, ge=5, le=200)
    ema_slow_period: int | None = Field(default=None, ge=20, le=400)
    breakout_lookback_bars: int | None = Field(default=None, ge=5, le=120)
    nvidia_model: str | None = None
    weights: TechnicalWeights | None = None


@router.get("/dashboard/summary", response_model=DashboardSummaryResponse)
def get_dashboard_summary(db: Session = Depends(get_db)) -> DashboardSummaryResponse:
    latest_run = db.execute(
        select(TechnicalScanRun)
        .where(TechnicalScanRun.status == "completed")
        .order_by(TechnicalScanRun.started_at.desc())
        .limit(1)
    ).scalar_one_or_none()

    top_5: list[dict[str, Any]] = []
    early_count = 0
    confirmed_count = 0
    recovery_count = 0

    if latest_run is not None:
        rows = db.execute(
            select(TechnicalScanResult)
            .where(TechnicalScanResult.scan_run_id == latest_run.id)
            .order_by(TechnicalScanResult.score_total.desc())
        ).scalars().all()

        for r in rows:
            if r.signal_stage == "early_accumulation":
                early_count += 1
            elif r.signal_stage in ("confirmed_bullish", "fresh_crossover", "breakout"):
                confirmed_count += 1
            elif r.signal_stage == "recovery_candidate":
                recovery_count += 1

        for r in rows[:5]:
            top_5.append(
                {
                    "symbol": r.symbol,
                    "exchange": r.exchange,
                    "close_price": r.close_price,
                    "score_total": r.score_total,
                    "signal_stage": r.signal_stage,
                    "crossover_timestamp": r.crossover_timestamp,
                    "candles_since_crossover": r.candles_since_crossover,
                    "relative_volume": r.relative_volume,
                    "rsi_14": r.rsi_14,
                    "tradingview_url": f"https://www.tradingview.com/chart/?symbol={r.exchange}:{r.symbol}",
                }
            )

    strong_funds_rows = db.execute(
        select(FundamentalProfile)
        .where(FundamentalProfile.classification == "Strong fundamentals")
        .order_by(FundamentalProfile.fundamental_score.desc())
        .limit(10)
    ).scalars().all()
    strong_funds = [
        {
            "symbol": f.symbol,
            "exchange": f.exchange,
            "company_name": f.company_name,
            "sector": f.sector,
            "fundamental_score": f.fundamental_score,
            "data_completeness_pct": f.data_completeness_pct,
        }
        for f in strong_funds_rows
    ]

    cutoff = datetime.now(timezone.utc) - timedelta(days=7)
    news_rows = db.execute(
        select(NewsArticle)
        .where(NewsArticle.published_at >= cutoff)
        .order_by(NewsArticle.impact_score.desc(), NewsArticle.published_at.desc())
        .limit(8)
    ).scalars().all()
    important_news = [
        {
            "id": n.id,
            "headline": n.headline,
            "source": n.source,
            "published_at": n.published_at.isoformat(),
            "category": n.category,
            "impact_score": n.impact_score,
            "impact_tier": n.impact_tier,
            "sentiment": n.sentiment,
            "url": n.url,
        }
        for n in news_rows
    ]

    return DashboardSummaryResponse(
        latest_scan_run_id=latest_run.id if latest_run else None,
        latest_scan_timestamp=latest_run.completed_at or latest_run.started_at if latest_run else None,
        timeframe=latest_run.timeframe if latest_run else None,
        total_stocks_scanned=latest_run.succeeded_count if latest_run else 0,
        fresh_pvt_crossovers=latest_run.fresh_crossover_count if latest_run else 0,
        early_accumulation_count=early_count,
        confirmed_bullish_count=confirmed_count,
        recovery_candidates_count=recovery_count,
        top_5_technical=top_5,
        strong_fundamentals=strong_funds,
        important_market_news=important_news,
    )


@router.get("/settings", response_model=RuntimeSettingsOut)
def read_settings(settings: Settings = Depends(get_settings)) -> RuntimeSettingsOut:
    return RuntimeSettingsOut(
        market_data_provider=settings.market_data_provider,
        upstox_token_configured=bool(settings.effective_upstox_token()),
        default_timeframe=settings.default_timeframe,
        only_completed_candles=settings.only_completed_candles,
        ohlcv_lookback_days=settings.ohlcv_lookback_days,
        pvt_ema_period=settings.pvt_ema_period,
        rsi_period=settings.rsi_period,
        ema_fast_period=settings.ema_fast_period,
        ema_mid_period=settings.ema_mid_period,
        ema_slow_period=settings.ema_slow_period,
        breakout_lookback_bars=settings.breakout_lookback_bars,
        weights=settings.technical_weights(),
        ai_provider=settings.ai_provider,
        nvidia_configured=bool(settings.nvidia_api_key.strip()),
        nvidia_model=settings.nvidia_model,
        nvidia_base_url=settings.nvidia_base_url,
        apify_configured=bool(settings.apify_token.strip()),
        auth_enabled=settings.auth_enabled,
    )


@router.put("/settings", response_model=RuntimeSettingsOut)
def update_settings(
    req: UpdateRuntimeSettingsRequest,
    settings: Settings = Depends(get_settings),
) -> RuntimeSettingsOut:
    if req.default_timeframe is not None:
        if req.default_timeframe not in ("4h", "1d"):
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Timeframe must be '4h' or '1d'.")
        settings.default_timeframe = req.default_timeframe
    if req.only_completed_candles is not None:
        settings.only_completed_candles = req.only_completed_candles
    if req.pvt_ema_period is not None:
        settings.pvt_ema_period = req.pvt_ema_period
    if req.rsi_period is not None:
        settings.rsi_period = req.rsi_period
    if req.ema_fast_period is not None:
        settings.ema_fast_period = req.ema_fast_period
    if req.ema_mid_period is not None:
        settings.ema_mid_period = req.ema_mid_period
    if req.ema_slow_period is not None:
        settings.ema_slow_period = req.ema_slow_period
    if req.breakout_lookback_bars is not None:
        settings.breakout_lookback_bars = req.breakout_lookback_bars
    if req.nvidia_model is not None and req.nvidia_model.strip():
        settings.nvidia_model = req.nvidia_model.strip()
    if req.weights is not None:
        settings.weight_pvt_crossover = req.weights.pvt_crossover
        settings.weight_volume_confirmation = req.weights.volume_confirmation
        settings.weight_price_trend = req.weights.price_trend
        settings.weight_breakout_behaviour = req.weights.breakout_behaviour
        settings.weight_relative_strength = req.weights.relative_strength
        settings.weight_rsi_momentum = req.weights.rsi_momentum
    return read_settings(settings)
