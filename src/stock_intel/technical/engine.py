"""End-to-end technical analysis runner & alert deduplication."""

import json
from datetime import datetime
from typing import Any

import pandas as pd
from pydantic import BaseModel, Field
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.orm import Session

from stock_intel.config import Settings, TechnicalWeights, get_settings
from stock_intel.db.models import AlertDeduplication, TechnicalScanResult
from stock_intel.technical.indicators import (
    IndicatorConfig,
    compute_52w_distances,
    compute_relative_strength_vs_benchmark,
    enrich_with_indicators,
)
from stock_intel.technical.scoring import TechnicalScoreResult, score_technical_setup
from stock_intel.technical.signals import SignalsBundle, detect_all_signals


class TechnicalSnapshot(BaseModel):
    symbol: str
    exchange: str
    timeframe: str
    data_status: str
    latest_candle_timestamp: datetime | None = None
    completed_candle_count: int
    close_price: float | None = None
    pvt: float | None = None
    ema_pvt: float | None = None
    rsi_14: float | None = None
    ema_20: float | None = None
    ema_50: float | None = None
    ema_200: float | None = None
    macd: float | None = None
    macd_signal: float | None = None
    macd_hist: float | None = None
    avg_volume_20: float | None = None
    relative_volume: float | None = None
    high_52w: float | None = None
    low_52w: float | None = None
    dist_52w_high_pct: float | None = None
    dist_52w_low_pct: float | None = None
    rs_excess_return_pct: float | None = None
    rs_ratio_above_ema: bool | None = None
    signals: SignalsBundle
    score: TechnicalScoreResult
    newly_emitted_alerts: list[str] = Field(default_factory=list)


def _clean_float(val: Any, digits: int = 4) -> float | None:
    if val is None or pd.isna(val):
        return None
    return round(float(val), digits)


def analyze_ohlcv(
    *,
    symbol: str,
    exchange: str,
    timeframe: str,
    candles_df: pd.DataFrame,
    data_status: str = "current",
    benchmark_df: pd.DataFrame | None = None,
    only_completed: bool = True,
    indicator_config: IndicatorConfig | None = None,
    weights: TechnicalWeights | None = None,
    breakout_lookback_bars: int = 20,
) -> tuple[TechnicalSnapshot, pd.DataFrame]:
    """
    Run full Phase 2 technical analysis on an OHLCV DataFrame.
    Returns (TechnicalSnapshot, enriched_df).
    """
    if candles_df.empty:
        raise ValueError(f"Cannot run technical analysis on empty candles for {symbol}.")

    work = candles_df.copy()
    if only_completed and "is_completed" in work.columns:
        work = work[work["is_completed"] == True].copy()  # noqa: E712

    work = work.sort_values("timestamp").reset_index(drop=True)
    if work.empty:
        raise ValueError(f"No completed candles available for {symbol} ({timeframe}).")

    cfg = indicator_config or IndicatorConfig()
    enriched = enrich_with_indicators(work, config=cfg)

    bench_work = benchmark_df
    if bench_work is not None and not bench_work.empty and only_completed and "is_completed" in bench_work.columns:
        bench_work = bench_work[bench_work["is_completed"] == True].copy()  # noqa: E712

    high_52w, low_52w, dist_high, dist_low = compute_52w_distances(enriched)
    rs_info = compute_relative_strength_vs_benchmark(enriched, bench_work)

    signals = detect_all_signals(
        enriched,
        breakout_lookback_bars=breakout_lookback_bars,
        dist_52w_high_pct=dist_high,
        rs_info=rs_info,
    )
    score = score_technical_setup(enriched, signals, rs_info, weights=weights)

    latest = enriched.iloc[-1]
    latest_ts = latest["timestamp"].to_pydatetime() if hasattr(latest["timestamp"], "to_pydatetime") else latest["timestamp"]

    snapshot = TechnicalSnapshot(
        symbol=symbol.upper(),
        exchange=exchange.upper(),
        timeframe=timeframe,
        data_status=data_status,
        latest_candle_timestamp=latest_ts,
        completed_candle_count=len(enriched),
        close_price=_clean_float(latest["close"], 4),
        pvt=_clean_float(latest["pvt"], 2),
        ema_pvt=_clean_float(latest["ema_pvt"], 2),
        rsi_14=_clean_float(latest["rsi_14"], 2),
        ema_20=_clean_float(latest["ema_20"], 4),
        ema_50=_clean_float(latest["ema_50"], 4),
        ema_200=_clean_float(latest["ema_200"], 4),
        macd=_clean_float(latest["macd"], 4),
        macd_signal=_clean_float(latest["macd_signal"], 4),
        macd_hist=_clean_float(latest["macd_hist"], 4),
        avg_volume_20=_clean_float(latest["avg_volume_20"], 2),
        relative_volume=_clean_float(latest["relative_volume"], 2),
        high_52w=_clean_float(high_52w, 4),
        low_52w=_clean_float(low_52w, 4),
        dist_52w_high_pct=_clean_float(dist_high, 2),
        dist_52w_low_pct=_clean_float(dist_low, 2),
        rs_excess_return_pct=rs_info["rs_excess_return_pct"],
        rs_ratio_above_ema=rs_info["rs_ratio_above_ema"],
        signals=signals,
        score=score,
    )
    return snapshot, enriched


def record_deduplicated_alerts(
    db: Session,
    scan_run_id: int | None,
    snapshot: TechnicalSnapshot,
) -> list[str]:
    """
    Persist alert keys idempotently so the same crossover candle never creates duplicate alerts.
    Returns list of newly emitted signal names.
    """
    candidates: list[tuple[str, str]] = []
    ts_str = snapshot.latest_candle_timestamp.isoformat() if snapshot.latest_candle_timestamp else ""

    if snapshot.signals.signal_b.triggered and snapshot.signals.signal_b.crossover_timestamp:
        candidates.append(
            ("bullish_pvt_crossover", snapshot.signals.signal_b.crossover_timestamp.isoformat())
        )
    if snapshot.signals.signal_e.triggered and snapshot.signals.signal_e.breakout_timestamp:
        candidates.append(
            ("breakout", snapshot.signals.signal_e.breakout_timestamp.isoformat())
        )
    if snapshot.signals.signal_a.triggered and ts_str:
        candidates.append(("early_accumulation", ts_str))
    if snapshot.signals.signal_d.triggered and ts_str:
        candidates.append(("volume_accumulation", ts_str))

    newly_emitted: list[str] = []
    for sig_type, sig_ts in candidates:
        stmt = (
            sqlite_insert(AlertDeduplication)
            .values(
                symbol=snapshot.symbol,
                exchange=snapshot.exchange,
                timeframe=snapshot.timeframe,
                signal_type=sig_type,
                signal_candle_timestamp=sig_ts,
                scan_run_id=scan_run_id,
            )
            .on_conflict_do_nothing(
                index_elements=[
                    "symbol",
                    "exchange",
                    "timeframe",
                    "signal_type",
                    "signal_candle_timestamp",
                ]
            )
        )
        res = db.execute(stmt)
        if res.rowcount and res.rowcount > 0:
            newly_emitted.append(sig_type)

    if newly_emitted:
        db.commit()
    snapshot.newly_emitted_alerts = newly_emitted
    return newly_emitted


def persist_scan_result(
    db: Session,
    scan_run_id: int,
    snapshot: TechnicalSnapshot,
) -> TechnicalScanResult:
    row = TechnicalScanResult(
        scan_run_id=scan_run_id,
        symbol=snapshot.symbol,
        exchange=snapshot.exchange,
        timeframe=snapshot.timeframe,
        latest_candle_timestamp=(
            snapshot.latest_candle_timestamp.isoformat() if snapshot.latest_candle_timestamp else None
        ),
        data_status=snapshot.data_status,
        close_price=snapshot.close_price,
        pvt=snapshot.pvt,
        ema_pvt=snapshot.ema_pvt,
        rsi_14=snapshot.rsi_14,
        ema_20=snapshot.ema_20,
        ema_50=snapshot.ema_50,
        ema_200=snapshot.ema_200,
        macd=snapshot.macd,
        macd_signal=snapshot.macd_signal,
        relative_volume=snapshot.relative_volume,
        dist_52w_high_pct=snapshot.dist_52w_high_pct,
        dist_52w_low_pct=snapshot.dist_52w_low_pct,
        rs_vs_nifty500=snapshot.rs_excess_return_pct,
        crossover_timestamp=(
            snapshot.signals.signal_b.crossover_timestamp.isoformat()
            if snapshot.signals.signal_b.crossover_timestamp
            else None
        ),
        candles_since_crossover=snapshot.signals.signal_b.candles_since_crossover,
        pct_change_since_crossover=snapshot.signals.signal_b.pct_change_since_crossover,
        signal_stage=snapshot.score.signal_stage,
        signals_json=snapshot.signals.model_dump_json(),
        score_total=snapshot.score.total_score,
        score_breakdown_json=json.dumps([c.model_dump() for c in snapshot.score.components]),
    )
    db.add(row)
    db.commit()
    db.refresh(row)
    return row


def build_indicator_config(settings: Settings | None = None) -> IndicatorConfig:
    cfg = settings or get_settings()
    return IndicatorConfig(
        pvt_ema_period=cfg.pvt_ema_period,
        rsi_period=cfg.rsi_period,
        ema_fast_period=cfg.ema_fast_period,
        ema_mid_period=cfg.ema_mid_period,
        ema_slow_period=cfg.ema_slow_period,
        avg_volume_period=cfg.avg_volume_period,
    )
