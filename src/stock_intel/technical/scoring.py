"""Configurable 0-100 Technical Signal Scoring Engine."""

from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel

from stock_intel.config import TechnicalWeights
from stock_intel.technical.signals import SignalsBundle

SignalStage = Literal[
    "breakout",
    "fresh_crossover",
    "confirmed_bullish",
    "early_accumulation",
    "recovery_candidate",
    "caution",
    "neutral",
]


class ScoreComponent(BaseModel):
    name: str
    raw_score_0_to_100: float
    weight_pct: float
    weighted_points: float
    rationale: str


class TechnicalScoreResult(BaseModel):
    total_score: float
    signal_stage: SignalStage
    is_early_signal: bool
    is_confirmed_signal: bool
    components: list[ScoreComponent]


def score_technical_setup(
    df: pd.DataFrame,
    signals: SignalsBundle,
    rs_info: dict[str, float | bool | None],
    weights: TechnicalWeights | None = None,
) -> TechnicalScoreResult:
    """
    Compute configurable 0-100 technical score.
    Explicit rules:
      - Does NOT reward oversold RSI blindly.
      - Distinguishes early signals from confirmed signals.
      - Penalizes false breakouts, failed retests, and distribution risk.
    """
    w = (weights or TechnicalWeights()).normalized()
    latest = df.iloc[-1]

    # 1. PVT Crossover & Momentum (default 25)
    pvt_raw = 0.0
    pvt_reasons: list[str] = []
    sig_b = signals.signal_b
    sig_a = signals.signal_a
    if sig_b.within_last_1_candle:
        pvt_raw = 100.0
        pvt_reasons.append("Fresh PVT bullish crossover on latest completed bar")
    elif sig_b.within_last_3_candles:
        pvt_raw = 90.0
        pvt_reasons.append(f"Fresh PVT crossover ({sig_b.candles_since_crossover} bars ago)")
    elif sig_b.within_last_5_candles:
        pvt_raw = 80.0
        pvt_reasons.append(f"Recent PVT crossover ({sig_b.candles_since_crossover} bars ago)")
    elif sig_b.is_pvt_currently_above_ema:
        pvt_rising = len(df) >= 2 and float(df["pvt"].iloc[-1]) > float(df["pvt"].iloc[-2])
        pvt_raw = 68.0 if pvt_rising else 52.0
        pvt_reasons.append("PVT remains above EMA 50" + (" and rising" if pvt_rising else ""))
    elif sig_a.triggered:
        pvt_raw = 48.0
        pvt_reasons.append("Early accumulation: PVT approaching EMA 50 from below")
    elif sig_a.distance_narrowing:
        pvt_raw = 28.0
        pvt_reasons.append("PVT below EMA 50 but narrowing")
    else:
        pvt_reasons.append("PVT below EMA 50 without convergence")

    # 2. Volume Confirmation (default 20)
    vol_raw = 0.0
    vol_reasons: list[str] = []
    sig_c = signals.signal_c
    sig_d = signals.signal_d
    rvol = float(latest["relative_volume"]) if pd.notna(latest["relative_volume"]) else 0.0

    if sig_d.interpretation == "caution_distribution_risk":
        vol_raw = 15.0
        vol_reasons.append("High volume on weak close suggests possible distribution")
    else:
        if sig_c.volume_confirms_uptrend:
            vol_raw += 50.0
            vol_reasons.append("Up-bar volume confirms trend")
        if sig_d.triggered and sig_d.interpretation == "likely_accumulation":
            vol_raw += 45.0 if sig_d.exceeds_2_0x_avg else 35.0
            vol_reasons.append("Bullish volume accumulation detected")
        elif sig_d.triggered and sig_d.interpretation == "ambiguous_high_volume_churn":
            vol_raw += 20.0
            vol_reasons.append("High-volume churn (awaiting directional follow-through)")
        elif rvol >= 1.5:
            vol_raw += 35.0
            vol_reasons.append(f"Strong relative volume ({rvol:.2f}x)")
        elif rvol >= 1.1:
            vol_raw += 20.0
            vol_reasons.append(f"Above-average volume ({rvol:.2f}x)")
        elif sig_a.volume_improving:
            vol_raw += 25.0
            vol_reasons.append("Volume balance improving during consolidation")
        else:
            vol_reasons.append(f"Muted volume ({rvol:.2f}x avg)")
    vol_raw = min(100.0, vol_raw)

    # 3. Price Trend & Moving Averages (default 20)
    trend_raw = 0.0
    trend_reasons: list[str] = []
    close = float(latest["close"])
    ema20 = float(latest["ema_20"]) if pd.notna(latest["ema_20"]) else None
    ema50 = float(latest["ema_50"]) if pd.notna(latest["ema_50"]) else None
    ema200 = float(latest["ema_200"]) if pd.notna(latest["ema_200"]) else None

    if ema20 is not None and close > ema20:
        trend_raw += 35.0
        trend_reasons.append("Price > EMA 20")
    if ema50 is not None and close > ema50:
        trend_raw += 30.0
        trend_reasons.append("Price > EMA 50")
    if ema200 is not None and close > ema200:
        trend_raw += 20.0
        trend_reasons.append("Price > EMA 200")
    if ema20 is not None and ema50 is not None and ema20 > ema50:
        trend_raw += 15.0
        trend_reasons.append("EMA 20 > EMA 50")
    if not trend_reasons:
        trend_reasons.append("Price below key moving averages")
    trend_raw = min(100.0, trend_raw)

    # 4. Breakout & Resistance Behaviour (default 15)
    sig_e = signals.signal_e
    if sig_e.false_breakout or sig_e.failed_retest:
        brk_raw = 10.0
        brk_reason = "False breakout / failed retest detected"
    elif sig_e.triggered:
        brk_raw = 100.0
        brk_reason = f"Confirmed breakout above {sig_e.resistance_level}"
    elif sig_e.price_broke_resistance:
        brk_raw = 60.0
        brk_reason = "Above resistance, partial confirmation"
    elif sig_e.resistance_level and close >= sig_e.resistance_level * 0.96:
        brk_raw = 45.0
        brk_reason = "Coiling near resistance"
    else:
        brk_raw = 20.0
        brk_reason = "No active breakout"

    # 5. Relative Strength vs Nifty 500 (default 10)
    rs_excess = rs_info.get("rs_excess_return_pct")
    rs_above = rs_info.get("rs_ratio_above_ema")
    if rs_excess is None:
        rs_raw = 0.0
        rs_reason = "Benchmark (Nifty 500) data unavailable"
    else:
        excess = float(rs_excess)
        if excess >= 10.0 and rs_above:
            rs_raw = 100.0
        elif excess >= 3.0 and rs_above:
            rs_raw = 80.0
        elif excess >= 0.0:
            rs_raw = 60.0
        elif excess >= -5.0:
            rs_raw = 35.0
        else:
            rs_raw = 15.0
        rs_reason = f"Excess return vs Nifty 500: {excess:+.2f}%"

    # 6. RSI & Momentum Confirmation (default 10)
    # Never reward oversold RSI automatically!
    rsi = float(latest["rsi_14"]) if pd.notna(latest["rsi_14"]) else None
    macd_hist = float(latest["macd_hist"]) if pd.notna(latest["macd_hist"]) else None
    rsi_raw = 0.0
    rsi_reasons: list[str] = []

    if rsi is not None:
        if 52.0 <= rsi <= 72.0:
            rsi_raw += 65.0
            rsi_reasons.append(f"Healthy bullish RSI ({rsi:.1f})")
        elif 45.0 <= rsi < 52.0:
            rsi_raw += 45.0
            rsi_reasons.append(f"Improving RSI ({rsi:.1f})")
        elif 72.0 < rsi <= 82.0:
            rsi_raw += 50.0
            rsi_reasons.append(f"Strong/extended RSI ({rsi:.1f})")
        elif rsi > 82.0:
            rsi_raw += 30.0
            rsi_reasons.append(f"Overextended RSI ({rsi:.1f})")
        elif 35.0 <= rsi < 45.0:
            rsi_raw += 20.0
            rsi_reasons.append(f"Weak RSI ({rsi:.1f})")
        else:
            rsi_raw += 10.0
            rsi_reasons.append(f"Oversold RSI ({rsi:.1f}) — not rewarded without trend confirmation")

    if macd_hist is not None and macd_hist > 0:
        rsi_raw += 35.0
        rsi_reasons.append("MACD histogram positive")
    elif macd_hist is not None and len(df) >= 2 and pd.notna(df["macd_hist"].iloc[-2]) and macd_hist > float(df["macd_hist"].iloc[-2]):
        rsi_raw += 15.0
        rsi_reasons.append("MACD histogram improving")
    rsi_raw = min(100.0, rsi_raw)

    components = [
        ScoreComponent(
            name="PVT Crossover & Momentum",
            raw_score_0_to_100=round(pvt_raw, 2),
            weight_pct=round(w.pvt_crossover, 2),
            weighted_points=round(pvt_raw * w.pvt_crossover / 100.0, 2),
            rationale="; ".join(pvt_reasons),
        ),
        ScoreComponent(
            name="Volume Confirmation",
            raw_score_0_to_100=round(vol_raw, 2),
            weight_pct=round(w.volume_confirmation, 2),
            weighted_points=round(vol_raw * w.volume_confirmation / 100.0, 2),
            rationale="; ".join(vol_reasons),
        ),
        ScoreComponent(
            name="Price Trend & Moving Averages",
            raw_score_0_to_100=round(trend_raw, 2),
            weight_pct=round(w.price_trend, 2),
            weighted_points=round(trend_raw * w.price_trend / 100.0, 2),
            rationale="; ".join(trend_reasons),
        ),
        ScoreComponent(
            name="Breakout & Resistance",
            raw_score_0_to_100=round(brk_raw, 2),
            weight_pct=round(w.breakout_behaviour, 2),
            weighted_points=round(brk_raw * w.breakout_behaviour / 100.0, 2),
            rationale=brk_reason,
        ),
        ScoreComponent(
            name="Relative Strength (Nifty 500)",
            raw_score_0_to_100=round(rs_raw, 2),
            weight_pct=round(w.relative_strength, 2),
            weighted_points=round(rs_raw * w.relative_strength / 100.0, 2),
            rationale=rs_reason,
        ),
        ScoreComponent(
            name="RSI & Momentum Confirmation",
            raw_score_0_to_100=round(rsi_raw, 2),
            weight_pct=round(w.rsi_momentum, 2),
            weighted_points=round(rsi_raw * w.rsi_momentum / 100.0, 2),
            rationale="; ".join(rsi_reasons) if rsi_reasons else "Insufficient bars",
        ),
    ]

    total_score = round(sum(c.weighted_points for c in components), 2)

    # Determine Signal Stage (early vs confirmed vs recovery vs caution)
    if (
        sig_e.false_breakout
        or sig_e.failed_retest
        or sig_d.interpretation == "caution_distribution_risk"
        or sig_b.bearish_crossover_recent
    ):
        stage: SignalStage = "caution"
    elif sig_e.triggered:
        stage = "breakout"
    elif sig_b.triggered:
        stage = "fresh_crossover"
    elif sig_c.triggered:
        stage = "confirmed_bullish"
    elif sig_a.triggered:
        stage = "early_accumulation"
    elif signals.signal_f.triggered:
        stage = "recovery_candidate"
    else:
        stage = "neutral"

    is_early = stage in {"early_accumulation", "recovery_candidate"}
    is_confirmed = stage in {"breakout", "fresh_crossover", "confirmed_bullish"}

    return TechnicalScoreResult(
        total_score=total_score,
        signal_stage=stage,
        is_early_signal=is_early,
        is_confirmed_signal=is_confirmed,
        components=components,
    )
