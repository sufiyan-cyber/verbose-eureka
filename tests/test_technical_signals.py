"""Phase 2 tests: Deterministic OHLCV verification for PVT/EMA50 crossover dates & Signals A-E."""

from datetime import datetime, timedelta

import pandas as pd
import pytest
from sqlalchemy.orm import Session

from stock_intel.market_data.candles import IST
from stock_intel.technical.engine import analyze_ohlcv, record_deduplicated_alerts
from stock_intel.technical.indicators import IndicatorConfig, enrich_with_indicators


def _make_ohlcv_df(
    closes: list[float],
    volumes: list[float],
    *,
    start_dt: datetime | None = None,
    step_hours: int = 24,
    opens: list[float] | None = None,
    highs: list[float] | None = None,
    lows: list[float] | None = None,
    completed: list[bool] | None = None,
) -> pd.DataFrame:
    base = start_dt or datetime(2026, 6, 1, 9, 15, tzinfo=IST)
    n = len(closes)
    timestamps = [base + timedelta(hours=step_hours * i) for i in range(n)]
    open_vals = opens or [closes[max(0, i - 1)] for i in range(n)]
    high_vals = highs or [max(open_vals[i], closes[i]) * 1.005 for i in range(n)]
    low_vals = lows or [min(open_vals[i], closes[i]) * 0.995 for i in range(n)]
    comp_vals = completed or [True] * n
    return pd.DataFrame(
        {
            "timestamp": timestamps,
            "open": open_vals,
            "high": high_vals,
            "low": low_vals,
            "close": closes,
            "volume": volumes,
            "oi": [0.0] * n,
            "is_completed": comp_vals,
        }
    )


def test_exact_pvt_ema50_crossover_date_recency_and_pct_change(db_session: Session) -> None:
    """
    Construct an 85-bar series:
      - Bars 0..79: gentle decline so PVT stays strictly below EMA(PVT, 50)
      - Bar 80: sharp high-volume advance causes PVT to cross ABOVE EMA(PVT, 50)
      - Bars 81..82: continued hold above EMA 50
    Verify exact crossover timestamp = bar 80, candles_since_crossover = 2 (within last 3 & 5),
    and exact % price change from bar 80 to bar 82.
    """
    closes: list[float] = []
    volumes: list[float] = []

    # 80 bars of steady downtrend
    price = 200.0
    for i in range(80):
        price = round(price * 0.996, 4)
        closes.append(price)
        volumes.append(100_000.0)

    # Bar 80 (2026-08-20): decisive surge -> PVT jumps well above EMA 50
    cross_price = round(price * 1.06, 4)
    closes.append(cross_price)
    volumes.append(600_000.0)

    # Bars 81, 82: hold & drift higher
    closes.append(round(cross_price * 1.02, 4))
    volumes.append(220_000.0)
    closes.append(round(cross_price * 1.04, 4))
    volumes.append(250_000.0)

    # Also append an INCOMPLETE bar 83 that drops sharply — must be ignored by default!
    closes.append(round(cross_price * 0.85, 4))
    volumes.append(900_000.0)
    completed = [True] * 83 + [False]

    df = _make_ohlcv_df(closes, volumes, completed=completed)
    snapshot, enriched = analyze_ohlcv(
        symbol="TESTSTOCK",
        exchange="NSE",
        timeframe="1d",
        candles_df=df,
        only_completed=True,
    )

    # Verify incomplete bar 83 was excluded
    assert snapshot.completed_candle_count == 83
    expected_cross_ts = df.iloc[80]["timestamp"].to_pydatetime()

    # Double-check independently on enriched DataFrame
    assert enriched.iloc[79]["pvt"] <= enriched.iloc[79]["ema_pvt"]
    assert enriched.iloc[80]["pvt"] > enriched.iloc[80]["ema_pvt"]

    sig_b = snapshot.signals.signal_b
    assert sig_b.triggered is True
    assert sig_b.is_pvt_currently_above_ema is True
    assert sig_b.crossover_timestamp == expected_cross_ts
    assert sig_b.candles_since_crossover == 2
    assert sig_b.within_last_1_candle is False
    assert sig_b.within_last_3_candles is True
    assert sig_b.within_last_5_candles is True

    expected_pct = ((closes[82] - closes[80]) / closes[80]) * 100.0
    assert sig_b.pct_change_since_crossover == pytest.approx(expected_pct, abs=0.02)

    # Alert deduplication: first call emits alert, second call on same candle emits nothing
    emitted_1 = record_deduplicated_alerts(db_session, scan_run_id=1, snapshot=snapshot)
    assert "bullish_pvt_crossover" in emitted_1
    emitted_2 = record_deduplicated_alerts(db_session, scan_run_id=2, snapshot=snapshot)
    assert emitted_2 == []


def test_signal_a_early_accumulation() -> None:
    # 60 bars downtrend, then 10 bars tight consolidation with rising volume on green bars & narrowing PVT gap
    closes = [200.0 - i * 0.8 for i in range(60)]
    volumes = [150_000.0] * 60
    opens = [c + 0.4 for c in closes]

    # Prior 5 bars (60..64): mild stabilization, red bars still present
    c_mid = closes[-1]
    for i in range(5):
        if i % 2 == 0:
            closes.append(c_mid - 0.3)
            opens.append(c_mid)
            volumes.append(120_000.0)
        else:
            closes.append(c_mid + 0.4)
            opens.append(c_mid)
            volumes.append(130_000.0)

    # Last 5 bars (65..69): tight consolidation, rising closes on stronger volume, weak/no selling
    last_closes = [c_mid + 0.3, c_mid + 0.5, c_mid + 0.4, c_mid + 0.7, c_mid + 0.9]
    last_opens = [c_mid + 0.1, c_mid + 0.2, c_mid + 0.42, c_mid + 0.4, c_mid + 0.6]
    last_vols = [180_000.0, 210_000.0, 70_000.0, 240_000.0, 260_000.0]

    closes.extend(last_closes)
    opens.extend(last_opens)
    volumes.extend(last_vols)

    highs = [max(o, c) + 0.3 for o, c in zip(opens, closes)]
    lows = [min(o, c) - 0.3 for o, c in zip(opens, closes)]

    df = _make_ohlcv_df(closes, volumes, opens=opens, highs=highs, lows=lows)
    snap, _ = analyze_ohlcv(symbol="EARLYCO", exchange="NSE", timeframe="1d", candles_df=df)

    sig_a = snap.signals.signal_a
    assert sig_a.pvt_below_ema is True
    assert sig_a.distance_narrowing is True
    assert sig_a.price_consolidating is True
    assert sig_a.volume_improving is True
    assert sig_a.selling_pressure_weakening is True
    assert sig_a.triggered is True
    assert snap.score.signal_stage == "early_accumulation"
    assert snap.score.is_early_signal is True
    assert snap.score.is_confirmed_signal is False


def test_signal_d_volume_accumulation_vs_distribution_caution() -> None:
    # 60 flat-to-up bars so EMA 50 is warmed up, then high volume (2.2x) with small +0.6% move
    closes = [100.0 + i * 0.1 for i in range(60)]
    volumes = [100_000.0] * 60
    opens = [c - 0.05 for c in closes]
    highs = [c + 0.5 for c in closes]
    lows = [c - 0.5 for c in closes]

    # Case 1: Strong close near high -> likely_accumulation
    closes.append(closes[-1] * 1.006)
    opens.append(closes[-2])
    highs.append(closes[-1] + 0.05)
    lows.append(closes[-2] - 0.8)
    volumes.append(220_000.0)

    df_acc = _make_ohlcv_df(closes, volumes, opens=opens, highs=highs, lows=lows)
    snap_acc, _ = analyze_ohlcv(symbol="ACCUM", exchange="NSE", timeframe="1d", candles_df=df_acc)
    assert snap_acc.signals.signal_d.exceeds_1_5x_avg is True
    assert snap_acc.signals.signal_d.exceeds_2_0x_avg is True
    assert snap_acc.signals.signal_d.triggered is True
    assert snap_acc.signals.signal_d.interpretation == "likely_accumulation"

    # Case 2: High volume (2.2x) with small -0.3% drop and weak close near low -> caution_distribution_risk
    closes_dist = closes[:-1] + [closes[-2] * 0.997]
    opens_dist = opens[:-1] + [closes[-2] + 0.5]
    highs_dist = highs[:-1] + [closes[-2] + 1.5]
    lows_dist = lows[:-1] + [closes_dist[-1] - 0.05]
    df_dist = _make_ohlcv_df(closes_dist, volumes, opens=opens_dist, highs=highs_dist, lows=lows_dist)
    snap_dist, _ = analyze_ohlcv(symbol="DIST", exchange="NSE", timeframe="1d", candles_df=df_dist)
    assert snap_dist.signals.signal_d.exceeds_2_0x_avg is True
    assert snap_dist.signals.signal_d.triggered is False
    assert snap_dist.signals.signal_d.interpretation == "caution_distribution_risk"
    assert snap_dist.score.signal_stage == "caution"


def test_signal_e_confirmed_breakout_and_false_breakout() -> None:
    # 60 bars base around 100..110 (resistance at 112.0), then confirmed breakout above 112 on 2x vol
    closes = [100.0 + (i % 5) * 2.0 for i in range(60)]
    volumes = [100_000.0] * 60
    highs = [111.5 if i >= 40 else c + 1.0 for i, c in enumerate(closes)]
    lows = [c - 1.0 for c in closes]

    # Confirmed breakout bar
    closes_brk = closes + [114.0]
    highs_brk = highs + [114.5]
    lows_brk = lows + [109.5]
    volumes_brk = volumes + [250_000.0]

    df_brk = _make_ohlcv_df(closes_brk, volumes_brk, highs=highs_brk, lows=lows_brk)
    snap_brk, _ = analyze_ohlcv(symbol="BRK", exchange="NSE", timeframe="1d", candles_df=df_brk)
    assert snap_brk.signals.signal_e.triggered is True
    assert snap_brk.signals.signal_e.false_breakout is False
    assert snap_brk.score.signal_stage == "breakout"

    # False breakout: bar 60 spikes high to 114.0, closes at 112.2, then bar 61 falls back to 108.0
    closes_fb = closes + [112.2, 108.0]
    highs_fb = highs + [114.0, 111.0]
    lows_fb = lows + [109.0, 107.5]
    volumes_fb = volumes + [200_000.0, 180_000.0]
    df_fb = _make_ohlcv_df(closes_fb, volumes_fb, highs=highs_fb, lows=lows_fb)
    snap_fb, _ = analyze_ohlcv(symbol="FALSEBRK", exchange="NSE", timeframe="1d", candles_df=df_fb)
    assert snap_fb.signals.signal_e.triggered is False
    assert snap_fb.signals.signal_e.false_breakout is True
    assert snap_fb.score.signal_stage == "caution"


def test_oversold_rsi_in_downtrend_does_not_rank_high() -> None:
    # Steep downtrend -> RSI < 30, price below EMAs, PVT below EMA_PVT -> score must remain low!
    closes = [200.0 * (0.985 ** i) for i in range(80)]
    volumes = [120_000.0] * 80
    df = _make_ohlcv_df(closes, volumes)
    snap, _ = analyze_ohlcv(symbol="FALLING", exchange="NSE", timeframe="1d", candles_df=df)

    assert snap.rsi_14 is not None and snap.rsi_14 < 30.0
    assert snap.score.total_score < 25.0
    assert snap.score.is_confirmed_signal is False


def test_signal_c_confirmed_bullish_trend_and_4h_crossover_date() -> None:
    """Verify Signal C (Confirmed Bullish Trend) and exact 4H IST crossover timestamp."""
    # Build 65 4H NSE session bars (09:15 and 13:15 IST per trading day)
    timestamps: list[datetime] = []
    day = datetime(2026, 9, 1, 9, 15, tzinfo=IST)
    while len(timestamps) < 65:
        if day.weekday() < 5:
            timestamps.append(day.replace(hour=9, minute=15))
            if len(timestamps) < 65:
                timestamps.append(day.replace(hour=13, minute=15))
        day += timedelta(days=1)

    # First 58 bars gentle decline -> PVT < EMA_PVT
    closes = [150.0 * (0.997 ** i) for i in range(58)]
    volumes = [100_000.0] * 58

    # Bar 58..64: strong bullish expansion -> PVT crosses above EMA 50 at bar 59, then price > EMA20 & EMA50
    c = closes[-1]
    for idx in range(7):
        c = round(c * 1.018, 4)
        closes.append(c)
        volumes.append(320_000.0 if idx >= 1 else 150_000.0)

    df = pd.DataFrame(
        {
            "timestamp": timestamps,
            "open": [closes[max(0, i - 1)] for i in range(65)],
            "high": [v * 1.005 for v in closes],
            "low": [v * 0.995 for v in closes],
            "close": closes,
            "volume": volumes,
            "oi": [0.0] * 65,
            "is_completed": [True] * 65,
        }
    )

    snap, enriched = analyze_ohlcv(symbol="SWING4H", exchange="NSE", timeframe="4h", candles_df=df)

    # Verify exact crossover index in enriched DataFrame matches Signal B crossover_timestamp
    cross_idx = next(
        i for i in range(50, len(enriched))
        if enriched.iloc[i]["pvt"] > enriched.iloc[i]["ema_pvt"]
        and enriched.iloc[i - 1]["pvt"] <= enriched.iloc[i - 1]["ema_pvt"]
    )
    assert snap.signals.signal_b.crossover_timestamp == timestamps[cross_idx]
    assert snap.signals.signal_c.triggered is True
    assert snap.signals.signal_c.pvt_above_ema is True
    assert snap.signals.signal_c.price_above_ema20 is True
    assert snap.signals.signal_c.price_above_ema50 is True
    assert snap.signals.signal_c.volume_confirms_uptrend is True
    assert snap.score.is_confirmed_signal is True


def test_signal_e_failed_retest() -> None:
    # 60 bars base with earlier resistance 110.0, then 3 closes above 110, pullback to 110.5, then breakdown to 108.5
    closes = [100.0 + (i % 5) * 2.0 for i in range(60)]
    highs = [110.0 if i >= 35 else c + 1.0 for i, c in enumerate(closes)]
    lows = [c - 1.0 for c in closes]
    volumes = [100_000.0] * 60

    # Breakout & retest failure over 6 bars: 3 closes > 110, touch 110.5, then drop to 108.5
    closes.extend([111.5, 112.5, 112.0, 111.2, 110.8, 108.5])
    highs.extend([112.0, 113.0, 112.5, 111.8, 111.4, 110.6])
    lows.extend([109.8, 111.0, 111.0, 110.3, 110.1, 108.0])
    volumes.extend([220_000.0, 190_000.0, 150_000.0, 110_000.0, 120_000.0, 210_000.0])

    df = _make_ohlcv_df(closes, volumes, highs=highs, lows=lows)
    snap, _ = analyze_ohlcv(symbol="FAILRETEST", exchange="NSE", timeframe="1d", candles_df=df)

    assert snap.signals.signal_e.triggered is False
    assert snap.signals.signal_e.failed_retest is True
    assert snap.score.signal_stage == "caution"

