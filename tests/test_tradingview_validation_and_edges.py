"""Part 2 & Part 3 tests: TradingView CSV validator, bullish/bearish/none/multiple crossovers, missing/zero-vol/insufficient bars, Signal F."""

from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from stock_intel.market_data.candles import IST
from stock_intel.technical.engine import analyze_ohlcv
from stock_intel.technical.indicators import compute_pvt, compute_tv_ema
from stock_intel.technical.tv_validator import parse_tradingview_ohlcv_csv, validate_tradingview_df


def _build_df(closes: list[float], volumes: list[float], completed: list[bool] | None = None) -> pd.DataFrame:
    base = datetime(2026, 3, 2, 9, 15, tzinfo=IST)
    n = len(closes)
    return pd.DataFrame(
        {
            "timestamp": [base + timedelta(hours=4 * i) for i in range(n)],
            "open": [closes[max(0, i - 1)] for i in range(n)],
            "high": [c * 1.005 for c in closes],
            "low": [c * 0.995 for c in closes],
            "close": closes,
            "volume": volumes,
            "oi": [0.0] * n,
            "is_completed": completed or [True] * n,
        }
    )


def test_tradingview_csv_validator_and_scalar_parity() -> None:
    # Build 65-bar TradingView-format CSV (Unix epoch seconds + ISO timestamps) with Force Motors style 4H candles
    base_ts = int(datetime(2026, 5, 1, 9, 15, tzinfo=IST).timestamp())
    lines = ["time,open,high,low,close,Volume"]
    price = 1000.0
    for i in range(65):
        if i < 55:
            price = round(price * 0.997, 2)
            vol = 20_000
        else:
            price = round(price * 1.025, 2)
            vol = 90_000
        lines.append(f"{base_ts + i * 14400},{price * 0.995:.2f},{price * 1.01:.2f},{price * 0.99:.2f},{price:.2f},{vol}")

    df = parse_tradingview_ohlcv_csv("\n".join(lines).encode("utf-8"))
    res = validate_tradingview_df(df, symbol="FORCEMOT", timeframe="4h", ema_period=50)

    assert res.total_candles == 65
    assert res.parity_verified is True
    assert res.reference_max_pvt_diff < 1e-9
    assert res.reference_max_ema_diff < 1e-9
    assert len(res.bullish_crossovers) >= 1
    assert "timestamp,open,high,low,close,volume,pvt,ema_pvt_50,pvt_minus_ema,crossover_event" in res.csv_export


def test_bearish_crossover_and_multiple_crossovers() -> None:
    # Wave pattern generating multiple bullish and bearish PVT/EMA50 crossovers
    closes = [100.0 * (0.996 ** i) for i in range(55)]
    vols = [100_000.0] * 55

    # Wave 1 up (bullish cross)
    c = closes[-1]
    for _ in range(6):
        c *= 1.03
        closes.append(c)
        vols.append(400_000.0)
    # Wave 2 down (bearish cross)
    for _ in range(10):
        c *= 0.97
        closes.append(c)
        vols.append(450_000.0)
    # Wave 3 up (2nd bullish cross)
    for _ in range(8):
        c *= 1.035
        closes.append(c)
        vols.append(500_000.0)
    # Wave 4 sharp drop (2nd bearish cross within last 5 bars)
    for _ in range(5):
        c *= 0.95
        closes.append(c)
        vols.append(700_000.0)

    df = _build_df(closes, vols)
    snap, _ = analyze_ohlcv(symbol="MULTI", exchange="NSE", timeframe="4h", candles_df=df)

    sig_b = snap.signals.signal_b
    assert len(sig_b.historical_crossovers) >= 2
    assert len(sig_b.bearish_crossovers) >= 2
    assert sig_b.latest_crossover_direction == "bearish"
    assert sig_b.bearish_crossover_recent is True
    assert snap.score.signal_stage == "caution"


def test_no_crossover_and_insufficient_history() -> None:
    # Continuous downtrend -> PVT monotonically falling, never crosses above EMA 50
    closes = [200.0 * (0.995 ** i) for i in range(70)]
    vols = [100_000.0] * 70
    snap_none, _ = analyze_ohlcv(symbol="NOCROSS", exchange="NSE", timeframe="1d", candles_df=_build_df(closes, vols))
    assert snap_none.signals.signal_b.historical_crossovers == []
    assert snap_none.signals.signal_b.triggered is False

    # Insufficient data (< 50 bars): EMA 50 is all NaN, handles gracefully without crashing
    short_df = _build_df(closes[:25], vols[:25])
    snap_short, _ = analyze_ohlcv(symbol="SHORT", exchange="NSE", timeframe="1d", candles_df=short_df)
    assert snap_short.ema_pvt is None
    assert snap_short.signals.signal_b.triggered is False


def test_zero_volume_and_missing_nan_candles_and_incomplete_bar() -> None:
    closes = [100.0, 102.0, np.nan, 104.0, 106.0]
    vols = [1000.0, 0.0, 500.0, 2000.0, 0.0]
    pvt = compute_pvt(pd.Series(closes), pd.Series(vols))

    # Zero volume at index 1 keeps PVT unchanged (0.0); NaN close at index 2 & 3 keeps PVT safe; zero volume at 4 keeps unchanged
    assert pvt.iloc[1] == pytest.approx(0.0)
    assert np.isfinite(pvt.iloc[2])
    assert pvt.iloc[4] == pytest.approx(pvt.iloc[3])

    # Incomplete latest bar must not trigger a premature crossover
    c_series = [100.0 * (0.996 ** i) for i in range(60)] + [140.0]
    v_series = [100_000.0] * 60 + [2_000_000.0]
    comp = [True] * 60 + [False]
    snap, _ = analyze_ohlcv(
        symbol="INCOMP",
        exchange="NSE",
        timeframe="4h",
        candles_df=_build_df(c_series, v_series, completed=comp),
        only_completed=True,
    )
    assert snap.completed_candle_count == 60
    assert snap.signals.signal_b.triggered is False


def test_signal_f_recovery_candidate() -> None:
    # Stock drops 35% from 200 to 130, then stabilizes & outperforms flat Nifty 500 with rising PVT/RSI
    closes = [200.0 - i * 1.4 for i in range(50)] + [130.0 + i * 0.4 for i in range(20)]
    vols = [100_000.0] * 50 + [180_000.0] * 20
    stock_df = _build_df(closes, vols)
    bench_df = _build_df([1000.0] * 70, [1_000_000.0] * 70)

    snap, _ = analyze_ohlcv(
        symbol="RECOVER",
        exchange="NSE",
        timeframe="1d",
        candles_df=stock_df,
        benchmark_df=bench_df,
    )
    sig_f = snap.signals.signal_f
    assert sig_f.substantially_below_52w_high is True
    assert sig_f.downtrend_stabilizing is True
    assert sig_f.improving_relative_strength is True
    assert sig_f.improving_momentum is True
    assert sig_f.triggered is True
