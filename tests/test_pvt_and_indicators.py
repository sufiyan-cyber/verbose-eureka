"""Phase 2 tests: Exact PVT, TradingView SMA-seeded EMA, RSI 14, MACD, 52W, and RS."""

from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from stock_intel.market_data.candles import IST
from stock_intel.technical.indicators import (
    compute_52w_distances,
    compute_macd,
    compute_pvt,
    compute_relative_strength_vs_benchmark,
    compute_rsi,
    compute_tv_ema,
)


def test_pvt_exact_hand_calculation() -> None:
    close = pd.Series([100.0, 105.0, 102.9, 108.045])
    volume = pd.Series([1000.0, 2000.0, 1500.0, 3000.0])

    pvt = compute_pvt(close, volume)

    # t=0 -> 0.0
    # t=1 -> 0 + ((105 - 100) / 100) * 2000 = 0.05 * 2000 = 100.0
    # t=2 -> 100 + ((102.9 - 105) / 105) * 1500 = 100 + (-0.02) * 1500 = 70.0
    # t=3 -> 70 + ((108.045 - 102.9) / 102.9) * 3000 = 70 + 0.05 * 3000 = 220.0
    assert pvt.iloc[0] == pytest.approx(0.0, abs=1e-9)
    assert pvt.iloc[1] == pytest.approx(100.0, abs=1e-9)
    assert pvt.iloc[2] == pytest.approx(70.0, abs=1e-9)
    assert pvt.iloc[3] == pytest.approx(220.0, abs=1e-9)


def test_tv_ema_matches_sma_seeded_tradingview_convention() -> None:
    series = pd.Series(list(range(1, 56)), dtype=float)
    ema50 = compute_tv_ema(series, 50)

    # First 49 bars must be NaN
    assert ema50.iloc[:49].isna().all()
    # 50th bar (index 49) must be exact SMA of 1..50 = 25.5
    assert ema50.iloc[49] == pytest.approx(25.5, abs=1e-9)

    # 51st bar (index 50): value=51, alpha=2/51
    alpha = 2.0 / 51.0
    expected_50 = alpha * 51.0 + (1.0 - alpha) * 25.5
    assert ema50.iloc[50] == pytest.approx(expected_50, abs=1e-9)


def test_rsi_14_and_macd_and_52w_and_rs() -> None:
    # Monotonic uptrend with minor noise produces RSI > 70 and positive MACD
    start = datetime(2026, 1, 1, 9, 15, tzinfo=IST)
    dates = [start + timedelta(days=i) for i in range(80)]
    close_vals = [100.0 + i * 1.2 + (0.5 if i % 2 == 0 else -0.2) for i in range(80)]
    df = pd.DataFrame(
        {
            "timestamp": dates,
            "open": [c - 0.5 for c in close_vals],
            "high": [c + 1.0 for c in close_vals],
            "low": [c - 1.0 for c in close_vals],
            "close": close_vals,
            "volume": [10000.0] * 80,
            "is_completed": [True] * 80,
        }
    )

    rsi = compute_rsi(df["close"], 14)
    assert rsi.iloc[:14].isna().all()
    assert 70.0 < rsi.iloc[-1] <= 100.0

    macd, sig, hist = compute_macd(df["close"])
    assert np.isfinite(macd.iloc[-1])
    assert np.isfinite(sig.iloc[-1])
    assert macd.iloc[-1] > 0

    h52, l52, d_high, d_low = compute_52w_distances(df)
    assert h52 == pytest.approx(df["high"].max())
    assert l52 == pytest.approx(df["low"].min())
    assert d_high is not None and d_high <= 0.0
    assert d_low is not None and d_low > 0.0

    # Benchmark moving slower -> positive excess return
    bench_df = df.copy()
    bench_df["close"] = [100.0 + i * 0.3 for i in range(80)]
    rs = compute_relative_strength_vs_benchmark(df, bench_df, lookback_bars=50)
    assert rs["rs_excess_return_pct"] is not None
    assert rs["rs_excess_return_pct"] > 0
    assert rs["rs_ratio_above_ema"] is True
