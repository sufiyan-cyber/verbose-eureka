"""TradingView-faithful technical indicators implemented with Pandas and NumPy."""

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class IndicatorConfig:
    pvt_ema_period: int = 50
    rsi_period: int = 14
    ema_fast_period: int = 20
    ema_mid_period: int = 50
    ema_slow_period: int = 200
    avg_volume_period: int = 20
    macd_fast: int = 12
    macd_slow: int = 26
    macd_signal: int = 9


def compute_pvt(close: pd.Series, volume: pd.Series) -> pd.Series:
    """
    Price Volume Trend matching TradingView's ta.pvt:
      PVT(0) = 0.0
      PVT(t) = PVT(t-1) + ((Close(t) - Close(t-1)) / Close(t-1)) * Volume(t)
    """
    c = close.astype(float).to_numpy()
    v = volume.astype(float).fillna(0.0).to_numpy()
    n = len(c)
    pvt = np.zeros(n, dtype=float)
    if n == 0:
        return pd.Series(pvt, index=close.index, name="pvt")

    pvt[0] = 0.0
    for i in range(1, n):
        prev_c = c[i - 1]
        if prev_c != 0.0 and np.isfinite(prev_c) and np.isfinite(c[i]) and np.isfinite(v[i]):
            pvt[i] = pvt[i - 1] + ((c[i] - prev_c) / prev_c) * v[i]
        else:
            pvt[i] = pvt[i - 1]

    return pd.Series(pvt, index=close.index, name="pvt")


def compute_tv_ema(series: pd.Series, period: int) -> pd.Series:
    """
    Exponential Moving Average matching TradingView Pine Script `ta.ema`:
      - Skips leading NaNs.
      - First `period - 1` valid values are NaN.
      - `period`-th valid value is initialized as SMA of the first `period` valid values.
      - Subsequent values: ema[i] = alpha * x[i] + (1 - alpha) * ema[i-1], alpha = 2 / (period + 1).
    """
    if period <= 0:
        raise ValueError("EMA period must be positive.")

    vals = series.astype(float).to_numpy()
    n = len(vals)
    out = np.full(n, np.nan, dtype=float)
    if n < period:
        return pd.Series(out, index=series.index)

    # Locate contiguous valid values starting from first non-NaN
    valid_indices = np.where(np.isfinite(vals))[0]
    if len(valid_indices) < period:
        return pd.Series(out, index=series.index)

    seed_slice = valid_indices[:period]
    seed_idx = seed_slice[-1]
    out[seed_idx] = float(np.mean(vals[seed_slice]))

    alpha = 2.0 / (period + 1.0)
    one_minus_alpha = 1.0 - alpha
    prev_ema = out[seed_idx]

    for i in range(seed_idx + 1, n):
        x = vals[i]
        if np.isfinite(x):
            prev_ema = alpha * x + one_minus_alpha * prev_ema
        out[i] = prev_ema

    return pd.Series(out, index=series.index)


def compute_tv_rma(series: pd.Series, period: int) -> pd.Series:
    """
    Wilder's Moving Average matching TradingView Pine Script `ta.rma`:
      - Initialized as SMA of first `period` valid values.
      - Subsequent values use alpha = 1 / period.
    """
    if period <= 0:
        raise ValueError("RMA period must be positive.")

    vals = series.astype(float).to_numpy()
    n = len(vals)
    out = np.full(n, np.nan, dtype=float)
    valid_indices = np.where(np.isfinite(vals))[0]
    if len(valid_indices) < period:
        return pd.Series(out, index=series.index)

    seed_slice = valid_indices[:period]
    seed_idx = seed_slice[-1]
    out[seed_idx] = float(np.mean(vals[seed_slice]))

    alpha = 1.0 / period
    one_minus_alpha = 1.0 - alpha
    prev = out[seed_idx]

    for i in range(seed_idx + 1, n):
        x = vals[i]
        if np.isfinite(x):
            prev = alpha * x + one_minus_alpha * prev
        out[i] = prev

    return pd.Series(out, index=series.index)


def compute_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """Relative Strength Index matching TradingView `ta.rsi(close, 14)`."""
    delta = close.astype(float).diff()
    gains = delta.clip(lower=0.0)
    losses = (-delta).clip(lower=0.0)

    avg_gain = compute_tv_rma(gains, period)
    avg_loss = compute_tv_rma(losses, period)

    rsi = np.full(len(close), np.nan, dtype=float)
    g_arr = avg_gain.to_numpy()
    l_arr = avg_loss.to_numpy()

    for i in range(len(close)):
        g = g_arr[i]
        l = l_arr[i]
        if not (np.isfinite(g) and np.isfinite(l)):
            continue
        if l == 0.0:
            rsi[i] = 100.0 if g > 0.0 else 50.0
        else:
            rs = g / l
            rsi[i] = 100.0 - (100.0 / (1.0 + rs))

    return pd.Series(rsi, index=close.index, name=f"rsi_{period}")


def compute_macd(
    close: pd.Series,
    fast: int = 12,
    slow: int = 26,
    signal: int = 9,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    ema_fast = compute_tv_ema(close, fast)
    ema_slow = compute_tv_ema(close, slow)
    macd_line = ema_fast - ema_slow
    signal_line = compute_tv_ema(macd_line, signal)
    histogram = macd_line - signal_line
    return macd_line, signal_line, histogram


def compute_52w_distances(df: pd.DataFrame) -> tuple[float | None, float | None, float | None, float | None]:
    """Compute 52-week high/low and % distances using trailing 365 calendar days."""
    if df.empty or "timestamp" not in df.columns:
        return None, None, None, None

    ts = pd.to_datetime(df["timestamp"])
    latest_ts = ts.iloc[-1]
    cutoff = latest_ts - pd.Timedelta(days=365)
    window = df[ts >= cutoff]
    if window.empty:
        window = df

    high_52w = float(window["high"].max())
    low_52w = float(window["low"].min())
    latest_close = float(df["close"].iloc[-1])

    dist_high = ((latest_close - high_52w) / high_52w) * 100.0 if high_52w > 0 else None
    dist_low = ((latest_close - low_52w) / low_52w) * 100.0 if low_52w > 0 else None
    return high_52w, low_52w, dist_high, dist_low


def compute_relative_strength_vs_benchmark(
    stock_df: pd.DataFrame,
    benchmark_df: pd.DataFrame | None,
    lookback_bars: int = 50,
) -> dict[str, float | bool | None]:
    """
    Compute Relative Strength against Nifty 500.
    Returns excess return (%) over `lookback_bars` (or available overlap >= 10)
    and whether the stock/benchmark RS ratio is above its 50-bar EMA.
    """
    empty_res: dict[str, float | bool | None] = {
        "rs_excess_return_pct": None,
        "rs_recent_excess_15bar_pct": None,
        "rs_ratio": None,
        "rs_ratio_above_ema": None,
        "rs_ratio_improving": None,
    }
    if benchmark_df is None or benchmark_df.empty or stock_df.empty:
        return empty_res

    s = stock_df[["timestamp", "close"]].copy()
    b = benchmark_df[["timestamp", "close"]].copy()
    s["ts_norm"] = pd.to_datetime(s["timestamp"]).dt.tz_localize(None)
    b["ts_norm"] = pd.to_datetime(b["timestamp"]).dt.tz_localize(None)

    merged = pd.merge(
        s[["ts_norm", "close"]].rename(columns={"close": "s_close"}),
        b[["ts_norm", "close"]].rename(columns={"close": "b_close"}),
        on="ts_norm",
        how="inner",
    ).sort_values("ts_norm")

    # Fallback to date-level alignment if timestamps differ slightly across feeds
    if len(merged) < 10:
        s["d_norm"] = s["ts_norm"].dt.date
        b["d_norm"] = b["ts_norm"].dt.date
        s_daily = s.groupby("d_norm", as_index=False)["close"].last()
        b_daily = b.groupby("d_norm", as_index=False)["close"].last()
        merged = pd.merge(
            s_daily.rename(columns={"close": "s_close"}),
            b_daily.rename(columns={"close": "b_close"}),
            on="d_norm",
            how="inner",
        ).sort_values("d_norm")

    if len(merged) < 10:
        return empty_res

    merged = merged[(merged["s_close"] > 0) & (merged["b_close"] > 0)].reset_index(drop=True)
    if len(merged) < 10:
        return empty_res

    rs_ratio_series = merged["s_close"] / merged["b_close"]
    ema_period = min(50, len(rs_ratio_series))
    rs_ema = compute_tv_ema(rs_ratio_series, ema_period)

    eff_lookback = min(lookback_bars, len(merged) - 1)
    s_ret = (merged["s_close"].iloc[-1] / merged["s_close"].iloc[-1 - eff_lookback]) - 1.0
    b_ret = (merged["b_close"].iloc[-1] / merged["b_close"].iloc[-1 - eff_lookback]) - 1.0
    excess_pct = (s_ret - b_ret) * 100.0

    short_lb = min(15, len(merged) - 1)
    s_short = (merged["s_close"].iloc[-1] / merged["s_close"].iloc[-1 - short_lb]) - 1.0
    b_short = (merged["b_close"].iloc[-1] / merged["b_close"].iloc[-1 - short_lb]) - 1.0
    recent_excess_pct = (s_short - b_short) * 100.0

    latest_ratio = float(rs_ratio_series.iloc[-1])
    prev_ratio = float(rs_ratio_series.iloc[-1 - min(10, len(rs_ratio_series) - 1)])
    latest_rs_ema = float(rs_ema.iloc[-1]) if np.isfinite(rs_ema.iloc[-1]) else None
    above_ema = (latest_ratio > latest_rs_ema) if latest_rs_ema is not None else None

    return {
        "rs_excess_return_pct": round(float(excess_pct), 4),
        "rs_recent_excess_15bar_pct": round(float(recent_excess_pct), 4),
        "rs_ratio": round(latest_ratio, 6),
        "rs_ratio_above_ema": above_ema,
        "rs_ratio_improving": latest_ratio > prev_ratio,
    }


def enrich_with_indicators(
    df: pd.DataFrame,
    config: IndicatorConfig | None = None,
) -> pd.DataFrame:
    """Calculate all required technical indicators on an OHLCV DataFrame sorted ascending."""
    cfg = config or IndicatorConfig()
    out = df.copy().reset_index(drop=True)

    out["pvt"] = compute_pvt(out["close"], out["volume"])
    out["ema_pvt"] = compute_tv_ema(out["pvt"], cfg.pvt_ema_period)
    out["pvt_diff"] = out["pvt"] - out["ema_pvt"]

    out["rsi_14"] = compute_rsi(out["close"], cfg.rsi_period)
    out["ema_20"] = compute_tv_ema(out["close"], cfg.ema_fast_period)
    out["ema_50"] = compute_tv_ema(out["close"], cfg.ema_mid_period)
    out["ema_200"] = compute_tv_ema(out["close"], cfg.ema_slow_period)

    macd_line, macd_signal, macd_hist = compute_macd(
        out["close"], cfg.macd_fast, cfg.macd_slow, cfg.macd_signal
    )
    out["macd"] = macd_line
    out["macd_signal"] = macd_signal
    out["macd_hist"] = macd_hist

    out["avg_volume_20"] = out["volume"].rolling(
        window=cfg.avg_volume_period, min_periods=cfg.avg_volume_period
    ).mean()
    out["relative_volume"] = np.where(
        out["avg_volume_20"] > 0,
        out["volume"] / out["avg_volume_20"],
        np.nan,
    )
    out["pct_change"] = out["close"].pct_change() * 100.0
    return out
