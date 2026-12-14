"""
No-lookahead historical backtesting engine for PVT / EMA(N) bullish crossovers.
Computes 5, 10, 20, and 40-bar forward net returns, MFE, MAE, max drawdown,
transaction costs, slippage, and in-sample / out-of-sample splits.
"""

from datetime import datetime
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from stock_intel.technical.indicators import compute_pvt, compute_tv_ema

HORIZONS = (5, 10, 20, 40)


class BacktestConfig(BaseModel):
    ema_period: int = Field(default=50, ge=5, le=200)
    entry_mode: Literal["signal_close", "next_open"] = "next_open"
    transaction_cost_bps_per_side: float = Field(default=10.0, ge=0.0, le=500.0)
    slippage_bps_per_side: float = Field(default=10.0, ge=0.0, le=500.0)
    in_sample_ratio: float = Field(default=0.7, ge=0.3, le=0.9)
    primary_horizon: Literal[5, 10, 20, 40] = 20


class BacktestTrade(BaseModel):
    signal_timestamp: datetime
    entry_timestamp: datetime
    entry_price: float
    sample_split: Literal["in_sample", "out_of_sample"]
    return_5_pct: float | None = None
    return_10_pct: float | None = None
    return_20_pct: float | None = None
    return_40_pct: float | None = None
    mfe_pct: float | None = None
    mae_pct: float | None = None


class HorizonStats(BaseModel):
    horizon_bars: int
    sample_count: int
    win_rate_pct: float | None = None
    avg_return_pct: float | None = None
    median_return_pct: float | None = None


class SplitMetrics(BaseModel):
    split_name: str
    total_signals: int
    horizons: list[HorizonStats]
    avg_mfe_pct: float | None = None
    avg_mae_pct: float | None = None
    max_drawdown_pct: float | None = None


class BacktestReport(BaseModel):
    symbol: str
    exchange: str
    timeframe: str
    total_candles: int
    config: BacktestConfig
    overall: SplitMetrics
    in_sample: SplitMetrics
    out_of_sample: SplitMetrics
    trades: list[BacktestTrade] = Field(default_factory=list)
    verdict: str


def _to_dt(val: object) -> datetime:
    if hasattr(val, "to_pydatetime"):
        return val.to_pydatetime()
    if isinstance(val, datetime):
        return val
    return datetime.fromisoformat(str(val))


def _apply_round_trip_cost(gross_return_ratio: float, total_one_way_bps: float) -> float:
    cost_frac = total_one_way_bps / 10_000.0
    # Enter at price*(1 + cost_frac), exit at price*(1 - cost_frac)
    net_factor = ((1.0 + gross_return_ratio) * (1.0 - cost_frac)) / (1.0 + cost_frac)
    return (net_factor - 1.0) * 100.0


def _summarize_split(
    split_name: str,
    trades: list[BacktestTrade],
    primary_horizon: int,
) -> SplitMetrics:
    horizon_stats: list[HorizonStats] = []
    for h in HORIZONS:
        attr = f"return_{h}_pct"
        vals = [getattr(t, attr) for t in trades if getattr(t, attr) is not None]
        if vals:
            arr = np.array(vals, dtype=float)
            win_rate = round(float(np.mean(arr > 0) * 100.0), 2)
            avg_ret = round(float(np.mean(arr)), 2)
            med_ret = round(float(np.median(arr)), 2)
        else:
            win_rate = avg_ret = med_ret = None
        horizon_stats.append(
            HorizonStats(
                horizon_bars=h,
                sample_count=len(vals),
                win_rate_pct=win_rate,
                avg_return_pct=avg_ret,
                median_return_pct=med_ret,
            )
        )

    mfes = [t.mfe_pct for t in trades if t.mfe_pct is not None]
    maes = [t.mae_pct for t in trades if t.mae_pct is not None]

    # Sequential equity curve drawdown using primary horizon returns
    primary_attr = f"return_{primary_horizon}_pct"
    primary_rets = [getattr(t, primary_attr) for t in trades if getattr(t, primary_attr) is not None]
    max_dd: float | None = None
    if primary_rets:
        equity = 1.0
        peak = 1.0
        worst_dd = 0.0
        for r_pct in primary_rets:
            equity *= max(0.01, 1.0 + (r_pct / 100.0))
            peak = max(peak, equity)
            dd = ((equity - peak) / peak) * 100.0
            worst_dd = min(worst_dd, dd)
        max_dd = round(float(worst_dd), 2)

    return SplitMetrics(
        split_name=split_name,
        total_signals=len(trades),
        horizons=horizon_stats,
        avg_mfe_pct=round(float(np.mean(mfes)), 2) if mfes else None,
        avg_mae_pct=round(float(np.mean(maes)), 2) if maes else None,
        max_drawdown_pct=max_dd,
    )


def run_pvt_crossover_backtest(
    *,
    symbol: str,
    exchange: str,
    timeframe: str,
    candles_df: pd.DataFrame,
    config: BacktestConfig | None = None,
) -> BacktestReport:
    """
    Simulate historical PVT / EMA(N) bullish crossovers strictly causally:
      - Indicators up to bar `t` only use bars `0..t`.
      - Forward returns & excursions only read bars strictly after entry.
    """
    cfg = config or BacktestConfig()
    if candles_df.empty:
        raise ValueError(f"No candles provided for {symbol} backtest.")

    work = candles_df.copy()
    if "is_completed" in work.columns:
        work = work[work["is_completed"] == True].copy()  # noqa: E712
    work = work.sort_values("timestamp").reset_index(drop=True)

    if len(work) < cfg.ema_period + 10:
        raise ValueError(
            f"Need at least {cfg.ema_period + 10} completed candles to backtest EMA({cfg.ema_period}); got {len(work)}."
        )

    work["pvt"] = compute_pvt(work["close"], work["volume"])
    work["ema_pvt"] = compute_tv_ema(work["pvt"], cfg.ema_period)

    pvt = work["pvt"].to_numpy()
    ema = work["ema_pvt"].to_numpy()
    opens = work["open"].astype(float).to_numpy()
    highs = work["high"].astype(float).to_numpy()
    lows = work["low"].astype(float).to_numpy()
    closes = work["close"].astype(float).to_numpy()
    timestamps = work["timestamp"].tolist()

    n = len(work)
    split_idx = int(n * cfg.in_sample_ratio)
    one_way_bps = cfg.transaction_cost_bps_per_side + cfg.slippage_bps_per_side

    trades: list[BacktestTrade] = []
    for t in range(1, n):
        if not (np.isfinite(ema[t]) and np.isfinite(ema[t - 1])):
            continue
        if not (pvt[t] > ema[t] and pvt[t - 1] <= ema[t - 1]):
            continue

        if cfg.entry_mode == "next_open":
            entry_idx = t + 1
            if entry_idx >= n:
                continue
            entry_price = float(opens[entry_idx])
        else:
            entry_idx = t
            entry_price = float(closes[entry_idx])

        if entry_price <= 0:
            continue

        split_label: Literal["in_sample", "out_of_sample"] = (
            "in_sample" if t < split_idx else "out_of_sample"
        )

        horizon_rets: dict[int, float | None] = {}
        for h in HORIZONS:
            exit_idx = entry_idx + h
            if exit_idx < n:
                gross = (float(closes[exit_idx]) - entry_price) / entry_price
                horizon_rets[h] = round(_apply_round_trip_cost(gross, one_way_bps), 2)
            else:
                horizon_rets[h] = None

        # MFE / MAE over available bars up to primary horizon (or max horizon if available)
        eval_end = min(n - 1, entry_idx + cfg.primary_horizon)
        if eval_end > entry_idx:
            win_start = entry_idx + (1 if cfg.entry_mode == "signal_close" else 0)
            max_high = float(np.max(highs[win_start : eval_end + 1]))
            min_low = float(np.min(lows[win_start : eval_end + 1]))
            mfe = round(_apply_round_trip_cost((max_high - entry_price) / entry_price, one_way_bps), 2)
            mae = round(((min_low - entry_price) / entry_price) * 100.0, 2)
        else:
            mfe = None
            mae = None

        trades.append(
            BacktestTrade(
                signal_timestamp=_to_dt(timestamps[t]),
                entry_timestamp=_to_dt(timestamps[entry_idx]),
                entry_price=round(entry_price, 4),
                sample_split=split_label,
                return_5_pct=horizon_rets[5],
                return_10_pct=horizon_rets[10],
                return_20_pct=horizon_rets[20],
                return_40_pct=horizon_rets[40],
                mfe_pct=mfe,
                mae_pct=mae,
            )
        )

    is_trades = [tr for tr in trades if tr.sample_split == "in_sample"]
    oos_trades = [tr for tr in trades if tr.sample_split == "out_of_sample"]

    overall = _summarize_split("Overall", trades, cfg.primary_horizon)
    in_sample = _summarize_split("In-Sample", is_trades, cfg.primary_horizon)
    out_of_sample = _summarize_split("Out-of-Sample", oos_trades, cfg.primary_horizon)

    oos_primary = next((h for h in out_of_sample.horizons if h.horizon_bars == cfg.primary_horizon), None)
    if not trades:
        verdict = "Insufficient crossover signals in the selected history to evaluate strategy performance."
    elif oos_primary is None or oos_primary.sample_count < 3 or oos_primary.avg_return_pct is None:
        verdict = (
            f"Observed {len(trades)} signals total, but out-of-sample sample size at {cfg.primary_horizon}-bar horizon "
            "is too small (<3) to support statistical conclusions."
        )
    elif oos_primary.avg_return_pct > 0 and (oos_primary.win_rate_pct or 0) >= 50.0:
        verdict = (
            f"Positive out-of-sample net expectancy at {cfg.primary_horizon} bars "
            f"({oos_primary.avg_return_pct:+.2f}% avg, {oos_primary.win_rate_pct:.1f}% win rate over {oos_primary.sample_count} trades after costs)."
        )
    else:
        verdict = (
            f"Out-of-sample net performance at {cfg.primary_horizon} bars is NOT consistently profitable "
            f"({oos_primary.avg_return_pct:+.2f}% avg, {oos_primary.win_rate_pct or 0:.1f}% win rate after costs)."
        )

    return BacktestReport(
        symbol=symbol.upper(),
        exchange=exchange.upper(),
        timeframe=timeframe,
        total_candles=n,
        config=cfg,
        overall=overall,
        in_sample=in_sample,
        out_of_sample=out_of_sample,
        trades=trades,
        verdict=verdict,
    )
