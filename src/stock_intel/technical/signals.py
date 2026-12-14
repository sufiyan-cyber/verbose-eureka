"""Technical signal detectors (Signals A through E) on completed candles."""

from datetime import datetime
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field


class SignalADetail(BaseModel):
    """Signal A: Early Accumulation."""

    triggered: bool = False
    pvt_below_ema: bool = False
    distance_narrowing: bool = False
    price_consolidating: bool = False
    volume_improving: bool = False
    selling_pressure_weakening: bool = False
    pvt_gap_change_pct: float | None = None
    notes: list[str] = Field(default_factory=list)


class CrossoverEvent(BaseModel):
    timestamp: datetime
    bar_index: int
    close_price: float
    pvt: float
    ema_pvt: float
    direction: Literal["bullish", "bearish"] = "bullish"


class SignalBDetail(BaseModel):
    """Signal B: PVT / EMA 50 Crossovers (Bullish & Bearish)."""

    triggered: bool = False
    is_pvt_currently_above_ema: bool = False
    crossover_timestamp: datetime | None = None
    crossover_close: float | None = None
    candles_since_crossover: int | None = None
    within_last_1_candle: bool = False
    within_last_3_candles: bool = False
    within_last_5_candles: bool = False
    pct_change_since_crossover: float | None = None
    bearish_crossover_timestamp: datetime | None = None
    candles_since_bearish_crossover: int | None = None
    bearish_crossover_recent: bool = False
    latest_crossover_direction: Literal["bullish", "bearish", "none"] = "none"
    historical_crossovers: list[CrossoverEvent] = Field(default_factory=list)
    bearish_crossovers: list[CrossoverEvent] = Field(default_factory=list)


class SignalCDetail(BaseModel):
    """Signal C: Confirmed Bullish Trend."""

    triggered: bool = False
    pvt_above_ema: bool = False
    price_above_ema20: bool = False
    price_above_ema50: bool = False
    volume_confirms_uptrend: bool = False
    up_down_volume_ratio: float | None = None
    notes: list[str] = Field(default_factory=list)


class SignalDDetail(BaseModel):
    """Signal D: Volume Accumulation (without naively assuming high volume = buying)."""

    triggered: bool = False
    exceeds_1_5x_avg: bool = False
    exceeds_2_0x_avg: bool = False
    relative_volume: float | None = None
    price_change_pct: float | None = None
    small_price_change: bool = False
    pvt_rising: bool = False
    close_position_in_range: float | None = None
    interpretation: Literal[
        "none",
        "likely_accumulation",
        "ambiguous_high_volume_churn",
        "caution_distribution_risk",
    ] = "none"
    notes: list[str] = Field(default_factory=list)


class SignalEDetail(BaseModel):
    """Signal E: Breakout, False Breakout & Failed Retest."""

    triggered: bool = False
    resistance_level: float | None = None
    price_broke_resistance: bool = False
    volume_above_average: bool = False
    pvt_confirms: bool = False
    false_breakout: bool = False
    failed_retest: bool = False
    breakout_timestamp: datetime | None = None
    notes: list[str] = Field(default_factory=list)


class SignalFDetail(BaseModel):
    """Signal F: Recovery Candidates."""

    triggered: bool = False
    dist_52w_high_pct: float | None = None
    substantially_below_52w_high: bool = False
    downtrend_stabilizing: bool = False
    improving_relative_strength: bool = False
    improving_momentum: bool = False
    notes: list[str] = Field(default_factory=list)


class SignalsBundle(BaseModel):
    signal_a: SignalADetail
    signal_b: SignalBDetail
    signal_c: SignalCDetail
    signal_d: SignalDDetail
    signal_e: SignalEDetail
    signal_f: SignalFDetail = Field(default_factory=SignalFDetail)


def _to_py_dt(val: object) -> datetime:
    if hasattr(val, "to_pydatetime"):
        return val.to_pydatetime()
    if isinstance(val, datetime):
        return val
    return datetime.fromisoformat(str(val))


def detect_signal_a(df: pd.DataFrame) -> SignalADetail:
    """
    Signal A: Early Accumulation
      - PVT approaching EMA 50 from below
      - PVT / EMA distance narrowing
      - Price consolidating
      - Volume behaviour improving
      - Selling pressure weakening
    """
    if len(df) < 12 or pd.isna(df["ema_pvt"].iloc[-1]) or pd.isna(df["ema_pvt"].iloc[-6]):
        return SignalADetail(notes=["Insufficient completed bars after EMA 50 warm-up."])

    latest = df.iloc[-1]
    lookback = df.iloc[-6:]  # last 6 bars (t-5 .. t)
    consol_win = df.iloc[-10:]

    pvt_now = float(latest["pvt"])
    ema_now = float(latest["ema_pvt"])
    pvt_below = pvt_now < ema_now

    gap_now = abs(ema_now - pvt_now)
    gap_prev = abs(float(df["ema_pvt"].iloc[-4]) - float(df["pvt"].iloc[-4]))
    pvt_rising = pvt_now > float(df["pvt"].iloc[-4])
    distance_narrowing = bool(pvt_below and pvt_rising and gap_now < gap_prev and gap_prev > 0)
    gap_change_pct = ((gap_now - gap_prev) / gap_prev * 100.0) if gap_prev > 0 else None

    # Price consolidation: narrow range in recent 10 bars or contracting volatility (last 5 vs prior 5)
    high_10 = float(consol_win["high"].max())
    low_10 = float(consol_win["low"].min())
    close_now = float(latest["close"])
    range_pct_10 = ((high_10 - low_10) / close_now) if close_now > 0 else 1.0

    last5_range = float(df.iloc[-5:]["high"].max() - df.iloc[-5:]["low"].min())
    prior5_range = float(df.iloc[-10:-5]["high"].max() - df.iloc[-10:-5]["low"].min())
    price_consolidating = bool(range_pct_10 <= 0.12 or (prior5_range > 0 and last5_range <= prior5_range * 0.85))

    # Volume behaviour improving: up-bar avg volume >= down-bar avg volume in recent 8 bars OR rising vol
    recent8 = df.iloc[-8:].copy()
    recent8["is_up"] = recent8["close"] >= recent8["close"].shift(1)
    up_vols = recent8.loc[recent8["is_up"] == True, "volume"]
    dn_vols = recent8.loc[recent8["is_up"] == False, "volume"]
    avg_up_vol = float(up_vols.mean()) if not up_vols.empty else 0.0
    avg_dn_vol = float(dn_vols.mean()) if not dn_vols.empty else 0.0
    vol_last5 = float(df.iloc[-5:]["volume"].mean())
    vol_prior5 = float(df.iloc[-10:-5]["volume"].mean())
    volume_improving = bool(
        (avg_dn_vol > 0 and avg_up_vol >= avg_dn_vol * 1.05)
        or (avg_dn_vol == 0 and avg_up_vol > 0)
        or (vol_prior5 > 0 and vol_last5 >= vol_prior5 * 1.05 and pvt_rising)
    )

    # Selling pressure weakening: red/down bar volumes or negative bar sizes shrinking in last 4 vs prior 4
    last4 = df.iloc[-4:]
    prior4 = df.iloc[-8:-4]
    last4_down_vol = float(last4.loc[last4["close"] < last4["open"], "volume"].sum())
    prior4_down_vol = float(prior4.loc[prior4["close"] < prior4["open"], "volume"].sum())
    last4_neg_ret = float((-last4["pct_change"].clip(upper=0.0)).sum())
    prior4_neg_ret = float((-prior4["pct_change"].clip(upper=0.0)).sum())
    selling_weakening = bool(
        (last4_down_vol <= prior4_down_vol * 0.85)
        or (last4_neg_ret <= prior4_neg_ret * 0.8)
    )

    triggered = bool(
        pvt_below
        and distance_narrowing
        and price_consolidating
        and volume_improving
        and selling_weakening
    )

    notes: list[str] = []
    if pvt_below and distance_narrowing:
        notes.append(f"PVT approaching EMA 50 from below (gap narrowed by {abs(gap_change_pct or 0.0):.1f}% over 3 bars).")
    if price_consolidating:
        notes.append(f"Price consolidating within {range_pct_10 * 100:.1f}% 10-bar range.")
    if volume_improving:
        notes.append("Volume balance improving on up-closes vs down-closes.")
    if selling_weakening:
        notes.append("Selling pressure weakening in recent 4 bars.")

    return SignalADetail(
        triggered=triggered,
        pvt_below_ema=pvt_below,
        distance_narrowing=distance_narrowing,
        price_consolidating=price_consolidating,
        volume_improving=volume_improving,
        selling_pressure_weakening=selling_weakening,
        pvt_gap_change_pct=round(gap_change_pct, 2) if gap_change_pct is not None else None,
        notes=notes,
    )


def detect_signal_b(df: pd.DataFrame) -> SignalBDetail:
    """
    Signal B: PVT / EMA 50 Crossover Detector (Bullish & Bearish)
      - Detects bullish crossovers (PVT crosses above EMA 50)
      - Detects bearish crossovers (PVT crosses below EMA 50)
      - Records exact crossover candle timestamps
      - Checks if bullish crossover occurred within last 1, 3, or 5 completed candles
      - Calculates % price change since latest bullish crossover
    """
    if len(df) < 2 or df["ema_pvt"].notna().sum() < 2:
        return SignalBDetail()

    pvt = df["pvt"].to_numpy()
    ema = df["ema_pvt"].to_numpy()
    closes = df["close"].to_numpy()
    timestamps = df["timestamp"].tolist()

    bullish_crossovers: list[CrossoverEvent] = []
    bearish_crossovers: list[CrossoverEvent] = []

    for i in range(1, len(df)):
        if not (np.isfinite(ema[i]) and np.isfinite(ema[i - 1]) and np.isfinite(pvt[i]) and np.isfinite(pvt[i - 1])):
            continue
        if pvt[i] > ema[i] and pvt[i - 1] <= ema[i - 1]:
            bullish_crossovers.append(
                CrossoverEvent(
                    timestamp=_to_py_dt(timestamps[i]),
                    bar_index=i,
                    close_price=float(closes[i]),
                    pvt=float(pvt[i]),
                    ema_pvt=float(ema[i]),
                    direction="bullish",
                )
            )
        elif pvt[i] < ema[i] and pvt[i - 1] >= ema[i - 1]:
            bearish_crossovers.append(
                CrossoverEvent(
                    timestamp=_to_py_dt(timestamps[i]),
                    bar_index=i,
                    close_price=float(closes[i]),
                    pvt=float(pvt[i]),
                    ema_pvt=float(ema[i]),
                    direction="bearish",
                )
            )

    is_above = bool(np.isfinite(ema[-1]) and np.isfinite(pvt[-1]) and pvt[-1] > ema[-1])

    latest_bear = bearish_crossovers[-1] if bearish_crossovers else None
    bear_elapsed = ((len(df) - 1) - latest_bear.bar_index) if latest_bear else None
    bear_recent = bool(latest_bear is not None and not is_above and bear_elapsed is not None and bear_elapsed <= 4)

    latest_dir: Literal["bullish", "bearish", "none"] = "none"
    if bullish_crossovers and bearish_crossovers:
        latest_dir = (
            "bullish"
            if bullish_crossovers[-1].bar_index >= bearish_crossovers[-1].bar_index
            else "bearish"
        )
    elif bullish_crossovers:
        latest_dir = "bullish"
    elif bearish_crossovers:
        latest_dir = "bearish"

    if not bullish_crossovers:
        return SignalBDetail(
            is_pvt_currently_above_ema=is_above,
            bearish_crossover_timestamp=latest_bear.timestamp if latest_bear else None,
            candles_since_bearish_crossover=bear_elapsed,
            bearish_crossover_recent=bear_recent,
            latest_crossover_direction=latest_dir,
            bearish_crossovers=bearish_crossovers,
        )

    latest_cross = bullish_crossovers[-1]
    bars_elapsed = (len(df) - 1) - latest_cross.bar_index
    pct_since = (
        ((float(closes[-1]) - latest_cross.close_price) / latest_cross.close_price) * 100.0
        if latest_cross.close_price > 0
        else None
    )

    within_1 = is_above and (bars_elapsed == 0)
    within_3 = is_above and (0 <= bars_elapsed <= 2)
    within_5 = is_above and (0 <= bars_elapsed <= 4)

    return SignalBDetail(
        triggered=within_5,
        is_pvt_currently_above_ema=is_above,
        crossover_timestamp=latest_cross.timestamp,
        crossover_close=round(latest_cross.close_price, 4),
        candles_since_crossover=bars_elapsed,
        within_last_1_candle=within_1,
        within_last_3_candles=within_3,
        within_last_5_candles=within_5,
        pct_change_since_crossover=round(pct_since, 2) if pct_since is not None else None,
        bearish_crossover_timestamp=latest_bear.timestamp if latest_bear else None,
        candles_since_bearish_crossover=bear_elapsed,
        bearish_crossover_recent=bear_recent,
        latest_crossover_direction=latest_dir,
        historical_crossovers=bullish_crossovers,
        bearish_crossovers=bearish_crossovers,
    )


def detect_signal_c(df: pd.DataFrame) -> SignalCDetail:
    """
    Signal C: Confirmed Bullish Trend
      - PVT remains above EMA 50
      - Price is above EMA 20 (and preferably EMA 50)
      - Volume confirms upward movement
    """
    if len(df) < 5:
        return SignalCDetail(notes=["Insufficient bars for trend confirmation."])

    latest = df.iloc[-1]
    if pd.isna(latest["ema_pvt"]) or pd.isna(latest["ema_20"]):
        return SignalCDetail(notes=["Indicators still warming up."])

    pvt_above = bool(latest["pvt"] > latest["ema_pvt"])
    above_ema20 = bool(latest["close"] > latest["ema_20"])
    above_ema50 = bool(pd.notna(latest["ema_50"]) and latest["close"] > latest["ema_50"])

    win = df.iloc[-min(10, len(df)):].copy()
    win["is_up"] = win["close"] > win["close"].shift(1)
    up_vol = float(win.loc[win["is_up"] == True, "volume"].mean()) if (win["is_up"] == True).any() else 0.0
    dn_vol = float(win.loc[win["is_up"] == False, "volume"].mean()) if (win["is_up"] == False).any() else 0.0

    ratio: float | None = None
    if dn_vol > 0:
        ratio = round(up_vol / dn_vol, 2)
    elif up_vol > 0:
        ratio = 2.0

    rvol_now = float(latest["relative_volume"]) if pd.notna(latest["relative_volume"]) else 0.0
    latest_up = float(latest["close"]) >= float(df.iloc[-2]["close"])
    vol_confirms = bool(
        (ratio is not None and ratio >= 1.1)
        or (latest_up and rvol_now >= 1.1)
    )

    triggered = bool(pvt_above and above_ema20 and vol_confirms)
    notes: list[str] = []
    if pvt_above:
        notes.append("PVT remains above EMA 50.")
    if above_ema20:
        notes.append("Price is above EMA 20" + (" and EMA 50." if above_ema50 else " (below EMA 50)."))
    if vol_confirms:
        notes.append(f"Up-bar volume confirms move (up/down ratio: {ratio if ratio is not None else 'N/A'}).")

    return SignalCDetail(
        triggered=triggered,
        pvt_above_ema=pvt_above,
        price_above_ema20=above_ema20,
        price_above_ema50=above_ema50,
        volume_confirms_uptrend=vol_confirms,
        up_down_volume_ratio=ratio,
        notes=notes,
    )


def detect_signal_d(df: pd.DataFrame, max_abs_price_change_pct: float = 2.5) -> SignalDDetail:
    """
    Signal D: Volume Accumulation
      - Volume exceeds 1.5x (and tracks 2.0x) its 20-period average
      - Price change is relatively small
      - PVT is rising
      - Evaluates candle close quality rather than naively assuming high volume = buying
    """
    if len(df) < 2 or pd.isna(df["relative_volume"].iloc[-1]):
        return SignalDDetail(notes=["Insufficient bars for 20-period average volume."])

    latest = df.iloc[-1]
    prev = df.iloc[-2]

    rvol = float(latest["relative_volume"])
    pct_chg = float(latest["pct_change"]) if pd.notna(latest["pct_change"]) else 0.0
    pvt_rising = bool(float(latest["pvt"]) > float(prev["pvt"]))

    exceeds_1_5 = rvol >= 1.5
    exceeds_2_0 = rvol >= 2.0
    small_move = abs(pct_chg) <= max_abs_price_change_pct

    high = float(latest["high"])
    low = float(latest["low"])
    close = float(latest["close"])
    close_pos = ((close - low) / (high - low)) if high > low else 0.5

    notes: list[str] = []
    interpretation: Literal[
        "none",
        "likely_accumulation",
        "ambiguous_high_volume_churn",
        "caution_distribution_risk",
    ] = "none"

    triggered = False
    if exceeds_1_5 and small_move:
        if pvt_rising and close_pos >= 0.55 and pct_chg >= 0.0:
            triggered = True
            interpretation = "likely_accumulation"
            notes.append(
                f"Volume {rvol:.2f}x avg on modest +{pct_chg:.2f}% move with strong close ({close_pos:.0%} of range) and rising PVT."
            )
        elif pvt_rising and close_pos >= 0.40:
            triggered = True
            interpretation = "ambiguous_high_volume_churn"
            notes.append(
                f"Volume spike {rvol:.2f}x on small {pct_chg:+.2f}% move; close at {close_pos:.0%} of bar range warrants confirmation (could be churn)."
            )
        else:
            interpretation = "caution_distribution_risk"
            notes.append(
                f"High volume ({rvol:.2f}x) with weak close ({close_pos:.0%} of range) / non-rising PVT suggests possible distribution or supply."
            )

    return SignalDDetail(
        triggered=triggered,
        exceeds_1_5x_avg=exceeds_1_5,
        exceeds_2_0x_avg=exceeds_2_0,
        relative_volume=round(rvol, 2),
        price_change_pct=round(pct_chg, 2),
        small_price_change=small_move,
        pvt_rising=pvt_rising,
        close_position_in_range=round(close_pos, 3),
        interpretation=interpretation,
        notes=notes,
    )


def detect_signal_e(df: pd.DataFrame, lookback_bars: int = 20) -> SignalEDetail:
    """
    Signal E: Breakout
      - Price breaks above recent N-bar resistance (prior completed bars excluding current)
      - Volume is above average (RVol >= 1.2)
      - PVT confirms breakout (PVT > EMA 50 and rising)
      - Detects false breakouts and failed retests
    """
    if len(df) < lookback_bars + 2 or pd.isna(df["ema_pvt"].iloc[-1]):
        return SignalEDetail(notes=["Insufficient bars for breakout lookback."])

    latest = df.iloc[-1]
    prev = df.iloc[-2]
    prior_window = df.iloc[-(lookback_bars + 1) : -1]
    resistance = float(prior_window["high"].max())

    close_now = float(latest["close"])
    close_prev = float(prev["close"])
    rvol = float(latest["relative_volume"]) if pd.notna(latest["relative_volume"]) else 0.0
    pvt_confirms = bool(
        float(latest["pvt"]) > float(latest["ema_pvt"])
        and float(latest["pvt"]) > float(prev["pvt"])
    )
    vol_ok = rvol >= 1.2
    broke_res = close_now > resistance

    notes: list[str] = []
    false_breakout = False
    failed_retest = False
    breakout_ts: datetime | None = None

    # Check if latest candle broke above resistance cleanly
    fresh_breakout = broke_res and close_prev <= resistance
    # Also check if a breakout happened within last 3 bars and price is still holding above resistance
    recent_breakout_held = False
    if broke_res and not fresh_breakout:
        for offset in (2, 3):
            if len(df) > lookback_bars + offset:
                bar = df.iloc[-offset]
                bar_prior = df.iloc[-(lookback_bars + offset) : -offset]
                bar_res = float(bar_prior["high"].max())
                if float(bar["close"]) > bar_res and close_now >= bar_res:
                    recent_breakout_held = True
                    resistance = bar_res
                    breakout_ts = _to_py_dt(bar["timestamp"])
                    break

    if fresh_breakout:
        breakout_ts = _to_py_dt(latest["timestamp"])

    triggered = bool((fresh_breakout or recent_breakout_held) and vol_ok and pvt_confirms)
    if triggered:
        notes.append(
            f"Breakout above resistance {resistance:.2f} with {rvol:.2f}x relative volume and PVT confirmation."
        )
    elif broke_res:
        missing = []
        if not vol_ok:
            missing.append(f"volume ({rvol:.2f}x < 1.2x)")
        if not pvt_confirms:
            missing.append("PVT confirmation")
        notes.append(f"Price above {resistance:.2f}, awaiting {', '.join(missing)}.")

    # False breakout / failed retest detection over last 6 bars against earlier resistance
    if not broke_res and len(df) >= lookback_bars + 8:
        base_end = len(df) - 6
        base_start = max(0, base_end - lookback_bars)
        earlier_resistance = float(df.iloc[base_start:base_end]["high"].max())
        recent_6 = df.iloc[-6:]
        breached_high = bool((recent_6.iloc[:-1]["high"] > earlier_resistance).any())
        closed_above_prior = recent_6.iloc[:-1]["close"] > earlier_resistance
        num_closed_above = int(closed_above_prior.sum())

        if breached_high and close_now < earlier_resistance:
            # Distinguish failed retest (had >=2 closes above, dipped back and broke down) vs false breakout
            if num_closed_above >= 2 and float(recent_6.iloc[-2]["low"]) <= earlier_resistance * 1.015 and close_now < earlier_resistance * 0.995:
                failed_retest = True
                resistance = earlier_resistance
                notes.append(
                    f"Failed retest: previously closed above {earlier_resistance:.2f} then broke back below."
                )
            else:
                false_breakout = True
                resistance = earlier_resistance
                notes.append(
                    f"False breakout: probed above {earlier_resistance:.2f} but closed back below ({close_now:.2f})."
                )

    return SignalEDetail(
        triggered=triggered,
        resistance_level=round(resistance, 2),
        price_broke_resistance=broke_res,
        volume_above_average=vol_ok,
        pvt_confirms=pvt_confirms,
        false_breakout=false_breakout,
        failed_retest=failed_retest,
        breakout_timestamp=breakout_ts,
        notes=notes,
    )


def detect_signal_f(
    df: pd.DataFrame,
    dist_52w_high_pct: float | None = None,
    rs_info: dict[str, float | bool | None] | None = None,
) -> SignalFDetail:
    """
    Signal F: Recovery Candidates
      - Substantially below 52-week high (<= -20%)
      - Downtrend beginning to stabilize (higher recent lows / flattening EMA 20)
      - Improving relative strength vs Nifty 500
      - Improving momentum (PVT, RSI, or MACD histogram rising)
    """
    if len(df) < 20:
        return SignalFDetail(dist_52w_high_pct=dist_52w_high_pct, notes=["Insufficient bars for recovery detection."])

    sub_high = dist_52w_high_pct is not None and dist_52w_high_pct <= -20.0

    # Downtrend stabilizing: last 5-bar low >= prior 10-bar low * 0.985 OR EMA 20 flattening/rising
    recent5_low = float(df.iloc[-5:]["low"].min())
    prior10_low = float(df.iloc[-15:-5]["low"].min())
    higher_lows = recent5_low >= prior10_low * 0.985
    ema20_ok = (
        pd.notna(df["ema_20"].iloc[-1])
        and pd.notna(df["ema_20"].iloc[-5])
        and float(df["ema_20"].iloc[-1]) >= float(df["ema_20"].iloc[-5]) * 0.99
    )
    stabilizing = bool(higher_lows and (ema20_ok or float(df["close"].iloc[-1]) >= float(df["ema_20"].iloc[-1] or 0)))

    # Improving relative strength (recent 15-bar outperformance or 10-bar rising RS ratio)
    rs = rs_info or {}
    rs_excess = rs.get("rs_excess_return_pct")
    rs_recent = rs.get("rs_recent_excess_15bar_pct")
    rs_above = rs.get("rs_ratio_above_ema")
    rs_impr = rs.get("rs_ratio_improving")
    improving_rs = bool(
        (rs_excess is not None and float(rs_excess) > 0.0)
        or (rs_recent is not None and float(rs_recent) > 0.0 and rs_impr is True)
        or rs_above is True
    )

    # Improving momentum: PVT rising over 5 bars, RSI rising over 5 bars, or MACD hist rising
    pvt_rising = float(df["pvt"].iloc[-1]) > float(df["pvt"].iloc[-5])
    rsi_rising = (
        pd.notna(df["rsi_14"].iloc[-1])
        and pd.notna(df["rsi_14"].iloc[-5])
        and float(df["rsi_14"].iloc[-1]) > float(df["rsi_14"].iloc[-5])
    )
    macd_rising = (
        pd.notna(df["macd_hist"].iloc[-1])
        and pd.notna(df["macd_hist"].iloc[-5])
        and float(df["macd_hist"].iloc[-1]) > float(df["macd_hist"].iloc[-5])
    )
    improving_mom = bool(pvt_rising and (rsi_rising or macd_rising))

    # If benchmark is missing, require stabilizing + improving_mom + sub_high?
    # Keep strict when RS is available; if RS missing, note RS unavailable instead of falsely triggering.
    rs_available = rs_excess is not None or rs_above is not None
    triggered = bool(sub_high and stabilizing and improving_mom and (improving_rs if rs_available else False))

    notes: list[str] = []
    if sub_high:
        notes.append(f"Trading {dist_52w_high_pct:.1f}% below 52W high.")
    if stabilizing:
        notes.append("Price action stabilizing (holding higher/equal swing lows).")
    if improving_rs:
        notes.append("Relative strength vs Nifty 500 improving.")
    elif not rs_available:
        notes.append("Nifty 500 benchmark unavailable to confirm relative strength.")
    if improving_mom:
        notes.append("Momentum turning upward (PVT and RSI/MACD improving).")

    return SignalFDetail(
        triggered=triggered,
        dist_52w_high_pct=round(dist_52w_high_pct, 2) if dist_52w_high_pct is not None else None,
        substantially_below_52w_high=sub_high,
        downtrend_stabilizing=stabilizing,
        improving_relative_strength=improving_rs,
        improving_momentum=improving_mom,
        notes=notes,
    )


def detect_all_signals(
    df: pd.DataFrame,
    breakout_lookback_bars: int = 20,
    dist_52w_high_pct: float | None = None,
    rs_info: dict[str, float | bool | None] | None = None,
) -> SignalsBundle:
    return SignalsBundle(
        signal_a=detect_signal_a(df),
        signal_b=detect_signal_b(df),
        signal_c=detect_signal_c(df),
        signal_d=detect_signal_d(df),
        signal_e=detect_signal_e(df, lookback_bars=breakout_lookback_bars),
        signal_f=detect_signal_f(df, dist_52w_high_pct=dist_52w_high_pct, rs_info=rs_info),
    )
