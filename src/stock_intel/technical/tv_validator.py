"""TradingView OHLCV CSV Validation & Independent Reference Parity Utility."""

import csv
import io
import math
from datetime import datetime, timezone
from typing import Literal

import pandas as pd
from pydantic import BaseModel, Field

from stock_intel.market_data.candles import IST, parse_ist_timestamp
from stock_intel.technical.indicators import compute_pvt, compute_tv_ema
from stock_intel.technical.signals import CrossoverEvent, detect_signal_b


class TVValidationRow(BaseModel):
    timestamp: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float
    pvt: float
    ema_pvt: float | None = None
    pvt_minus_ema: float | None = None
    crossover_event: Literal["bullish", "bearish", "none"] = "none"


class TVValidationResult(BaseModel):
    symbol: str
    timeframe: str
    total_candles: int
    ema_period: int
    bullish_crossovers: list[CrossoverEvent] = Field(default_factory=list)
    bearish_crossovers: list[CrossoverEvent] = Field(default_factory=list)
    reference_max_pvt_diff: float = 0.0
    reference_max_ema_diff: float = 0.0
    parity_verified: bool = True
    rows: list[TVValidationRow] = Field(default_factory=list)
    csv_export: str = ""


def _parse_tv_timestamp(raw: str) -> datetime:
    val = raw.strip()
    # TradingView exports either Unix epoch seconds (e.g., "1765683900") or ISO-8601
    if val.isdigit() or (val.startswith("-") and val[1:].isdigit()):
        return datetime.fromtimestamp(int(val), tz=timezone.utc).astimezone(IST)
    try:
        num = float(val)
        if num > 1e9:
            return datetime.fromtimestamp(num, tz=timezone.utc).astimezone(IST)
    except ValueError:
        pass
    return parse_ist_timestamp(val)


def parse_tradingview_ohlcv_csv(csv_bytes: bytes) -> pd.DataFrame:
    """Parse standard TradingView exported CSV (time, open, high, low, close, Volume)."""
    try:
        text = csv_bytes.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = csv_bytes.decode("latin-1")

    reader = csv.DictReader(io.StringIO(text))
    if not reader.fieldnames:
        raise ValueError("Uploaded TradingView CSV has no headers.")

    norm_map = {h.strip().lower(): h for h in reader.fieldnames if h}
    time_col = norm_map.get("time") or norm_map.get("timestamp") or norm_map.get("date")
    open_col = norm_map.get("open")
    high_col = norm_map.get("high")
    low_col = norm_map.get("low")
    close_col = norm_map.get("close")
    vol_col = norm_map.get("volume") or norm_map.get("vol")

    missing = [
        name
        for name, col in [
            ("time/timestamp", time_col),
            ("open", open_col),
            ("high", high_col),
            ("low", low_col),
            ("close", close_col),
            ("volume", vol_col),
        ]
        if col is None
    ]
    if missing:
        raise ValueError(f"TradingView CSV missing required columns: {', '.join(missing)}")

    rows: list[dict] = []
    for idx, rec in enumerate(reader, start=2):
        raw_t = (rec.get(time_col) or "").strip()
        if not raw_t:
            continue
        try:
            ts = _parse_tv_timestamp(raw_t)
            o = float(rec[open_col])
            h = float(rec[high_col])
            l = float(rec[low_col])
            c = float(rec[close_col])
            v_raw = (rec.get(vol_col) or "").strip()
            v = float(v_raw) if v_raw else 0.0
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid OHLCV numeric/time value at CSV row {idx}: {exc}") from exc

        rows.append(
            {
                "timestamp": ts,
                "open": o,
                "high": h,
                "low": l,
                "close": c,
                "volume": v,
                "is_completed": True,
            }
        )

    if not rows:
        raise ValueError("TradingView CSV contains no OHLCV data rows.")

    df = pd.DataFrame(rows).drop_duplicates(subset=["timestamp"], keep="last")
    return df.sort_values("timestamp").reset_index(drop=True)


def independent_reference_pvt_ema(
    closes: list[float], volumes: list[float], ema_period: int = 50
) -> tuple[list[float], list[float | None]]:
    """
    Pure-Python scalar reference implementation of TradingView PVT + SMA-seeded EMA
    for independent verification against the Pandas/NumPy production engine.
    """
    n = len(closes)
    if n == 0:
        return [], []

    pvt: list[float] = [0.0]
    for i in range(1, n):
        c_prev = closes[i - 1]
        c_cur = closes[i]
        vol = volumes[i] if math.isfinite(volumes[i]) else 0.0
        if math.isfinite(c_prev) and c_prev != 0.0 and math.isfinite(c_cur):
            pvt.append(pvt[-1] + ((c_cur - c_prev) / c_prev) * vol)
        else:
            pvt.append(pvt[-1])

    ema: list[float | None] = [None] * n
    if n >= ema_period:
        seed = sum(pvt[:ema_period]) / ema_period
        ema[ema_period - 1] = seed
        alpha = 2.0 / (ema_period + 1.0)
        prev = seed
        for i in range(ema_period, n):
            prev = alpha * pvt[i] + (1.0 - alpha) * prev
            ema[i] = prev
    return pvt, ema


def validate_tradingview_df(
    df: pd.DataFrame,
    *,
    symbol: str = "CUSTOM",
    timeframe: str = "4h",
    ema_period: int = 50,
) -> TVValidationResult:
    """Compute PVT & EMA(50), cross-check against scalar reference, identify crossovers, export CSV."""
    work = df.sort_values("timestamp").reset_index(drop=True).copy()
    work["pvt"] = compute_pvt(work["close"], work["volume"])
    work["ema_pvt"] = compute_tv_ema(work["pvt"], ema_period)

    ref_pvt, ref_ema = independent_reference_pvt_ema(
        work["close"].astype(float).tolist(),
        work["volume"].astype(float).tolist(),
        ema_period=ema_period,
    )

    max_pvt_diff = 0.0
    max_ema_diff = 0.0
    for idx in range(len(work)):
        max_pvt_diff = max(max_pvt_diff, abs(float(work["pvt"].iloc[idx]) - ref_pvt[idx]))
        prod_ema = work["ema_pvt"].iloc[idx]
        r_ema = ref_ema[idx]
        if pd.notna(prod_ema) and r_ema is not None:
            max_ema_diff = max(max_ema_diff, abs(float(prod_ema) - r_ema))

    sig_b = detect_signal_b(work)
    bull_indices = {ev.bar_index for ev in sig_b.historical_crossovers}
    bear_indices = {ev.bar_index for ev in sig_b.bearish_crossovers}

    rows_out: list[TVValidationRow] = []
    csv_buf = io.StringIO()
    writer = csv.writer(csv_buf)
    writer.writerow(
        [
            "timestamp",
            "open",
            "high",
            "low",
            "close",
            "volume",
            "pvt",
            f"ema_pvt_{ema_period}",
            "pvt_minus_ema",
            "crossover_event",
        ]
    )

    for idx, row in work.iterrows():
        ev: Literal["bullish", "bearish", "none"] = "none"
        if idx in bull_indices:
            ev = "bullish"
        elif idx in bear_indices:
            ev = "bearish"

        ema_val = None if pd.isna(row["ema_pvt"]) else round(float(row["ema_pvt"]), 4)
        pvt_val = round(float(row["pvt"]), 4)
        diff_val = round(pvt_val - ema_val, 4) if ema_val is not None else None
        ts = row["timestamp"].to_pydatetime() if hasattr(row["timestamp"], "to_pydatetime") else row["timestamp"]

        rows_out.append(
            TVValidationRow(
                timestamp=ts,
                open=float(row["open"]),
                high=float(row["high"]),
                low=float(row["low"]),
                close=float(row["close"]),
                volume=float(row["volume"]),
                pvt=pvt_val,
                ema_pvt=ema_val,
                pvt_minus_ema=diff_val,
                crossover_event=ev,
            )
        )
        writer.writerow(
            [
                ts.isoformat(),
                row["open"],
                row["high"],
                row["low"],
                row["close"],
                row["volume"],
                pvt_val,
                ema_val if ema_val is not None else "",
                diff_val if diff_val is not None else "",
                ev,
            ]
        )

    return TVValidationResult(
        symbol=symbol.upper(),
        timeframe=timeframe,
        total_candles=len(work),
        ema_period=ema_period,
        bullish_crossovers=sig_b.historical_crossovers,
        bearish_crossovers=sig_b.bearish_crossovers,
        reference_max_pvt_diff=max_pvt_diff,
        reference_max_ema_diff=max_ema_diff,
        parity_verified=(max_pvt_diff < 1e-6 and max_ema_diff < 1e-6),
        rows=rows_out,
        csv_export=csv_buf.getvalue(),
    )
