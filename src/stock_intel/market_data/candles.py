"""NSE session boundaries, completed-candle tagging, 4H resampling, and SQLite caching."""

from datetime import datetime, time, timedelta
from zoneinfo import ZoneInfo

import pandas as pd
from sqlalchemy import select
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.orm import Session

from stock_intel.db.models import MarketFetchLog, OHLCVCandle
from stock_intel.market_data.base import DataStatus, MarketDataResult, Timeframe

IST = ZoneInfo("Asia/Kolkata")
NSE_OPEN_TIME = time(9, 15)
NSE_FOUR_HOUR_SPLIT = time(13, 15)
NSE_CLOSE_TIME = time(15, 30)

CANDLE_COLUMNS = [
    "timestamp",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "oi",
    "is_completed",
]


def parse_ist_timestamp(value: str | datetime) -> datetime:
    if isinstance(value, datetime):
        if value.tzinfo is None:
            return value.replace(tzinfo=IST)
        return value.astimezone(IST)
    dt = datetime.fromisoformat(value)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=IST)
    return dt.astimezone(IST)


def is_candle_completed(
    candle_start: datetime,
    timeframe: Timeframe,
    now_ist: datetime | None = None,
) -> bool:
    """Determine if an NSE candle has closed as of `now_ist`."""
    current = (now_ist or datetime.now(IST)).astimezone(IST)
    ts = parse_ist_timestamp(candle_start)
    candle_date = ts.date()
    current_date = current.date()

    if candle_date < current_date:
        return True
    if candle_date > current_date:
        return False

    if timeframe == "1d":
        return current.time() >= NSE_CLOSE_TIME

    # 4h NSE candles: 09:15-13:15 and 13:15-15:30
    bar_time = ts.time()
    if bar_time < NSE_FOUR_HOUR_SPLIT:
        bar_close = datetime.combine(candle_date, NSE_FOUR_HOUR_SPLIT, tzinfo=IST)
    else:
        bar_close = datetime.combine(candle_date, NSE_CLOSE_TIME, tzinfo=IST)
    return current >= bar_close


def tag_completed_candles(
    df: pd.DataFrame,
    timeframe: Timeframe,
    now_ist: datetime | None = None,
) -> pd.DataFrame:
    """Ensure chronological sort, deduplication, and `is_completed` flag."""
    if df.empty:
        return pd.DataFrame(columns=CANDLE_COLUMNS)

    out = df.copy()
    out["timestamp"] = pd.to_datetime(out["timestamp"], utc=False).apply(parse_ist_timestamp)
    out = out.drop_duplicates(subset=["timestamp"], keep="last").sort_values("timestamp").reset_index(drop=True)

    current = (now_ist or datetime.now(IST)).astimezone(IST)
    out["is_completed"] = out["timestamp"].apply(
        lambda ts: is_candle_completed(ts.to_pydatetime() if hasattr(ts, "to_pydatetime") else ts, timeframe, current)
    )
    for col in ("open", "high", "low", "close", "volume"):
        out[col] = pd.to_numeric(out[col], errors="coerce")
    if "oi" not in out.columns:
        out["oi"] = 0.0
    else:
        out["oi"] = pd.to_numeric(out["oi"], errors="coerce").fillna(0.0)
    return out[CANDLE_COLUMNS]


def resample_to_nse_4h(df_intraday: pd.DataFrame, now_ist: datetime | None = None) -> pd.DataFrame:
    """Resample sub-4h NSE bars into TradingView-aligned 4H session bars (09:15-13:15, 13:15-15:30 IST)."""
    if df_intraday.empty:
        return pd.DataFrame(columns=CANDLE_COLUMNS)

    work = df_intraday.copy()
    work["timestamp"] = pd.to_datetime(work["timestamp"]).apply(parse_ist_timestamp)
    work = work.sort_values("timestamp")

    def _bucket_start(ts: datetime) -> datetime:
        d = ts.date()
        t = ts.time()
        if t < NSE_FOUR_HOUR_SPLIT:
            return datetime.combine(d, NSE_OPEN_TIME, tzinfo=IST)
        return datetime.combine(d, NSE_FOUR_HOUR_SPLIT, tzinfo=IST)

    work["bucket"] = work["timestamp"].apply(
        lambda ts: _bucket_start(ts.to_pydatetime() if hasattr(ts, "to_pydatetime") else ts)
    )
    agg = (
        work.groupby("bucket", as_index=False)
        .agg(
            open=("open", "first"),
            high=("high", "max"),
            low=("low", "min"),
            close=("close", "last"),
            volume=("volume", "sum"),
            oi=("oi", "last") if "oi" in work.columns else ("volume", lambda _: 0.0),
        )
        .rename(columns={"bucket": "timestamp"})
    )
    return tag_completed_candles(agg, timeframe="4h", now_ist=now_ist)


def evaluate_data_freshness(
    latest_candle_ts: datetime | None,
    timeframe: Timeframe,
    now_ist: datetime | None = None,
) -> tuple[DataStatus, bool, str]:
    """Classify whether retrieved data is current, intraday_live, end_of_day, or delayed."""
    if latest_candle_ts is None:
        return "error", True, "No candles returned by market data provider."

    now = (now_ist or datetime.now(IST)).astimezone(IST)
    latest = parse_ist_timestamp(latest_candle_ts)
    latest_date = latest.date()
    today = now.date()

    is_weekday = now.weekday() < 5
    in_market_hours = is_weekday and (NSE_OPEN_TIME <= now.time() < NSE_CLOSE_TIME)
    after_close = is_weekday and (now.time() >= NSE_CLOSE_TIME)

    if latest_date == today:
        if in_market_hours:
            return (
                "intraday_live",
                False,
                f"Current intraday session data (latest bar {latest.isoformat()}).",
            )
        return (
            "end_of_day",
            False,
            f"Current trading day data up to {latest.isoformat()}.",
        )

    days_gap = (today - latest_date).days
    if days_gap < 0:
        return (
            "current",
            False,
            f"Latest bar timestamp {latest.isoformat()}.",
        )

    # Determine expected previous weekday (handles Monday -> Friday = 3 days)
    expected_prev_trading_gap = 3 if now.weekday() == 0 else (2 if now.weekday() == 6 else 1)

    if not is_weekday:
        if days_gap <= expected_prev_trading_gap:
            return (
                "current",
                False,
                f"Latest completed session data from {latest_date.isoformat()} (weekend/market closed).",
            )
        return (
            "delayed",
            True,
            f"Latest candle is from {latest.isoformat()} ({days_gap} days old).",
        )

    # Weekday before market open: previous trading day is current
    if now.time() < NSE_OPEN_TIME:
        if days_gap <= expected_prev_trading_gap:
            return (
                "current",
                False,
                f"Pre-market: latest completed session data from {latest_date.isoformat()}.",
            )
        return (
            "delayed",
            True,
            f"Latest candle is from {latest.isoformat()} ({days_gap} days old; possible market holiday or stale feed).",
        )

    # Weekday during market hours without today's bar
    if in_market_hours:
        return (
            "delayed",
            True,
            f"Market is open, but latest candle is from {latest.isoformat()} (possible NSE holiday or delayed feed).",
        )

    # Weekday after NSE close (15:30+ IST) without today's bar
    if after_close:
        return (
            "delayed",
            True,
            f"After market close, latest candle is still from {latest.isoformat()} (possible NSE holiday or missing EOD update).",
        )

    return (
        "current",
        False,
        f"Latest available candle: {latest.isoformat()}.",
    )


def upsert_candles(db: Session, result: MarketDataResult) -> int:
    """Persist OHLCV candles into SQLite idempotently."""
    if result.candles.empty:
        return 0

    rows = []
    for row in result.candles.itertuples(index=False):
        ts = parse_ist_timestamp(row.timestamp.to_pydatetime() if hasattr(row.timestamp, "to_pydatetime") else row.timestamp)
        rows.append(
            {
                "symbol": result.symbol,
                "exchange": result.exchange,
                "instrument_key": result.instrument_key,
                "timeframe": result.timeframe,
                "timestamp_ist": ts.isoformat(),
                "open": float(row.open),
                "high": float(row.high),
                "low": float(row.low),
                "close": float(row.close),
                "volume": float(row.volume),
                "oi": float(getattr(row, "oi", 0.0)),
                "is_completed": bool(row.is_completed),
                "provider": result.provider,
                "fetched_at": result.fetched_at,
            }
        )

    # SQLite supports bulk insert with ON CONFLICT DO UPDATE
    batch_size = 250
    for i in range(0, len(rows), batch_size):
        batch = rows[i : i + batch_size]
        stmt = sqlite_insert(OHLCVCandle).values(batch)
        stmt = stmt.on_conflict_do_update(
            index_elements=["symbol", "exchange", "timeframe", "timestamp_ist"],
            set_={
                "open": stmt.excluded.open,
                "high": stmt.excluded.high,
                "low": stmt.excluded.low,
                "close": stmt.excluded.close,
                "volume": stmt.excluded.volume,
                "oi": stmt.excluded.oi,
                "is_completed": stmt.excluded.is_completed,
                "provider": stmt.excluded.provider,
                "fetched_at": stmt.excluded.fetched_at,
                "instrument_key": stmt.excluded.instrument_key,
            },
        )
        db.execute(stmt)
    db.commit()
    return len(rows)


def load_cached_candles(
    db: Session,
    symbol: str,
    exchange: str,
    timeframe: Timeframe,
    completed_only: bool = False,
) -> pd.DataFrame:
    stmt = (
        select(OHLCVCandle)
        .where(
            OHLCVCandle.symbol == symbol.upper(),
            OHLCVCandle.exchange == exchange.upper(),
            OHLCVCandle.timeframe == timeframe,
        )
        .order_by(OHLCVCandle.timestamp_ist.asc())
    )
    if completed_only:
        stmt = stmt.where(OHLCVCandle.is_completed.is_(True))

    records = db.execute(stmt).scalars().all()
    if not records:
        return pd.DataFrame(columns=CANDLE_COLUMNS)

    data = [
        {
            "timestamp": parse_ist_timestamp(r.timestamp_ist),
            "open": r.open,
            "high": r.high,
            "low": r.low,
            "close": r.close,
            "volume": r.volume,
            "oi": r.oi,
            "is_completed": r.is_completed,
        }
        for r in records
    ]
    return pd.DataFrame(data, columns=CANDLE_COLUMNS)


def log_market_fetch(
    db: Session,
    *,
    symbol: str,
    exchange: str,
    timeframe: str,
    provider: str,
    status: str,
    candle_count: int = 0,
    latest_candle_timestamp: datetime | None = None,
    error_message: str | None = None,
) -> None:
    entry = MarketFetchLog(
        symbol=symbol.upper(),
        exchange=exchange.upper(),
        timeframe=timeframe,
        provider=provider,
        status=status,
        candle_count=candle_count,
        latest_candle_timestamp=latest_candle_timestamp.isoformat() if latest_candle_timestamp else None,
        error_message=error_message,
    )
    db.add(entry)
    db.commit()
