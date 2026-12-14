"""Upstox API v3 MarketDataProvider implementation."""

import logging
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from urllib.parse import quote

import httpx
import pandas as pd
from sqlalchemy.orm import Session

from stock_intel.market_data.base import (
    InstrumentInfo,
    MarketDataError,
    MarketDataProvider,
    MarketDataResult,
    Timeframe,
)
from stock_intel.market_data.candles import (
    CANDLE_COLUMNS,
    IST,
    evaluate_data_freshness,
    parse_ist_timestamp,
    tag_completed_candles,
)
from stock_intel.market_data.instruments import UpstoxInstrumentStore

logger = logging.getLogger(__name__)

UPSTOX_API_BASE = "https://api.upstox.com/v3"

# Upstox v3 limits hours requests to 1 quarter (~90 days) per call.
MAX_DAYS_PER_4H_CHUNK = 85


class UpstoxProvider(MarketDataProvider):
    """Official Upstox REST API v3 market data adapter."""

    provider_name = "upstox"

    def __init__(
        self,
        access_token: str,
        cache_dir: Path,
        db: Session | None = None,
        http_client: httpx.Client | None = None,
        instrument_store: UpstoxInstrumentStore | None = None,
    ) -> None:
        self.access_token = (access_token or "").strip()
        self.db = db
        self._http_client = http_client
        self.instrument_store = instrument_store or UpstoxInstrumentStore(
            cache_dir=cache_dir,
            db=db,
            http_client=http_client,
        )

    def supports_timeframe(self, timeframe: str) -> bool:
        return timeframe in {"4h", "1d"}

    def resolve_instrument(self, symbol: str, exchange: str = "NSE") -> InstrumentInfo:
        return self.instrument_store.resolve(symbol=symbol, exchange=exchange)

    def _headers(self) -> dict[str, str]:
        if not self.access_token:
            raise MarketDataError(
                "Upstox token is not configured. Set UPSTOX_ACCESS_TOKEN or UPSTOX_ANALYTICS_TOKEN in .env.",
                provider=self.provider_name,
                status_code=401,
            )
        return {
            "Accept": "application/json",
            "Authorization": f"Bearer {self.access_token}",
        }

    def _request_json(
        self,
        url: str,
        *,
        symbol: str,
        exchange: str,
        max_retries: int = 2,
    ) -> dict:
        headers = self._headers()
        resp: httpx.Response | None = None
        last_exc: Exception | None = None

        for attempt in range(max_retries + 1):
            try:
                if self._http_client is not None:
                    resp = self._http_client.get(url, headers=headers, timeout=30.0)
                else:
                    with httpx.Client(timeout=30.0) as client:
                        resp = client.get(url, headers=headers)
            except httpx.HTTPError as exc:
                last_exc = exc
                if attempt < max_retries:
                    time.sleep(0.35 * (2**attempt))
                    continue
                raise MarketDataError(
                    f"Network error contacting Upstox API: {exc}",
                    symbol=symbol,
                    exchange=exchange,
                    provider=self.provider_name,
                ) from exc

            if resp.status_code in (429, 502, 503) and attempt < max_retries:
                time.sleep(0.5 * (2**attempt))
                continue
            break

        assert resp is not None
        if resp.status_code in (401, 403):
            raise MarketDataError(
                f"Upstox authentication failed (HTTP {resp.status_code}). Refresh UPSTOX_ACCESS_TOKEN / UPSTOX_ANALYTICS_TOKEN.",
                symbol=symbol,
                exchange=exchange,
                provider=self.provider_name,
                status_code=resp.status_code,
            )
        if resp.status_code == 429:
            raise MarketDataError(
                "Upstox API rate limit exceeded (HTTP 429). Retry after a short delay.",
                symbol=symbol,
                exchange=exchange,
                provider=self.provider_name,
                status_code=429,
            )
        if resp.status_code >= 400:
            detail = resp.text[:300]
            raise MarketDataError(
                f"Upstox API error (HTTP {resp.status_code}): {detail}",
                symbol=symbol,
                exchange=exchange,
                provider=self.provider_name,
                status_code=resp.status_code,
            )

        payload = resp.json()
        if payload.get("status") != "success":
            raise MarketDataError(
                f"Upstox API returned non-success status: {payload}",
                symbol=symbol,
                exchange=exchange,
                provider=self.provider_name,
                status_code=resp.status_code,
            )
        return payload

    @staticmethod
    def _parse_candles_payload(payload: dict) -> list[dict]:
        raw_candles = (payload.get("data") or {}).get("candles") or []
        parsed = []
        for item in raw_candles:
            if len(item) < 6:
                continue
            parsed.append(
                {
                    "timestamp": parse_ist_timestamp(item[0]),
                    "open": float(item[1]),
                    "high": float(item[2]),
                    "low": float(item[3]),
                    "close": float(item[4]),
                    "volume": float(item[5]),
                    "oi": float(item[6]) if len(item) > 6 else 0.0,
                }
            )
        return parsed

    @staticmethod
    def _build_date_chunks(start_date: date, end_date: date, timeframe: Timeframe) -> list[tuple[date, date]]:
        if timeframe == "1d":
            return [(start_date, end_date)]
        chunks: list[tuple[date, date]] = []
        cursor = start_date
        while cursor <= end_date:
            chunk_end = min(cursor + timedelta(days=MAX_DAYS_PER_4H_CHUNK - 1), end_date)
            chunks.append((cursor, chunk_end))
            cursor = chunk_end + timedelta(days=1)
        return chunks

    def fetch_ohlcv(
        self,
        symbol: str,
        exchange: str = "NSE",
        timeframe: Timeframe = "4h",
        start_date: date | None = None,
        end_date: date | None = None,
        include_intraday: bool = True,
        now_ist: datetime | None = None,
    ) -> MarketDataResult:
        if not self.supports_timeframe(timeframe):
            raise MarketDataError(
                f"Unsupported timeframe '{timeframe}' for UpstoxProvider. Use '4h' or '1d'.",
                symbol=symbol,
                exchange=exchange,
                provider=self.provider_name,
            )

        now = (now_ist or datetime.now(IST)).astimezone(IST)
        to_dt = end_date or now.date()
        from_dt = start_date or (to_dt - timedelta(days=365))
        if from_dt > to_dt:
            raise MarketDataError(
                f"Invalid date range: start_date ({from_dt}) > end_date ({to_dt}).",
                symbol=symbol,
                exchange=exchange,
                provider=self.provider_name,
            )

        instrument = self.resolve_instrument(symbol=symbol, exchange=exchange)
        encoded_key = quote(instrument.instrument_key, safe="")

        unit, interval = ("hours", 4) if timeframe == "4h" else ("days", 1)
        all_rows: list[dict] = []
        warnings: list[str] = []

        for chunk_start, chunk_end in self._build_date_chunks(from_dt, to_dt, timeframe):
            url = (
                f"{UPSTOX_API_BASE}/historical-candle/"
                f"{encoded_key}/{unit}/{interval}/{chunk_end.isoformat()}/{chunk_start.isoformat()}"
            )
            payload = self._request_json(url, symbol=instrument.symbol, exchange=instrument.exchange)
            all_rows.extend(self._parse_candles_payload(payload))

        if include_intraday and to_dt >= now.date():
            intraday_url = f"{UPSTOX_API_BASE}/historical-candle/intraday/{encoded_key}/{unit}/{interval}"
            try:
                intraday_payload = self._request_json(
                    intraday_url, symbol=instrument.symbol, exchange=instrument.exchange
                )
                all_rows.extend(self._parse_candles_payload(intraday_payload))
            except MarketDataError as exc:
                # Propagate auth/rate-limit errors; only warn if intraday endpoint is unavailable off-hours
                if exc.status_code in (401, 403, 429):
                    raise
                warnings.append(f"Intraday endpoint unavailable: {exc.message}")

        if not all_rows:
            raise MarketDataError(
                f"Upstox returned zero {timeframe} candles for {instrument.symbol} ({from_dt} to {to_dt}).",
                symbol=instrument.symbol,
                exchange=instrument.exchange,
                provider=self.provider_name,
            )

        raw_df = pd.DataFrame(all_rows)
        candles_df = tag_completed_candles(raw_df, timeframe=timeframe, now_ist=now)

        latest_ts: datetime | None = None
        if not candles_df.empty:
            ts_val = candles_df["timestamp"].iloc[-1]
            latest_ts = ts_val.to_pydatetime() if hasattr(ts_val, "to_pydatetime") else ts_val

        data_status, is_delayed, freshness_note = evaluate_data_freshness(
            latest_candle_ts=latest_ts,
            timeframe=timeframe,
            now_ist=now,
        )

        completed_count = int(candles_df["is_completed"].sum()) if not candles_df.empty else 0

        return MarketDataResult(
            symbol=instrument.symbol,
            exchange=instrument.exchange,
            instrument_key=instrument.instrument_key,
            timeframe=timeframe,
            provider=self.provider_name,
            candles=candles_df,
            fetched_at=now,
            latest_candle_timestamp=latest_ts,
            data_status=data_status,
            is_delayed=is_delayed,
            freshness_note=freshness_note,
            completed_candle_count=completed_count,
            total_candle_count=len(candles_df),
            warnings=warnings,
        )
