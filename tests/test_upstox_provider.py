"""Phase 1 tests: Upstox v3 provider, instrument resolution, chunking, and strict error handling."""

import gzip
import json
from datetime import date, datetime
from pathlib import Path

import httpx
import pytest
from sqlalchemy.orm import Session

from stock_intel.market_data.base import MarketDataError
from stock_intel.market_data.candles import IST
from stock_intel.market_data.upstox import UpstoxProvider


def _mock_instruments_gz() -> bytes:
    records = [
        {
            "segment": "NSE_EQ",
            "instrument_type": "EQ",
            "trading_symbol": "RELIANCE",
            "name": "RELIANCE INDUSTRIES LTD",
            "isin": "INE002A01018",
            "instrument_key": "NSE_EQ|INE002A01018",
        },
        {
            "segment": "NSE_INDEX",
            "instrument_type": "INDEX",
            "trading_symbol": "NIFTY 500",
            "name": "Nifty 500",
            "instrument_key": "NSE_INDEX|Nifty 500",
        },
    ]
    return gzip.compress(json.dumps(records).encode("utf-8"))


def test_upstox_4h_quarterly_chunking_and_intraday_merge(tmp_path: Path, db_session: Session) -> None:
    requested_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        requested_urls.append(url)
        if "NSE.json.gz" in url:
            return httpx.Response(200, content=_mock_instruments_gz())
        if "/historical-candle/intraday/" in url:
            return httpx.Response(
                200,
                json={
                    "status": "success",
                    "data": {
                        "candles": [
                            ["2026-12-14T13:15:00+05:30", 1310, 1320, 1308, 1315, 250000, 0],
                            ["2026-12-14T09:15:00+05:30", 1300, 1312, 1298, 1310, 400000, 0],
                        ]
                    },
                },
            )
        if "/historical-candle/" in url:
            # Return distinct candle per chunk based on to_date in URL
            parts = url.split("/")
            to_dt = parts[-2]
            return httpx.Response(
                200,
                json={
                    "status": "success",
                    "data": {
                        "candles": [
                            [f"{to_dt}T09:15:00+05:30", 1250, 1265, 1245, 1260, 300000, 0],
                        ]
                    },
                },
            )
        return httpx.Response(404, json={"status": "error"})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    provider = UpstoxProvider(
        access_token="test-token-123",
        cache_dir=tmp_path / "cache",
        db=db_session,
        http_client=client,
    )

    now_ist = datetime(2026, 12, 14, 14, 0, tzinfo=IST)
    res = provider.fetch_ohlcv(
        symbol="RELIANCE",
        exchange="NSE",
        timeframe="4h",
        start_date=date(2025, 12, 14),
        end_date=date(2026, 12, 14),
        include_intraday=True,
        now_ist=now_ist,
    )

    # 365 days at 85-day chunks => 5 historical chunks + 1 intraday + 1 instrument master
    hist_calls = [u for u in requested_urls if "/historical-candle/NSE_EQ" in u]
    assert len(hist_calls) == 5
    assert res.instrument_key == "NSE_EQ|INE002A01018"
    assert res.data_status == "intraday_live"
    assert res.is_delayed is False
    assert res.candles["timestamp"].is_monotonic_increasing
    # 13:15 bar at 14:00 IST is incomplete; earlier bars are completed
    assert bool(res.candles.iloc[-1]["is_completed"]) is False
    assert bool(res.candles.iloc[-2]["is_completed"]) is True

    # Nifty 500 index resolution works too
    idx = provider.resolve_instrument("NIFTY 500", "NSE")
    assert idx.instrument_key == "NSE_INDEX|Nifty 500"


def test_upstox_missing_token_raises_error_never_fabricates(tmp_path: Path, db_session: Session) -> None:
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    (cache_dir / "upstox_NSE.json.gz").write_bytes(_mock_instruments_gz())

    provider = UpstoxProvider(access_token="", cache_dir=cache_dir, db=db_session)
    with pytest.raises(MarketDataError, match="UPSTOX_ACCESS_TOKEN is not configured"):
        provider.fetch_ohlcv("RELIANCE", "NSE", "1d")


def test_upstox_http_401_raises_explicit_error(tmp_path: Path, db_session: Session) -> None:
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    (cache_dir / "upstox_NSE.json.gz").write_bytes(_mock_instruments_gz())

    def fail_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"status": "error", "errors": [{"message": "Invalid token"}]})

    client = httpx.Client(transport=httpx.MockTransport(fail_handler))
    provider = UpstoxProvider(
        access_token="expired-token",
        cache_dir=cache_dir,
        db=db_session,
        http_client=client,
    )
    with pytest.raises(MarketDataError, match="HTTP 401"):
        provider.fetch_ohlcv("RELIANCE", "NSE", "1d")
