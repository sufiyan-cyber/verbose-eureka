"""Integration tests for FastAPI Phase 1 & Phase 2 endpoints."""

from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker

from stock_intel.api.dependencies import get_provider
from stock_intel.api.main import create_app
from stock_intel.db.database import Base, _configure_sqlite_pragmas, get_db
from stock_intel.market_data.base import InstrumentInfo, MarketDataError, MarketDataProvider, MarketDataResult
from stock_intel.market_data.candles import IST


class _StubMarketDataProvider(MarketDataProvider):
    provider_name = "upstox"

    def supports_timeframe(self, timeframe: str) -> bool:
        return timeframe in {"4h", "1d"}

    def resolve_instrument(self, symbol: str, exchange: str = "NSE") -> InstrumentInfo:
        return InstrumentInfo(
            symbol=symbol.upper(),
            exchange=exchange.upper(),
            instrument_key=f"NSE_EQ|{symbol.upper()}",
            provider="upstox",
        )

    def fetch_ohlcv(
        self,
        symbol: str,
        exchange: str = "NSE",
        timeframe: str = "4h",
        start_date=None,
        end_date=None,
        include_intraday: bool = True,
    ) -> MarketDataResult:
        sym = symbol.upper()
        if sym == "BADSYM":
            raise MarketDataError("Symbol not found on Upstox.", symbol=sym, provider="upstox", status_code=404)

        now = datetime(2026, 12, 14, 16, 0, tzinfo=IST)
        base_dt = now - timedelta(days=90)
        rows = []
        price = 100.0
        for i in range(80):
            if sym == "NIFTY 500":
                price *= 1.001
                vol = 1_000_000.0
            elif sym == "RELIANCE":
                price *= 0.997 if i < 77 else 1.035
                vol = 150_000.0 if i < 77 else 600_000.0
            else:
                price *= 0.998
                vol = 100_000.0
            ts = base_dt + timedelta(days=i)
            rows.append(
                {
                    "timestamp": ts,
                    "open": price * 0.995,
                    "high": price * 1.005,
                    "low": price * 0.99,
                    "close": price,
                    "volume": vol,
                    "oi": 0.0,
                    "is_completed": True,
                }
            )
        df = pd.DataFrame(rows)
        return MarketDataResult(
            symbol=sym,
            exchange=exchange.upper(),
            instrument_key=f"NSE_EQ|{sym}",
            timeframe=timeframe,
            provider="upstox",
            candles=df,
            fetched_at=now,
            latest_candle_timestamp=df.iloc[-1]["timestamp"],
            data_status="end_of_day",
            is_delayed=False,
            freshness_note="Test EOD data",
            completed_candle_count=len(df),
            total_candle_count=len(df),
        )


def test_api_upload_fetch_and_scan_flow(tmp_path: Path) -> None:
    db_file = tmp_path / "api_test.db"
    engine = create_engine(f"sqlite:///{db_file}", connect_args={"check_same_thread": False}, future=True)
    event.listen(engine, "connect", _configure_sqlite_pragmas)
    from stock_intel.db import models  # noqa: F401

    Base.metadata.create_all(bind=engine)
    TestSession = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)

    def override_db():
        s = TestSession()
        try:
            yield s
        finally:
            s.close()

    app = create_app()
    app.dependency_overrides[get_db] = override_db
    app.dependency_overrides[get_provider] = lambda: _StubMarketDataProvider()

    with TestClient(app) as client:
        # 1. Health check
        h = client.get("/health")
        assert h.status_code == 200
        assert h.json()["auto_trade_execution"] is False

        # 2. Upload CSV with RELIANCE, TCS, and BADSYM
        csv_bytes = (
            "Symbol,Company Name,Category\n"
            "RELIANCE,Reliance Industries,Energy\n"
            "TCS,TCS Ltd,IT\n"
            "BADSYM,Bad Symbol,Test\n"
        ).encode("utf-8")
        up = client.post(
            "/api/watchlists/upload",
            data={"name": "Integration Watchlist", "mode": "create"},
            files={"file": ("watchlist.csv", csv_bytes, "text/csv")},
        )
        assert up.status_code == 200
        wl_id = up.json()["watchlist"]["id"]

        # 3. Scan watchlist: RELIANCE & TCS succeed, BADSYM reports failure without crashing
        scan = client.post(
            f"/api/technical/scan/{wl_id}",
            json={"timeframe": "1d", "refresh_market_data": True, "only_completed_candles": True},
        )
        assert scan.status_code == 200
        body = scan.json()
        assert body["total_symbols"] == 3
        assert body["succeeded_count"] == 2
        assert body["failed_count"] == 1
        assert body["failures"][0]["symbol"] == "BADSYM"
        assert body["results"][0]["symbol"] == "RELIANCE"
        assert body["results"][0]["score"]["total_score"] > body["results"][1]["score"]["total_score"]

        # 4. Cached market-data endpoint works after scan persisted candles
        cached = client.get("/api/market-data/RELIANCE?exchange=NSE&timeframe=1d")
        assert cached.status_code == 200
        assert cached.json()["total_candle_count"] == 80

    engine.dispose()
