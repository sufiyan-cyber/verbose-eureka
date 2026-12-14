"""HTTP client used by the Streamlit frontend to talk to FastAPI (never holds brokerage secrets)."""

import os
from typing import Any

import httpx


class BackendClient:
    def __init__(self, base_url: str | None = None) -> None:
        self.base_url = (base_url or os.getenv("BACKEND_URL", "http://127.0.0.1:8000")).rstrip("/")

    def health(self) -> dict[str, Any]:
        with httpx.Client(timeout=10.0) as client:
            resp = client.get(f"{self.base_url}/health")
            resp.raise_for_status()
            return resp.json()

    def list_watchlists(self) -> list[dict[str, Any]]:
        with httpx.Client(timeout=15.0) as client:
            resp = client.get(f"{self.base_url}/api/watchlists")
            resp.raise_for_status()
            return resp.json()

    def get_watchlist(self, watchlist_id: int) -> dict[str, Any]:
        with httpx.Client(timeout=15.0) as client:
            resp = client.get(f"{self.base_url}/api/watchlists/{watchlist_id}")
            resp.raise_for_status()
            return resp.json()

    def upload_watchlist(
        self,
        *,
        filename: str,
        file_bytes: bytes,
        name: str,
        mode: str = "replace",
        description: str = "",
    ) -> dict[str, Any]:
        with httpx.Client(timeout=30.0) as client:
            resp = client.post(
                f"{self.base_url}/api/watchlists/upload",
                data={"name": name, "mode": mode, "description": description},
                files={"file": (filename, file_bytes, "text/csv")},
            )
            if resp.status_code >= 400:
                raise RuntimeError(resp.json().get("detail", resp.text))
            return resp.json()

    def fetch_market_data(
        self,
        *,
        symbol: str,
        exchange: str = "NSE",
        timeframe: str = "4h",
        lookback_days: int = 365,
    ) -> dict[str, Any]:
        with httpx.Client(timeout=60.0) as client:
            resp = client.post(
                f"{self.base_url}/api/market-data/fetch",
                json={
                    "symbol": symbol,
                    "exchange": exchange,
                    "timeframe": timeframe,
                    "lookback_days": lookback_days,
                    "include_intraday": True,
                },
            )
            if resp.status_code >= 400:
                raise RuntimeError(resp.json().get("detail", resp.text))
            return resp.json()

    def analyze_symbol(
        self,
        *,
        symbol: str,
        exchange: str = "NSE",
        timeframe: str = "4h",
        refresh_market_data: bool = False,
        only_completed_candles: bool = True,
    ) -> dict[str, Any]:
        with httpx.Client(timeout=60.0) as client:
            resp = client.post(
                f"{self.base_url}/api/technical/analyze/{symbol}",
                json={
                    "exchange": exchange,
                    "timeframe": timeframe,
                    "refresh_market_data": refresh_market_data,
                    "only_completed_candles": only_completed_candles,
                },
            )
            if resp.status_code >= 400:
                raise RuntimeError(resp.json().get("detail", resp.text))
            return resp.json()

    def scan_watchlist(
        self,
        *,
        watchlist_id: int,
        timeframe: str = "4h",
        refresh_market_data: bool = False,
        only_completed_candles: bool = True,
    ) -> dict[str, Any]:
        with httpx.Client(timeout=180.0) as client:
            resp = client.post(
                f"{self.base_url}/api/technical/scan/{watchlist_id}",
                json={
                    "timeframe": timeframe,
                    "refresh_market_data": refresh_market_data,
                    "only_completed_candles": only_completed_candles,
                },
            )
            if resp.status_code >= 400:
                raise RuntimeError(resp.json().get("detail", resp.text))
            return resp.json()
