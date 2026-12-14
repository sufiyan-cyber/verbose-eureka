"""HTTP client used by the Streamlit frontend to communicate with FastAPI (never holds brokerage/AI secrets)."""

import os
from typing import Any

import httpx


class BackendClient:
    def __init__(self, base_url: str | None = None) -> None:
        self.base_url = (base_url or os.getenv("BACKEND_URL", "http://127.0.0.1:8000")).rstrip("/")
        user = os.getenv("DASHBOARD_USERNAME", "")
        pwd = os.getenv("DASHBOARD_PASSWORD", "")
        self._auth = (user, pwd) if (user and pwd) else None

    def _client(self, timeout: float = 30.0) -> httpx.Client:
        return httpx.Client(timeout=timeout, auth=self._auth)

    @staticmethod
    def _raise_for_api_error(resp: httpx.Response) -> None:
        if resp.status_code >= 400:
            try:
                detail = resp.json().get("detail", resp.text)
            except Exception:
                detail = resp.text
            raise RuntimeError(str(detail))

    def health(self) -> dict[str, Any]:
        with self._client(10.0) as client:
            resp = client.get(f"{self.base_url}/health")
            self._raise_for_api_error(resp)
            return resp.json()

    def dashboard_summary(self) -> dict[str, Any]:
        with self._client(15.0) as client:
            resp = client.get(f"{self.base_url}/api/dashboard/summary")
            self._raise_for_api_error(resp)
            return resp.json()

    def list_watchlists(self) -> list[dict[str, Any]]:
        with self._client(15.0) as client:
            resp = client.get(f"{self.base_url}/api/watchlists")
            self._raise_for_api_error(resp)
            return resp.json()

    def get_watchlist(self, watchlist_id: int) -> dict[str, Any]:
        with self._client(15.0) as client:
            resp = client.get(f"{self.base_url}/api/watchlists/{watchlist_id}")
            self._raise_for_api_error(resp)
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
        with self._client(30.0) as client:
            resp = client.post(
                f"{self.base_url}/api/watchlists/upload",
                data={"name": name, "mode": mode, "description": description},
                files={"file": (filename, file_bytes, "text/csv")},
            )
            self._raise_for_api_error(resp)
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
        with self._client(60.0) as client:
            resp = client.post(
                f"{self.base_url}/api/technical/analyze/{symbol}",
                json={
                    "exchange": exchange,
                    "timeframe": timeframe,
                    "refresh_market_data": refresh_market_data,
                    "only_completed_candles": only_completed_candles,
                },
            )
            self._raise_for_api_error(resp)
            return resp.json()

    def scan_watchlist(
        self,
        *,
        watchlist_id: int,
        timeframe: str = "4h",
        refresh_market_data: bool = False,
        only_completed_candles: bool = True,
    ) -> dict[str, Any]:
        with self._client(180.0) as client:
            resp = client.post(
                f"{self.base_url}/api/technical/scan/{watchlist_id}",
                json={
                    "timeframe": timeframe,
                    "refresh_market_data": refresh_market_data,
                    "only_completed_candles": only_completed_candles,
                },
            )
            self._raise_for_api_error(resp)
            return resp.json()

    def validate_tradingview_csv(
        self,
        *,
        filename: str,
        file_bytes: bytes,
        symbol: str,
        timeframe: str = "4h",
        ema_period: int = 50,
    ) -> dict[str, Any]:
        with self._client(30.0) as client:
            resp = client.post(
                f"{self.base_url}/api/technical/validate-tv-csv",
                data={"symbol": symbol, "timeframe": timeframe, "ema_period": str(ema_period)},
                files={"file": (filename, file_bytes, "text/csv")},
            )
            self._raise_for_api_error(resp)
            return resp.json()

    def generate_ai_research(
        self,
        *,
        symbol: str,
        technical_snapshot: dict[str, Any],
        fundamental_summary: dict[str, Any] | None = None,
        news_items: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        with self._client(60.0) as client:
            resp = client.post(
                f"{self.base_url}/api/ai/research/{symbol}",
                json={
                    "technical_snapshot": technical_snapshot,
                    "fundamental_summary": fundamental_summary,
                    "news_items": news_items,
                },
            )
            self._raise_for_api_error(resp)
            return resp.json()

    def list_bac_reports(self) -> list[dict[str, Any]]:
        with self._client(15.0) as client:
            resp = client.get(f"{self.base_url}/api/bac/reports")
            self._raise_for_api_error(resp)
            return resp.json()

    def get_bac_report(self, report_id: str) -> dict[str, Any]:
        with self._client(20.0) as client:
            resp = client.get(f"{self.base_url}/api/bac/reports/{report_id}")
            self._raise_for_api_error(resp)
            return resp.json()

    def run_bac_scan(self, payload: dict[str, Any]) -> dict[str, Any]:
        with self._client(120.0) as client:
            resp = client.post(f"{self.base_url}/api/bac/run", json=payload)
            self._raise_for_api_error(resp)
            return resp.json()

    def refresh_news(self) -> dict[str, Any]:
        with self._client(60.0) as client:
            resp = client.post(f"{self.base_url}/api/news/refresh")
            self._raise_for_api_error(resp)
            return resp.json()

    def list_news(
        self,
        *,
        category: str | None = None,
        sentiment: str | None = None,
        macro_only: bool = False,
        min_impact: float = 0.0,
        search: str = "",
    ) -> dict[str, Any]:
        params: dict[str, Any] = {
            "macro_only": macro_only,
            "min_impact": min_impact,
        }
        if category and category != "All":
            params["category"] = category
        if sentiment and sentiment != "All":
            params["sentiment"] = sentiment
        if search.strip():
            params["search"] = search.strip()
        with self._client(20.0) as client:
            resp = client.get(f"{self.base_url}/api/news", params=params)
            self._raise_for_api_error(resp)
            return resp.json()

    def get_stock_news(self, symbol: str, company_name: str | None = None) -> list[dict[str, Any]]:
        params: dict[str, Any] = {}
        if company_name:
            params["company_name"] = company_name
        with self._client(15.0) as client:
            resp = client.get(f"{self.base_url}/api/news/stock/{symbol}", params=params)
            self._raise_for_api_error(resp)
            return resp.json()

    def explain_news_article(self, article_id: int) -> dict[str, Any]:
        with self._client(45.0) as client:
            resp = client.post(f"{self.base_url}/api/news/{article_id}/explain")
            self._raise_for_api_error(resp)
            return resp.json()

    def list_fundamentals(self, min_roe: float = 15.0, min_roce: float = 15.0, max_de: float = 0.8) -> list[dict[str, Any]]:
        with self._client(15.0) as client:
            resp = client.get(
                f"{self.base_url}/api/fundamentals",
                params={"min_roe": min_roe, "min_roce": min_roce, "max_de": max_de},
            )
            self._raise_for_api_error(resp)
            return resp.json()

    def get_fundamentals(self, symbol: str) -> dict[str, Any] | None:
        with self._client(15.0) as client:
            resp = client.get(f"{self.base_url}/api/fundamentals/{symbol}")
            if resp.status_code == 404:
                return None
            self._raise_for_api_error(resp)
            return resp.json()

    def upload_fundamentals_csv(self, filename: str, file_bytes: bytes) -> list[dict[str, Any]]:
        with self._client(30.0) as client:
            resp = client.post(
                f"{self.base_url}/api/fundamentals/upload-csv",
                files={"file": (filename, file_bytes, "text/csv")},
            )
            self._raise_for_api_error(resp)
            return resp.json()

    def run_backtest(self, symbol: str, payload: dict[str, Any]) -> dict[str, Any]:
        with self._client(60.0) as client:
            resp = client.post(f"{self.base_url}/api/backtest/{symbol}", json=payload)
            self._raise_for_api_error(resp)
            return resp.json()

    def get_settings(self) -> dict[str, Any]:
        with self._client(10.0) as client:
            resp = client.get(f"{self.base_url}/api/settings")
            self._raise_for_api_error(resp)
            return resp.json()

    def update_settings(self, payload: dict[str, Any]) -> dict[str, Any]:
        with self._client(10.0) as client:
            resp = client.put(f"{self.base_url}/api/settings", json=payload)
            self._raise_for_api_error(resp)
            return resp.json()
