"""Base contracts, exceptions, and result types for market data providers."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Literal

import pandas as pd

Timeframe = Literal["4h", "1d"]
DataStatus = Literal["current", "intraday_live", "end_of_day", "delayed", "error"]


class MarketDataError(Exception):
    """Raised when market data or instrument resolution fails. Never fabricate fallback data."""

    def __init__(
        self,
        message: str,
        *,
        symbol: str = "",
        exchange: str = "NSE",
        provider: str = "",
        status_code: int | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.symbol = symbol
        self.exchange = exchange
        self.provider = provider
        self.status_code = status_code


@dataclass(frozen=True)
class InstrumentInfo:
    symbol: str
    exchange: str
    instrument_key: str
    provider: str
    isin: str | None = None
    company_name: str | None = None
    segment: str | None = None
    instrument_type: str | None = None


@dataclass
class MarketDataResult:
    symbol: str
    exchange: str
    instrument_key: str
    timeframe: Timeframe
    provider: str
    candles: pd.DataFrame
    fetched_at: datetime
    latest_candle_timestamp: datetime | None
    data_status: DataStatus
    is_delayed: bool
    freshness_note: str
    completed_candle_count: int = 0
    total_candle_count: int = 0
    warnings: list[str] = field(default_factory=list)


class MarketDataProvider(ABC):
    """Abstract provider interface so Upstox, Zerodha Kite, etc. are interchangeable."""

    provider_name: str

    @abstractmethod
    def supports_timeframe(self, timeframe: str) -> bool:
        """Return True if this provider supports the requested timeframe."""

    @abstractmethod
    def resolve_instrument(self, symbol: str, exchange: str = "NSE") -> InstrumentInfo:
        """Resolve an NSE/BSE trading symbol into a provider-specific instrument key."""

    @abstractmethod
    def fetch_ohlcv(
        self,
        symbol: str,
        exchange: str = "NSE",
        timeframe: Timeframe = "4h",
        start_date: date | None = None,
        end_date: date | None = None,
        include_intraday: bool = True,
    ) -> MarketDataResult:
        """Retrieve chronological OHLCV candles and freshness metadata."""
