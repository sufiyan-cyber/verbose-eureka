"""Pydantic schemas for watchlist upload and validation."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


class ValidatedSymbolRow(BaseModel):
    row_number: int
    symbol: str
    company_name: str | None = None
    exchange: str = "NSE"
    tradingview_symbol: str | None = None
    category: str | None = None


class DuplicateSymbolInfo(BaseModel):
    row_number: int
    first_row_number: int
    symbol: str
    exchange: str


class InvalidRowError(BaseModel):
    row_number: int
    raw_symbol: str | None = None
    reason: str


class CSVParseResult(BaseModel):
    total_rows: int
    valid_rows: list[ValidatedSymbolRow]
    duplicates: list[DuplicateSymbolInfo]
    invalid_rows: list[InvalidRowError]


class WatchlistItemOut(BaseModel):
    id: int
    symbol: str
    company_name: str | None = None
    exchange: str
    tradingview_symbol: str | None = None
    category: str | None = None
    instrument_key: str | None = None

    model_config = {"from_attributes": True}


class WatchlistSummary(BaseModel):
    id: int
    name: str
    description: str | None = None
    is_active: bool
    item_count: int
    created_at: datetime
    updated_at: datetime


class WatchlistDetail(WatchlistSummary):
    items: list[WatchlistItemOut] = Field(default_factory=list)


class WatchlistUploadResponse(BaseModel):
    watchlist: WatchlistDetail
    mode: Literal["create", "replace", "update"]
    added_count: int
    updated_count: int
    skipped_duplicate_count: int
    invalid_row_count: int
    duplicates: list[DuplicateSymbolInfo] = Field(default_factory=list)
    invalid_rows: list[InvalidRowError] = Field(default_factory=list)
