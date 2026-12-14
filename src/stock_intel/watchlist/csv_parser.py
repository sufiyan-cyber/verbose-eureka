"""CSV parsing and NSE/BSE symbol validation."""

import csv
import io
import re

from stock_intel.watchlist.schemas import (
    CSVParseResult,
    DuplicateSymbolInfo,
    InvalidRowError,
    ValidatedSymbolRow,
)

# NSE symbols can contain letters, digits, '&' (e.g. M&M), and '-' (e.g. BAJAJ-AUTO)
SYMBOL_PATTERN = re.compile(r"^[A-Z0-9][A-Z0-9&-]{0,29}$")
SUPPORTED_EXCHANGES = {"NSE", "BSE"}

HEADER_ALIASES: dict[str, str] = {
    "symbol": "symbol",
    "stock": "symbol",
    "stock symbol": "symbol",
    "ticker": "symbol",
    "nse symbol": "symbol",
    "company name": "company_name",
    "company": "company_name",
    "name": "company_name",
    "company_name": "company_name",
    "exchange": "exchange",
    "exch": "exchange",
    "tradingview symbol": "tradingview_symbol",
    "tradingview_symbol": "tradingview_symbol",
    "tv symbol": "tradingview_symbol",
    "tv_symbol": "tradingview_symbol",
    "category": "category",
    "sector": "category",
    "group": "category",
}


def _normalize_header(header: str) -> str:
    cleaned = header.strip().lstrip("\ufeff").lower()
    cleaned = re.sub(r"\s+", " ", cleaned.replace("_", " "))
    return HEADER_ALIASES.get(cleaned, HEADER_ALIASES.get(header.strip().lower(), ""))


def _normalize_symbol_and_exchange(raw_symbol: str, raw_exchange: str | None) -> tuple[str, str]:
    sym = raw_symbol.strip().upper()
    exch = (raw_exchange or "").strip().upper()

    if ":" in sym:
        prefix, rest = sym.split(":", 1)
        if prefix in SUPPORTED_EXCHANGES:
            if not exch:
                exch = prefix
            sym = rest.strip()

    if sym.endswith(".NS"):
        if not exch:
            exch = "NSE"
        sym = sym[:-3]
    elif sym.endswith(".BO"):
        if not exch:
            exch = "BSE"
        sym = sym[:-3]

    if not exch:
        exch = "NSE"

    return sym, exch


def parse_watchlist_csv(csv_bytes: bytes, default_exchange: str = "NSE") -> CSVParseResult:
    """Parse uploaded CSV bytes, validate symbols, and detect duplicates."""
    try:
        text = csv_bytes.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = csv_bytes.decode("latin-1")

    reader = csv.reader(io.StringIO(text))
    rows = list(reader)
    if not rows:
        raise ValueError("Uploaded CSV is empty.")

    raw_headers = rows[0]
    col_map: dict[int, str] = {}
    for idx, h in enumerate(raw_headers):
        canonical = _normalize_header(h)
        if canonical and canonical not in col_map.values():
            col_map[idx] = canonical

    if "symbol" not in col_map.values():
        raise ValueError(
            "CSV must include a 'Symbol' column (found headers: "
            + ", ".join(h.strip() for h in raw_headers)
            + ")."
        )

    valid_rows: list[ValidatedSymbolRow] = []
    duplicates: list[DuplicateSymbolInfo] = []
    invalid_rows: list[InvalidRowError] = []
    seen: dict[tuple[str, str], int] = {}

    total_data_rows = 0
    for row_idx, raw_row in enumerate(rows[1:], start=2):
        # Skip completely blank lines
        if not any(cell.strip() for cell in raw_row):
            continue
        total_data_rows += 1

        record: dict[str, str | None] = {}
        for col_idx, field_name in col_map.items():
            val = raw_row[col_idx].strip() if col_idx < len(raw_row) else ""
            record[field_name] = val or None

        raw_symbol = record.get("symbol") or ""
        if not raw_symbol:
            invalid_rows.append(
                InvalidRowError(row_number=row_idx, raw_symbol=None, reason="Missing Symbol")
            )
            continue

        symbol, exchange = _normalize_symbol_and_exchange(
            raw_symbol, record.get("exchange") or default_exchange
        )

        if exchange not in SUPPORTED_EXCHANGES:
            invalid_rows.append(
                InvalidRowError(
                    row_number=row_idx,
                    raw_symbol=raw_symbol,
                    reason=f"Unsupported exchange '{exchange}'. Expected one of {sorted(SUPPORTED_EXCHANGES)}.",
                )
            )
            continue

        if not SYMBOL_PATTERN.match(symbol):
            invalid_rows.append(
                InvalidRowError(
                    row_number=row_idx,
                    raw_symbol=raw_symbol,
                    reason=f"Invalid symbol format '{symbol}'. Allowed: A-Z, 0-9, '&', '-'.",
                )
            )
            continue

        key = (symbol, exchange)
        if key in seen:
            duplicates.append(
                DuplicateSymbolInfo(
                    row_number=row_idx,
                    first_row_number=seen[key],
                    symbol=symbol,
                    exchange=exchange,
                )
            )
            continue

        seen[key] = row_idx
        tv_symbol = record.get("tradingview_symbol")
        if tv_symbol:
            tv_symbol = tv_symbol.strip().upper()

        valid_rows.append(
            ValidatedSymbolRow(
                row_number=row_idx,
                symbol=symbol,
                company_name=record.get("company_name"),
                exchange=exchange,
                tradingview_symbol=tv_symbol,
                category=record.get("category"),
            )
        )

    return CSVParseResult(
        total_rows=total_data_rows,
        valid_rows=valid_rows,
        duplicates=duplicates,
        invalid_rows=invalid_rows,
    )
