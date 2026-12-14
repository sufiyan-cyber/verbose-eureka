"""Upstox instrument master loader, local cache, and symbol -> instrument_key resolver."""

import gzip
import json
import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
from sqlalchemy import select
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.orm import Session

from stock_intel.db.models import Instrument
from stock_intel.market_data.base import InstrumentInfo, MarketDataError

logger = logging.getLogger(__name__)

UPSTOX_INSTRUMENTS_URLS = {
    "NSE": "https://assets.upstox.com/market-quote/instruments/exchange/NSE.json.gz",
    "BSE": "https://assets.upstox.com/market-quote/instruments/exchange/BSE.json.gz",
}

EQUITY_INSTRUMENT_TYPES = {"EQ", "BE", "BZ", "SM", "ST", "A", "B", "T", "X"}

# Common index aliases mapped to Upstox NSE_INDEX names/trading_symbols
INDEX_ALIASES = {
    "NIFTY 500": {"NIFTY 500", "NIFTY500"},
    "NIFTY500": {"NIFTY 500", "NIFTY500"},
    "NIFTY 50": {"NIFTY 50", "NIFTY50", "NIFTY"},
    "NIFTY50": {"NIFTY 50", "NIFTY50", "NIFTY"},
    "NIFTY BANK": {"NIFTY BANK", "BANKNIFTY"},
}


class UpstoxInstrumentStore:
    """Downloads, caches, and queries Upstox NSE/BSE instrument keys."""

    def __init__(
        self,
        cache_dir: Path,
        db: Session | None = None,
        http_client: httpx.Client | None = None,
        max_cache_age_hours: int = 24,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.db = db
        self._http_client = http_client
        self.max_cache_age = timedelta(hours=max_cache_age_hours)
        self._memory_index: dict[tuple[str, str], InstrumentInfo] = {}

    def _cache_file(self, exchange: str) -> Path:
        return self.cache_dir / f"upstox_{exchange.upper()}.json.gz"

    def _is_cache_fresh(self, path: Path) -> bool:
        if not path.exists():
            return False
        mtime = datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc)
        return (datetime.now(timezone.utc) - mtime) < self.max_cache_age

    def _download_master(self, exchange: str) -> Path:
        exch = exchange.upper()
        url = UPSTOX_INSTRUMENTS_URLS.get(exch)
        if not url:
            raise MarketDataError(
                f"No Upstox instrument master URL configured for exchange '{exch}'.",
                exchange=exch,
                provider="upstox",
            )
        target = self._cache_file(exch)
        logger.info("Downloading Upstox instrument master for %s from %s", exch, url)
        try:
            if self._http_client is not None:
                resp = self._http_client.get(url, timeout=60.0)
            else:
                with httpx.Client(timeout=60.0) as client:
                    resp = client.get(url)
            resp.raise_for_status()
            target.write_bytes(resp.content)
        except httpx.HTTPError as exc:
            if target.exists():
                logger.warning("Failed refreshing %s instruments (%s); using stale cache.", exch, exc)
                return target
            raise MarketDataError(
                f"Failed to download Upstox {exch} instrument master: {exc}",
                exchange=exch,
                provider="upstox",
            ) from exc
        return target

    def _load_records(self, exchange: str, force_refresh: bool = False) -> list[dict]:
        exch = exchange.upper()
        cache_path = self._cache_file(exch)
        if force_refresh or not self._is_cache_fresh(cache_path):
            cache_path = self._download_master(exch)

        try:
            with gzip.open(cache_path, "rt", encoding="utf-8") as fh:
                data = json.load(fh)
        except (OSError, gzip.BadGzipFile, json.JSONDecodeError) as exc:
            # Handle plain JSON written in tests or corrupted gzip
            try:
                data = json.loads(cache_path.read_text(encoding="utf-8"))
            except Exception as inner_exc:
                raise MarketDataError(
                    f"Failed to parse Upstox instrument master cache at {cache_path}: {exc}",
                    exchange=exch,
                    provider="upstox",
                ) from inner_exc

        if not isinstance(data, list):
            raise MarketDataError(
                f"Unexpected Upstox instrument master format for {exch}.",
                exchange=exch,
                provider="upstox",
            )
        return data

    def _build_index_for_exchange(self, exchange: str, force_refresh: bool = False) -> None:
        exch = exchange.upper()
        records = self._load_records(exch, force_refresh=force_refresh)
        eq_segment = f"{exch}_EQ"
        idx_segment = f"{exch}_INDEX"

        best_eq: dict[str, tuple[int, InstrumentInfo]] = {}
        best_idx: dict[str, InstrumentInfo] = {}

        for rec in records:
            segment = str(rec.get("segment") or "").upper()
            inst_key = str(rec.get("instrument_key") or "").strip()
            trading_sym = str(rec.get("trading_symbol") or "").strip().upper()
            name = str(rec.get("name") or "").strip()
            inst_type = str(rec.get("instrument_type") or "").strip().upper()
            isin = rec.get("isin")

            if not inst_key:
                continue

            if segment == eq_segment and trading_sym:
                if inst_type and inst_type not in EQUITY_INSTRUMENT_TYPES:
                    continue
                # Priority: EQ > BE > others
                priority = 2 if inst_type == "EQ" else (1 if inst_type == "BE" else 0)
                info = InstrumentInfo(
                    symbol=trading_sym,
                    exchange=exch,
                    instrument_key=inst_key,
                    provider="upstox",
                    isin=str(isin) if isin else None,
                    company_name=name or None,
                    segment=segment,
                    instrument_type=inst_type or None,
                )
                prev = best_eq.get(trading_sym)
                if prev is None or priority > prev[0]:
                    best_eq[trading_sym] = (priority, info)

            elif segment == idx_segment:
                key_names = {trading_sym, name.upper()} - {""}
                info = InstrumentInfo(
                    symbol=trading_sym or name.upper(),
                    exchange=exch,
                    instrument_key=inst_key,
                    provider="upstox",
                    isin=None,
                    company_name=name or trading_sym or None,
                    segment=segment,
                    instrument_type=inst_type or "INDEX",
                )
                for kn in key_names:
                    best_idx.setdefault(kn, info)

        for sym, (_, info) in best_eq.items():
            self._memory_index[(exch, sym)] = info
        for idx_name, info in best_idx.items():
            self._memory_index[(exch, idx_name)] = info

        if self.db is not None and (best_eq or best_idx):
            self._persist_instruments(list(v[1] for v in best_eq.values()) + list(best_idx.values()))

    def _persist_instruments(self, items: list[InstrumentInfo]) -> None:
        if self.db is None or not items:
            return
        now = datetime.now(timezone.utc)
        rows = [
            {
                "provider": item.provider,
                "exchange": item.exchange,
                "symbol": item.symbol,
                "instrument_key": item.instrument_key,
                "isin": item.isin,
                "company_name": item.company_name,
                "segment": item.segment,
                "instrument_type": item.instrument_type,
                "updated_at": now,
            }
            for item in items
        ]
        # Deduplicate on (provider, exchange, symbol)
        dedup: dict[tuple[str, str, str], dict] = {}
        for r in rows:
            dedup[(r["provider"], r["exchange"], r["symbol"])] = r
        unique_rows = list(dedup.values())

        for i in range(0, len(unique_rows), 300):
            batch = unique_rows[i : i + 300]
            stmt = sqlite_insert(Instrument).values(batch)
            stmt = stmt.on_conflict_do_update(
                index_elements=["provider", "exchange", "symbol"],
                set_={
                    "instrument_key": stmt.excluded.instrument_key,
                    "isin": stmt.excluded.isin,
                    "company_name": stmt.excluded.company_name,
                    "segment": stmt.excluded.segment,
                    "instrument_type": stmt.excluded.instrument_type,
                    "updated_at": stmt.excluded.updated_at,
                },
            )
            self.db.execute(stmt)
        self.db.commit()

    def resolve(self, symbol: str, exchange: str = "NSE") -> InstrumentInfo:
        exch = exchange.upper().strip() or "NSE"
        sym = symbol.upper().strip()

        # Check direct pipe-formatted instrument_key override (e.g., NSE_EQ|INE002A01018)
        if "|" in sym:
            return InstrumentInfo(
                symbol=sym,
                exchange=exch,
                instrument_key=sym,
                provider="upstox",
            )

        candidates = [sym]
        if sym in INDEX_ALIASES:
            candidates.extend(sorted(INDEX_ALIASES[sym]))

        for cand in candidates:
            if (exch, cand) in self._memory_index:
                return self._memory_index[(exch, cand)]

        # Check SQLite table before hitting master file
        if self.db is not None:
            for cand in candidates:
                row = self.db.execute(
                    select(Instrument).where(
                        Instrument.provider == "upstox",
                        Instrument.exchange == exch,
                        Instrument.symbol == cand,
                    )
                ).scalar_one_or_none()
                if row is not None:
                    info = InstrumentInfo(
                        symbol=row.symbol,
                        exchange=row.exchange,
                        instrument_key=row.instrument_key,
                        provider=row.provider,
                        isin=row.isin,
                        company_name=row.company_name,
                        segment=row.segment,
                        instrument_type=row.instrument_type,
                    )
                    self._memory_index[(exch, cand)] = info
                    return info

        # Build index from cached/downloaded master file
        self._build_index_for_exchange(exch)
        for cand in candidates:
            if (exch, cand) in self._memory_index:
                return self._memory_index[(exch, cand)]

        raise MarketDataError(
            f"Instrument '{sym}' could not be resolved on {exch} in Upstox instrument master.",
            symbol=sym,
            exchange=exch,
            provider="upstox",
        )
