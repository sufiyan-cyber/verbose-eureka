"""Database operations for creating, replacing, updating, and listing watchlists."""

from typing import Literal

from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from stock_intel.db.models import Watchlist, WatchlistItem
from stock_intel.watchlist.schemas import (
    CSVParseResult,
    WatchlistDetail,
    WatchlistItemOut,
    WatchlistSummary,
    WatchlistUploadResponse,
)


def _to_detail(wl: Watchlist) -> WatchlistDetail:
    items = [WatchlistItemOut.model_validate(item) for item in wl.items]
    return WatchlistDetail(
        id=wl.id,
        name=wl.name,
        description=wl.description,
        is_active=wl.is_active,
        item_count=len(items),
        created_at=wl.created_at,
        updated_at=wl.updated_at,
        items=items,
    )


def save_watchlist_from_csv(
    db: Session,
    name: str,
    parse_result: CSVParseResult,
    mode: Literal["create", "replace", "update"] = "replace",
    description: str | None = None,
) -> WatchlistUploadResponse:
    clean_name = name.strip()
    if not clean_name:
        raise ValueError("Watchlist name cannot be empty.")

    existing = db.execute(
        select(Watchlist)
        .options(selectinload(Watchlist.items))
        .where(Watchlist.name == clean_name)
    ).scalar_one_or_none()

    if mode == "create" and existing is not None:
        raise ValueError(f"Watchlist '{clean_name}' already exists. Use 'replace' or 'update' mode.")

    if existing is None:
        watchlist = Watchlist(name=clean_name, description=description, is_active=True)
        db.add(watchlist)
        db.flush()
    else:
        watchlist = existing
        if description is not None:
            watchlist.description = description

    added_count = 0
    updated_count = 0

    if mode == "replace":
        watchlist.items.clear()
        db.flush()
        for row in parse_result.valid_rows:
            watchlist.items.append(
                WatchlistItem(
                    symbol=row.symbol,
                    company_name=row.company_name,
                    exchange=row.exchange,
                    tradingview_symbol=row.tradingview_symbol,
                    category=row.category,
                )
            )
            added_count += 1
    else:
        existing_map = {(item.symbol, item.exchange): item for item in watchlist.items}
        for row in parse_result.valid_rows:
            key = (row.symbol, row.exchange)
            if key in existing_map:
                item = existing_map[key]
                changed = False
                if row.company_name and row.company_name != item.company_name:
                    item.company_name = row.company_name
                    changed = True
                if row.tradingview_symbol and row.tradingview_symbol != item.tradingview_symbol:
                    item.tradingview_symbol = row.tradingview_symbol
                    changed = True
                if row.category and row.category != item.category:
                    item.category = row.category
                    changed = True
                if changed:
                    updated_count += 1
            else:
                watchlist.items.append(
                    WatchlistItem(
                        symbol=row.symbol,
                        company_name=row.company_name,
                        exchange=row.exchange,
                        tradingview_symbol=row.tradingview_symbol,
                        category=row.category,
                    )
                )
                added_count += 1

    db.commit()
    db.refresh(watchlist)
    # Ensure items are loaded cleanly after refresh
    reloaded = db.execute(
        select(Watchlist)
        .options(selectinload(Watchlist.items))
        .where(Watchlist.id == watchlist.id)
    ).scalar_one()

    return WatchlistUploadResponse(
        watchlist=_to_detail(reloaded),
        mode=mode,
        added_count=added_count,
        updated_count=updated_count,
        skipped_duplicate_count=len(parse_result.duplicates),
        invalid_row_count=len(parse_result.invalid_rows),
        duplicates=parse_result.duplicates,
        invalid_rows=parse_result.invalid_rows,
    )


def list_watchlists(db: Session) -> list[WatchlistSummary]:
    watchlists = db.execute(
        select(Watchlist).options(selectinload(Watchlist.items)).order_by(Watchlist.updated_at.desc())
    ).scalars().all()
    return [
        WatchlistSummary(
            id=wl.id,
            name=wl.name,
            description=wl.description,
            is_active=wl.is_active,
            item_count=len(wl.items),
            created_at=wl.created_at,
            updated_at=wl.updated_at,
        )
        for wl in watchlists
    ]


def get_watchlist(db: Session, watchlist_id: int) -> WatchlistDetail | None:
    wl = db.execute(
        select(Watchlist)
        .options(selectinload(Watchlist.items))
        .where(Watchlist.id == watchlist_id)
    ).scalar_one_or_none()
    return _to_detail(wl) if wl else None


def delete_watchlist(db: Session, watchlist_id: int) -> bool:
    wl = db.execute(select(Watchlist).where(Watchlist.id == watchlist_id)).scalar_one_or_none()
    if wl is None:
        return False
    db.delete(wl)
    db.commit()
    return True
