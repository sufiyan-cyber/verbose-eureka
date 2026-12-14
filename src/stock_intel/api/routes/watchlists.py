"""Watchlist CSV upload and CRUD endpoints."""

from typing import Annotated, Literal

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from sqlalchemy.orm import Session

from stock_intel.api.dependencies import verify_auth
from stock_intel.config import Settings, get_settings
from stock_intel.db.database import get_db
from stock_intel.watchlist.csv_parser import parse_watchlist_csv
from stock_intel.watchlist.schemas import WatchlistDetail, WatchlistSummary, WatchlistUploadResponse
from stock_intel.watchlist.service import (
    delete_watchlist,
    get_watchlist,
    list_watchlists,
    save_watchlist_from_csv,
)

router = APIRouter(prefix="/api/watchlists", tags=["watchlists"], dependencies=[Depends(verify_auth)])


@router.post("/upload", response_model=WatchlistUploadResponse)
async def upload_watchlist_csv(
    file: Annotated[UploadFile, File(...)],
    name: Annotated[str, Form(...)],
    mode: Annotated[Literal["create", "replace", "update"], Form()] = "replace",
    description: Annotated[str | None, Form()] = None,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> WatchlistUploadResponse:
    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Uploaded CSV file is empty.")

    try:
        parsed = parse_watchlist_csv(raw_bytes, default_exchange=settings.default_exchange)
        return save_watchlist_from_csv(
            db=db,
            name=name,
            parse_result=parsed,
            mode=mode,
            description=description,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@router.get("", response_model=list[WatchlistSummary])
def get_all_watchlists(db: Session = Depends(get_db)) -> list[WatchlistSummary]:
    return list_watchlists(db)


@router.get("/{watchlist_id}", response_model=WatchlistDetail)
def get_watchlist_detail(watchlist_id: int, db: Session = Depends(get_db)) -> WatchlistDetail:
    wl = get_watchlist(db, watchlist_id)
    if wl is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Watchlist {watchlist_id} not found.")
    return wl


@router.delete("/{watchlist_id}", status_code=status.HTTP_204_NO_CONTENT)
def remove_watchlist(watchlist_id: int, db: Session = Depends(get_db)) -> None:
    deleted = delete_watchlist(db, watchlist_id)
    if not deleted:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Watchlist {watchlist_id} not found.")
