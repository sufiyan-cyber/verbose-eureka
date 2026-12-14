"""Fundamental Analysis routes (Part 10)."""

from typing import Annotated

from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile, status
from sqlalchemy.orm import Session

from stock_intel.api.dependencies import verify_auth
from stock_intel.db.database import get_db
from stock_intel.fundamentals.service import (
    FundamentalFilterConfig,
    FundamentalInput,
    FundamentalProfileOut,
    get_fundamental_profile,
    list_fundamental_profiles,
    parse_fundamentals_csv,
    upsert_fundamental_profile,
)

router = APIRouter(prefix="/api/fundamentals", tags=["fundamentals"], dependencies=[Depends(verify_auth)])


@router.get("", response_model=list[FundamentalProfileOut])
def get_all_fundamentals(
    min_roe: float = Query(default=15.0),
    min_roce: float = Query(default=15.0),
    max_de: float = Query(default=0.8),
    db: Session = Depends(get_db),
) -> list[FundamentalProfileOut]:
    flt = FundamentalFilterConfig(min_roe_pct=min_roe, min_roce_pct=min_roce, max_debt_to_equity=max_de)
    return list_fundamental_profiles(db, filters=flt)


@router.get("/{symbol}", response_model=FundamentalProfileOut)
def get_symbol_fundamentals(
    symbol: str,
    exchange: str = Query(default="NSE"),
    db: Session = Depends(get_db),
) -> FundamentalProfileOut:
    prof = get_fundamental_profile(db, symbol=symbol, exchange=exchange)
    if prof is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No fundamental profile found for {exchange}:{symbol.upper()} (Insufficient data).",
        )
    return prof


@router.post("", response_model=FundamentalProfileOut)
def upsert_symbol_fundamentals(
    payload: FundamentalInput,
    db: Session = Depends(get_db),
) -> FundamentalProfileOut:
    return upsert_fundamental_profile(db, payload)


@router.post("/upload-csv", response_model=list[FundamentalProfileOut])
async def upload_fundamentals_csv(
    file: Annotated[UploadFile, File(...)],
    db: Session = Depends(get_db),
) -> list[FundamentalProfileOut]:
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Uploaded CSV is empty.")
    try:
        items = parse_fundamentals_csv(raw)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    return [upsert_fundamental_profile(db, item) for item in items]
