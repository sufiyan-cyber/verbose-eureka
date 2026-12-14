"""Independent Market News Intelligence routes (Parts 8 & 9)."""

from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel
from sqlalchemy.orm import Session

from stock_intel.ai_assistant.nvidia_client import AIServiceError
from stock_intel.api.dependencies import verify_auth
from stock_intel.config import Settings, get_settings
from stock_intel.db.database import get_db
from stock_intel.news.classifier import NEWS_CATEGORIES
from stock_intel.news.service import (
    NewsArticleOut,
    NewsRefreshReport,
    explain_article_with_ai,
    get_relevant_news_for_stock,
    query_news,
    refresh_news_feeds,
)

router = APIRouter(prefix="/api/news", tags=["market-news"], dependencies=[Depends(verify_auth)])


class NewsListResponse(BaseModel):
    categories: list[str]
    items: list[NewsArticleOut]


@router.post("/refresh", response_model=NewsRefreshReport)
def refresh_market_news(
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> NewsRefreshReport:
    return refresh_news_feeds(db, settings=settings)


@router.get("", response_model=NewsListResponse)
def list_market_news(
    category: str | None = Query(default=None),
    sentiment: str | None = Query(default=None),
    macro_only: bool = Query(default=False),
    min_impact: float = Query(default=0.0, ge=0.0, le=100.0),
    max_age_days: int = Query(default=14, ge=1, le=90),
    search: str | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=300),
    db: Session = Depends(get_db),
) -> NewsListResponse:
    items = query_news(
        db,
        category=category,
        sentiment=sentiment,
        macro_only=macro_only,
        min_impact=min_impact,
        max_age_days=max_age_days,
        search=search,
        limit=limit,
    )
    return NewsListResponse(categories=NEWS_CATEGORIES, items=items)


@router.get("/stock/{symbol}", response_model=list[NewsArticleOut])
def get_stock_news(
    symbol: str,
    company_name: str | None = Query(default=None),
    sector_category: str | None = Query(default=None),
    max_age_days: int = Query(default=21, ge=1, le=90),
    db: Session = Depends(get_db),
) -> list[NewsArticleOut]:
    return get_relevant_news_for_stock(
        db,
        symbol=symbol,
        company_name=company_name,
        sector_category=sector_category,
        max_age_days=max_age_days,
    )


@router.post("/{article_id}/explain", response_model=NewsArticleOut)
def explain_news_article(
    article_id: int,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> NewsArticleOut:
    try:
        return explain_article_with_ai(db, article_id=article_id, settings=settings)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except AIServiceError as exc:
        code = exc.status_code if exc.status_code in (401, 403, 404, 429) else status.HTTP_502_BAD_GATEWAY
        raise HTTPException(status_code=code, detail=exc.message) from exc
