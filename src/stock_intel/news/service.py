"""Market News Intelligence service: deduplication, persistence, macro view & Stock Detail linking."""

import hashlib
from datetime import datetime, timedelta, timezone

import httpx
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from stock_intel.ai_assistant.nvidia_client import AIServiceError, NvidiaAIClient
from stock_intel.config import Settings, get_settings
from stock_intel.db.models import NewsArticle
from stock_intel.news.classifier import classify_and_score_news, normalize_title
from stock_intel.news.feeds import DEFAULT_RSS_SOURCES, FeedSource, fetch_all_rss_feeds

# Domain keyword expansion so relevant sector/commodity news surfaces on Stock Detail pages
SECTOR_COMMODITY_KEYWORDS: dict[str, list[str]] = {
    "POLYCAB": ["polycab", "copper", "ultravolt", "cable", "wire", "electrical", "fmcg", "power"],
    "KEI": ["kei", "copper", "cable", "wire", "electrical", "power"],
    "HAVELLS": ["havells", "copper", "electrical", "appliances", "cable"],
    "FORCEMOT": ["force motors", "forcemot", "auto", "commercial vehicle", "suv", "tractor"],
    "RELIANCE": ["reliance", "jio", "crude oil", "refining", "retail", "petrochemical"],
    "TATAMOTORS": ["tata motors", "jlr", "ev", "auto sales", "commercial vehicle"],
    "INFY": ["infosys", "infy", "it services", "ai deal", "us tech"],
    "TCS": ["tcs", "tata consultancy", "it services", "deal win"],
    "HDFCBANK": ["hdfc bank", "rbi", "interest rate", "credit growth", "deposit"],
    "WABAG": ["wabag", "va tech", "water", "desalination", "municipal"],
}


class NewsArticleOut(BaseModel):
    id: int
    headline: str
    summary: str
    source: str
    url: str
    published_at: datetime
    fetched_at: datetime
    category: str
    is_macro: bool
    macro_topic: str | None = None
    affected_company_or_sector: str
    impact_score: float
    impact_tier: str
    sentiment: str
    confirmed_or_speculative: str
    explanation: str
    ai_explanation: str | None = None

    model_config = {"from_attributes": True}


class NewsRefreshReport(BaseModel):
    fetched_raw_count: int
    newly_saved_count: int
    deduplicated_skipped_count: int
    source_errors: list[dict[str, str]] = Field(default_factory=list)
    refreshed_at: datetime


def _url_hash(url: str) -> str:
    return hashlib.sha256(url.strip().lower().encode("utf-8")).hexdigest()


def refresh_news_feeds(
    db: Session,
    *,
    settings: Settings | None = None,
    sources: list[FeedSource] | None = None,
    http_client: httpx.Client | None = None,
) -> NewsRefreshReport:
    cfg = settings or get_settings()
    raw_items, source_errors = fetch_all_rss_feeds(
        sources=sources or DEFAULT_RSS_SOURCES,
        timeout_seconds=cfg.news_request_timeout_seconds,
        http_client=http_client,
    )

    now_utc = datetime.now(timezone.utc)
    existing_hashes = set(db.execute(select(NewsArticle.url_hash)).scalars().all())
    # Deduplicate same headline within last 7 days even across different URLs
    recent_cutoff = now_utc - timedelta(days=7)
    existing_titles = set(
        db.execute(
            select(NewsArticle.title_norm).where(NewsArticle.published_at >= recent_cutoff)
        ).scalars().all()
    )

    saved_count = 0
    skipped_count = 0

    for item in raw_items:
        uhash = _url_hash(item.url)
        tnorm = normalize_title(item.headline)
        if not tnorm or uhash in existing_hashes or tnorm in existing_titles:
            skipped_count += 1
            continue

        classified = classify_and_score_news(
            headline=item.headline,
            summary=item.summary,
            source=item.source,
            published_at=item.published_at,
            now=now_utc,
        )
        article = NewsArticle(
            url_hash=uhash,
            title_norm=tnorm[:300],
            headline=item.headline,
            summary=item.summary,
            source=item.source,
            url=item.url,
            published_at=item.published_at,
            fetched_at=now_utc,
            category=classified.category,
            is_macro=classified.is_macro,
            macro_topic=classified.macro_topic,
            affected_company_or_sector=classified.affected_company_or_sector,
            impact_score=classified.impact_score,
            impact_tier=classified.impact_tier,
            sentiment=classified.sentiment,
            confirmed_or_speculative=classified.confirmed_or_speculative,
            explanation=classified.explanation,
        )
        db.add(article)
        existing_hashes.add(uhash)
        existing_titles.add(tnorm)
        saved_count += 1

    if saved_count > 0:
        db.commit()

    return NewsRefreshReport(
        fetched_raw_count=len(raw_items),
        newly_saved_count=saved_count,
        deduplicated_skipped_count=skipped_count,
        source_errors=source_errors,
        refreshed_at=now_utc,
    )


def query_news(
    db: Session,
    *,
    category: str | None = None,
    sentiment: str | None = None,
    macro_only: bool = False,
    min_impact: float = 0.0,
    max_age_days: int = 14,
    search: str | None = None,
    limit: int = 100,
) -> list[NewsArticleOut]:
    cutoff = datetime.now(timezone.utc) - timedelta(days=max_age_days)
    stmt = (
        select(NewsArticle)
        .where(NewsArticle.published_at >= cutoff, NewsArticle.impact_score >= min_impact)
        .order_by(NewsArticle.published_at.desc(), NewsArticle.impact_score.desc())
        .limit(limit)
    )
    if category and category != "All":
        stmt = stmt.where(NewsArticle.category == category)
    if sentiment and sentiment != "All":
        stmt = stmt.where(NewsArticle.sentiment == sentiment)
    if macro_only:
        stmt = stmt.where(NewsArticle.is_macro.is_(True))

    rows = db.execute(stmt).scalars().all()
    if search and search.strip():
        q = search.strip().lower()
        rows = [
            r
            for r in rows
            if q in r.headline.lower()
            or q in r.summary.lower()
            or q in r.affected_company_or_sector.lower()
            or (r.macro_topic and q in r.macro_topic.lower())
        ]
    return [NewsArticleOut.model_validate(r) for r in rows]


def get_relevant_news_for_stock(
    db: Session,
    *,
    symbol: str,
    company_name: str | None = None,
    sector_category: str | None = None,
    extra_keywords: list[str] | None = None,
    max_age_days: int = 21,
    limit: int = 15,
) -> list[NewsArticleOut]:
    """
    Match news relevant to a stock (symbol, company name, sector/category, and commodity drivers)
    without letting news override technical scores or block technical scans.
    """
    sym = symbol.upper().strip()
    keywords: list[str] = [sym.lower()]
    if company_name:
        for tok in company_name.lower().replace("limited", "").replace("ltd", "").split():
            if len(tok) >= 4:
                keywords.append(tok)
    if sector_category:
        for tok in sector_category.lower().split():
            if len(tok) >= 4:
                keywords.append(tok)
    keywords.extend(SECTOR_COMMODITY_KEYWORDS.get(sym, []))
    if extra_keywords:
        keywords.extend(k.lower() for k in extra_keywords if k)

    unique_kws = list(dict.fromkeys(keywords))
    cutoff = datetime.now(timezone.utc) - timedelta(days=max_age_days)
    recent = db.execute(
        select(NewsArticle)
        .where(NewsArticle.published_at >= cutoff)
        .order_by(NewsArticle.published_at.desc())
        .limit(400)
    ).scalars().all()

    scored_matches: list[tuple[int, float, NewsArticle]] = []
    for art in recent:
        blob = f"{art.headline} {art.summary} {art.affected_company_or_sector}".lower()
        hits = sum(1 for kw in unique_kws if kw in blob)
        if hits > 0:
            scored_matches.append((hits, art.impact_score, art))

    scored_matches.sort(key=lambda tup: (tup[0], tup[1], tup[2].published_at), reverse=True)
    return [NewsArticleOut.model_validate(t[2]) for t in scored_matches[:limit]]


def explain_article_with_ai(
    db: Session,
    article_id: int,
    settings: Settings | None = None,
    http_client: httpx.Client | None = None,
) -> NewsArticleOut:
    art = db.execute(select(NewsArticle).where(NewsArticle.id == article_id)).scalar_one_or_none()
    if art is None:
        raise ValueError(f"News article {article_id} not found.")

    client = NvidiaAIClient(settings=settings, http_client=http_client)
    exp = client.explain_news_item(
        headline=art.headline,
        summary=art.summary,
        source=art.source,
        category=art.category,
    )
    art.ai_explanation = exp.business_impact_explanation
    art.affected_company_or_sector = exp.affected_company_or_sector
    art.confirmed_or_speculative = exp.confirmed_or_speculative
    db.commit()
    db.refresh(art)
    return NewsArticleOut.model_validate(art)
