"""Independent Market News Intelligence module (Parts 8 & 9)."""

from stock_intel.news.classifier import (
    NEWS_CATEGORIES,
    classify_and_score_news,
    normalize_title,
)
from stock_intel.news.feeds import DEFAULT_RSS_SOURCES, FeedSource, fetch_all_rss_feeds
from stock_intel.news.service import (
    NewsArticleOut,
    NewsRefreshReport,
    explain_article_with_ai,
    get_relevant_news_for_stock,
    query_news,
    refresh_news_feeds,
)

__all__ = [
    "DEFAULT_RSS_SOURCES",
    "FeedSource",
    "NEWS_CATEGORIES",
    "NewsArticleOut",
    "NewsRefreshReport",
    "classify_and_score_news",
    "explain_article_with_ai",
    "fetch_all_rss_feeds",
    "get_relevant_news_for_stock",
    "normalize_title",
    "query_news",
    "refresh_news_feeds",
]
