"""Permitted public RSS & official announcement feed fetcher with per-source fault isolation."""

import logging
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from html import unescape

import httpx

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class FeedSource:
    name: str
    url: str
    source_type: str = "media"  # "primary" | "media" | "macro"


DEFAULT_RSS_SOURCES: list[FeedSource] = [
    FeedSource("Economic Times Markets", "https://economictimes.indiatimes.com/markets/rssfeeds/1977021501.cms", "media"),
    FeedSource("Economic Times Stocks", "https://economictimes.indiatimes.com/markets/stocks/rssfeeds/2146842.cms", "media"),
    FeedSource("Moneycontrol Business", "https://www.moneycontrol.com/rss/business.xml", "media"),
    FeedSource("Moneycontrol Market Reports", "https://www.moneycontrol.com/rss/marketreports.xml", "media"),
    FeedSource("Business Standard Markets", "https://www.business-standard.com/rss/markets-106.rss", "media"),
    FeedSource("Mint Markets", "https://www.livemint.com/rss/markets", "media"),
    FeedSource("The Hindu BusinessLine Markets", "https://www.thehindubusinessline.com/markets/?service=rss", "media"),
    FeedSource("Financial Express Market", "https://www.financialexpress.com/market/feed/", "media"),
    FeedSource("CNBC Markets", "https://www.cnbc.com/id/100003114/device/rss/rss.html", "macro"),
    FeedSource("RBI Press Releases", "https://www.rbi.org.in/pressreleases_rss.xml", "primary"),
    FeedSource("SEBI Feeds", "https://www.sebi.gov.in/sebirss.xml", "primary"),
]


@dataclass
class RawFeedItem:
    headline: str
    summary: str
    url: str
    source: str
    published_at: datetime


def _strip_html(raw: str) -> str:
    text = unescape(raw or "")
    text = re.sub(r"<[^>]+>", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _parse_datetime(raw: str | None) -> datetime:
    if not raw or not raw.strip():
        return datetime.now(timezone.utc)
    val = raw.strip()
    try:
        dt = parsedate_to_datetime(val)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except Exception:
        pass
    try:
        dt = datetime.fromisoformat(val.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except Exception:
        return datetime.now(timezone.utc)


def parse_rss_or_atom_xml(xml_text: str, source_name: str) -> list[RawFeedItem]:
    """Parse RSS 2.0 or Atom XML safely using stdlib ElementTree."""
    root = ET.fromstring(xml_text)
    items: list[RawFeedItem] = []

    # RSS 2.0 <channel><item>
    for item in root.findall(".//item"):
        title = _strip_html(item.findtext("title") or "")
        link = (item.findtext("link") or "").strip()
        desc = _strip_html(item.findtext("description") or "")
        pub_raw = item.findtext("pubDate") or item.findtext("{http://purl.org/dc/elements/1.1/}date")
        if title and link:
            items.append(
                RawFeedItem(
                    headline=title[:500],
                    summary=desc[:1500],
                    url=link[:1000],
                    source=source_name,
                    published_at=_parse_datetime(pub_raw),
                )
            )

    # Atom <feed><entry>
    if not items:
        ns = "{http://www.w3.org/2005/Atom}"
        for entry in root.findall(f".//{ns}entry") + root.findall(".//entry"):
            title = _strip_html(entry.findtext(f"{ns}title") or entry.findtext("title") or "")
            link_el = entry.find(f"{ns}link") or entry.find("link")
            link = (link_el.attrib.get("href") if link_el is not None else "") or ""
            summary = _strip_html(
                entry.findtext(f"{ns}summary")
                or entry.findtext(f"{ns}content")
                or entry.findtext("summary")
                or ""
            )
            pub_raw = (
                entry.findtext(f"{ns}published")
                or entry.findtext(f"{ns}updated")
                or entry.findtext("published")
                or entry.findtext("updated")
            )
            if title and link:
                items.append(
                    RawFeedItem(
                        headline=title[:500],
                        summary=summary[:1500],
                        url=link.strip()[:1000],
                        source=source_name,
                        published_at=_parse_datetime(pub_raw),
                    )
                )
    return items


def fetch_all_rss_feeds(
    sources: list[FeedSource] | None = None,
    *,
    timeout_seconds: float = 15.0,
    http_client: httpx.Client | None = None,
) -> tuple[list[RawFeedItem], list[dict[str, str]]]:
    """Fetch public RSS feeds, isolating any per-source network/parse errors."""
    feed_list = sources or DEFAULT_RSS_SOURCES
    all_items: list[RawFeedItem] = []
    errors: list[dict[str, str]] = []

    headers = {"User-Agent": "StockIntelResearchBot/1.0 (+personal-research)"}

    def _fetch_one(client: httpx.Client, src: FeedSource) -> None:
        try:
            resp = client.get(src.url, headers=headers, timeout=timeout_seconds, follow_redirects=True)
            resp.raise_for_status()
            parsed = parse_rss_or_atom_xml(resp.text, src.name)
            all_items.extend(parsed)
        except Exception as exc:
            logger.warning("News feed failed (%s): %s", src.name, exc)
            errors.append({"source": src.name, "url": src.url, "error": str(exc)})

    if http_client is not None:
        for src in feed_list:
            _fetch_one(http_client, src)
    else:
        with httpx.Client(timeout=timeout_seconds) as client:
            for src in feed_list:
                _fetch_one(client, src)

    return all_items, errors
