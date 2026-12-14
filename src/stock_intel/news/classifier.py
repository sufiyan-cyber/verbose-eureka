"""Deterministic 12-category news classification, 0-100 impact scoring, and sentiment analysis."""

import re
from dataclasses import dataclass
from datetime import datetime, timezone

NEWS_CATEGORIES = [
    "Earnings and financial performance",
    "Large orders and contracts",
    "Acquisitions and mergers",
    "Fundraising and debt",
    "Promoter transactions",
    "Regulatory developments",
    "Government policy",
    "Commodity price movements",
    "Management changes",
    "Broker upgrades and downgrades",
    "Litigation and penalties",
    "Sector-wide developments",
]

PRIMARY_SOURCE_TIERS: dict[str, int] = {
    "NSE Corporate Announcements": 22,
    "BSE Corporate Announcements": 22,
    "RBI Press Releases": 22,
    "SEBI": 22,
    "Reuters": 18,
    "Bloomberg": 18,
    "Financial Times": 18,
    "CNBC": 16,
    "Economic Times": 15,
    "Moneycontrol": 15,
    "Business Standard": 15,
    "Mint": 15,
    "The Hindu BusinessLine": 15,
    "Financial Express": 14,
}

CATEGORY_RULES: list[tuple[str, tuple[str, ...], int]] = [
    (
        "Earnings and financial performance",
        ("q1", "q2", "q3", "q4", "quarterly", "ebitda", "net profit", "pat ", "revenue", "earnings", "margin", "guidance"),
        34,
    ),
    (
        "Large orders and contracts",
        ("order win", "award of order", "work order", "contract", "loa", "letter of award", "bagged", "order book", "epc"),
        34,
    ),
    (
        "Acquisitions and mergers",
        ("acqui", "merger", "amalgamation", "buyout", "stake buy", "joint venture", "jv ", "subsidiary", "takeover"),
        35,
    ),
    (
        "Fundraising and debt",
        ("qip", "preferential issue", "rights issue", "ncd", "debenture", "refinanc", "debt", "fundrais", "ipo", "fpo"),
        30,
    ),
    (
        "Promoter transactions",
        ("promoter", "pledge", "block deal", "bulk deal", "stake sale", "insider", "creeping acquisition"),
        32,
    ),
    (
        "Regulatory developments",
        ("sebi", "rbi", "regulator", "compliance", "circular", "license", "approval", "usfda", "inspection"),
        34,
    ),
    (
        "Government policy",
        ("cabinet", "budget", "pli scheme", "ministry", "tariff", "customs duty", "subsidy", "policy", "gst council"),
        30,
    ),
    (
        "Commodity price movements",
        ("crude oil", "brent", "copper", "gold", "aluminium", "steel", "lithium", "natural gas", "commodity"),
        28,
    ),
    (
        "Management changes",
        ("ceo", "cfo", "managing director", "md ", "resign", "appointed", "board change", "kmp"),
        26,
    ),
    (
        "Broker upgrades and downgrades",
        ("upgrade", "downgrade", "target price", "brokerage", "jefferies", "nomura", "morgan stanley", "goldman", "motilal", "icici direct", "hdfc sec", "buy rating", "sell rating"),
        24,
    ),
    (
        "Litigation and penalties",
        ("penalty", "fine", "lawsuit", "litigation", "tribunal", "nclt", "show cause", "tax demand", "arbitration", "ed ", "cbi "),
        34,
    ),
    (
        "Sector-wide developments",
        ("nifty", "sensex", "sector", "industry", "auto sales", "it spending", "power demand", "telecom", "pharma", "banking"),
        20,
    ),
]

MACRO_TOPIC_RULES: list[tuple[str, tuple[str, ...]]] = [
    ("RBI policy & interest rates", ("rbi", "repo rate", "mpc", "monetary policy", "interest rate", "liquidity")),
    ("Inflation", ("cpi", "wpi", "inflation", "food prices")),
    ("Crude oil", ("crude", "brent", "opec", "oil price")),
    ("Copper", ("copper", "base metal", "lme copper")),
    ("Gold", ("gold price", "bullion", "spot gold")),
    ("Government policies", ("budget", "pli", "ministry", "gst", "import duty", "export duty", "policy")),
    ("Global equity markets", ("fed", "fomc", "nasdaq", "s&p 500", "dow jones", "global markets", "treasury yield")),
    ("Major geopolitical developments", ("war", "tariff", "sanction", "middle east", "geopolit", "red sea")),
    ("Indian stock-market developments", ("nifty", "sensex", "fii", "dii", "nse", "bse", "indian market")),
]

POSITIVE_WORDS = (
    "surge", "beat", "growth", "profit jump", "order win", "bagged", "award", "expansion",
    "upgrade", "outperform", "buy rating", "approval", "acquisition", "record high", "dividend",
    "debt reduction", "margin expansion", "strong demand", "rate cut",
)
NEGATIVE_WORDS = (
    "loss", "slump", "decline", "miss", "downgrade", "sell rating", "penalty", "fine",
    "show cause", "litigation", "resign", "fraud", "default", "pledge", "warning",
    "plant shutdown", "usfda observation", "delay", "weak demand", "inflation spike",
)
SPECULATIVE_WORDS = (
    "sources say", "likely to", "may consider", "rumour", "buzz", "reportedly",
    "speculation", "talks with", "eyes stake", "could raise",
)


@dataclass(frozen=True)
class ClassifiedNews:
    category: str
    is_macro: bool
    macro_topic: str | None
    affected_company_or_sector: str
    impact_score: float
    impact_tier: str
    sentiment: str
    confirmed_or_speculative: str
    explanation: str


def normalize_title(title: str) -> str:
    cleaned = re.sub(r"[^a-z0-9\s]", " ", title.lower())
    return re.sub(r"\s+", " ", cleaned).strip()


def _extract_entity_label(headline: str, summary: str, macro_topic: str | None) -> str:
    text = f"{headline} {summary}"
    # Look for capitalized company/ticker patterns or known sector/commodity labels
    m = re.match(r"^([A-Z][A-Za-z0-9&.\- ]{2,35}?)(?::| - | to | wins | bags | posts | reports | plans | acquires )", headline.strip())
    if m:
        return m.group(1).strip()
    if macro_topic:
        return macro_topic
    for kw, label in [
        ("copper", "Copper / Electricals & Metals"),
        ("crude", "Crude Oil / Energy & Paints"),
        ("gold", "Gold / Jewellery & Bullion"),
        ("bank", "Banking & Financials"),
        ("pharma", "Pharmaceuticals"),
        ("it ", "IT Services"),
        ("auto", "Automobiles"),
        ("rail", "Railways & Infra"),
        ("power", "Power & Utilities"),
    ]:
        if kw in text.lower():
            return label
    return "Indian Equities"


def classify_and_score_news(
    *,
    headline: str,
    summary: str,
    source: str,
    published_at: datetime,
    now: datetime | None = None,
) -> ClassifiedNews:
    text = f"{headline} {summary}".lower()

    # 1. Category classification
    best_cat = "Sector-wide developments"
    best_cat_score = 15
    best_hits = 0
    for cat, keywords, base_pts in CATEGORY_RULES:
        hits = sum(1 for kw in keywords if kw in text)
        if hits > best_hits:
            best_hits = hits
            best_cat = cat
            best_cat_score = base_pts

    # 2. Macro tagging
    macro_topic: str | None = None
    for topic, kws in MACRO_TOPIC_RULES:
        if any(kw in text for kw in kws):
            macro_topic = topic
            break
    is_macro = macro_topic is not None

    # 3. Sentiment (Positive / Negative / Neutral / Mixed)
    pos_hits = sum(1 for w in POSITIVE_WORDS if w in text)
    neg_hits = sum(1 for w in NEGATIVE_WORDS if w in text)
    if pos_hits > 0 and neg_hits > 0:
        sentiment = "Mixed"
    elif pos_hits > 0:
        sentiment = "Positive"
    elif neg_hits > 0:
        sentiment = "Negative"
    else:
        sentiment = "Neutral"

    # 4. Confirmed vs Speculative
    confirmed_or_speculative = (
        "Speculative" if any(w in text for w in SPECULATIVE_WORDS) else "Confirmed"
    )

    # 5. Impact Score (0-100)
    src_pts = 12
    for src_prefix, pts in PRIMARY_SOURCE_TIERS.items():
        if src_prefix.lower() in source.lower():
            src_pts = pts
            break

    has_numbers = bool(re.search(r"(\d+(?:\.\d+)?\s*(?:cr|crore|bn|billion|mn|million|%|bps|mw|gw))", text))
    quant_pts = 16 if has_numbers else 4

    # Freshness weighting (never let old news score high as fresh)
    ref_now = now or datetime.now(timezone.utc)
    pub_utc = published_at if published_at.tzinfo else published_at.replace(tzinfo=timezone.utc)
    age_hours = max(0.0, (ref_now - pub_utc).total_seconds() / 3600.0)
    if age_hours <= 6:
        fresh_pts = 20
    elif age_hours <= 24:
        fresh_pts = 15
    elif age_hours <= 72:
        fresh_pts = 8
    else:
        fresh_pts = 2

    spec_adj = -10 if confirmed_or_speculative == "Speculative" else 8
    raw_score = src_pts + best_cat_score + quant_pts + fresh_pts + spec_adj
    impact_score = round(max(0.0, min(100.0, float(raw_score))), 1)

    if impact_score >= 70.0:
        impact_tier = "High impact"
    elif impact_score >= 45.0:
        impact_tier = "Medium impact"
    else:
        impact_tier = "Low impact"

    affected = _extract_entity_label(headline, summary, macro_topic)

    # Deterministic business-impact explanation
    caution_note = (
        " Market reaction still depends on valuation, expectations already priced in, and technical confirmation."
        if sentiment in ("Positive", "Mixed")
        else ""
    )
    explanation = (
        f"Classified under '{best_cat}' ({confirmed_or_speculative.lower()}, {sentiment.lower()} tone, "
        f"source: {source}). Quantified scale: {'present' if has_numbers else 'unquantified'}; "
        f"age: {age_hours:.1f}h.{caution_note}"
    )

    return ClassifiedNews(
        category=best_cat,
        is_macro=is_macro,
        macro_topic=macro_topic,
        affected_company_or_sector=affected,
        impact_score=impact_score,
        impact_tier=impact_tier,
        sentiment=sentiment,
        confirmed_or_speculative=confirmed_or_speculative,
        explanation=explanation,
    )
