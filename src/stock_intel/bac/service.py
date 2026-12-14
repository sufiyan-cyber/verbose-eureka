"""
Independent BAC Analysis Service:
  - Preserves existing reports and raw scans in `bse_scans/`
  - Runs the Apify BSE Corporate Announcements actor (`guiltless_baluster~india-corporate-announcements`)
  - Strictly decoupled from technical PVT/EMA scoring
"""

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
from pydantic import BaseModel, Field

from stock_intel.config import Settings, get_settings
from stock_intel.market_data.candles import IST

logger = logging.getLogger(__name__)

APIFY_API_BASE = "https://api.apify.com/v2"

POSITIVE_SUBCATEGORIES = {
    "acquisition",
    "award of order",
    "receipt of order",
    "expansion",
    "result",
    "dividend",
    "joint venture",
}

DEFAULT_EXCLUDE_KEYWORDS = [
    "trading window",
    "newspaper publication",
    "loss of share certificate",
    "postal ballot",
    "intimation of schedule",
]


class BACServiceError(Exception):
    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code


class BACAnnouncementItem(BaseModel):
    id: str | None = None
    exchange: str | None = None
    company_name: str | None = Field(default=None, alias="companyName")
    bse_scrip_code: str | None = Field(default=None, alias="bseScripCode")
    nse_symbol: str | None = Field(default=None, alias="nseSymbol")
    headline: str | None = None
    details: str | None = None
    category: str | None = None
    sub_category: str | None = Field(default=None, alias="subCategory")
    announced_at: str | None = Field(default=None, alias="announcedAt")
    is_critical: bool | None = Field(default=None, alias="isCritical")
    attachment_url: str | None = Field(default=None, alias="attachmentUrl")
    source_url: str | None = Field(default=None, alias="sourceUrl")
    pdf_text_chars: int | None = Field(default=None, alias="pdfTextChars")
    catalyst_score: float = 0.0

    model_config = {"populate_by_name": True, "extra": "ignore"}


class BACReportSummary(BaseModel):
    report_id: str
    report_date: str
    ranked_markdown_file: str | None = None
    raw_json_file: str | None = None
    item_count: int = 0


class BACReportDetail(BaseModel):
    report_id: str
    report_date: str
    markdown_report: str | None = None
    items: list[BACAnnouncementItem] = Field(default_factory=list)
    dataset_id: str | None = None


class BACRunRequest(BaseModel):
    days_back: int = Field(default=1, ge=1, le=30)
    exchanges: list[str] = Field(default_factory=lambda: ["BSE"])
    categories: list[str] = Field(
        default_factory=lambda: ["Result", "Award of Order", "Acquisition", "Expansion", "Dividend"]
    )
    exclude_keywords: list[str] = Field(default_factory=lambda: list(DEFAULT_EXCLUDE_KEYWORDS))
    include_pdf_text: bool = False
    max_results: int = Field(default=100, ge=1, le=1000)
    bse_scrip_codes: list[str] = Field(default_factory=list)
    nse_symbols: list[str] = Field(default_factory=list)


def _score_bac_announcement(raw: dict[str, Any]) -> float:
    score = 4.0
    subcat = str(raw.get("subCategory") or raw.get("category") or "").lower()
    headline = str(raw.get("headline") or "").lower()
    details = str(raw.get("details") or "").lower()
    combined = f"{subcat} {headline} {details}"

    if any(k in combined for k in ("acquisition", "amalgamation", "merger", "joint venture")):
        score += 2.5
    elif any(k in combined for k in ("award of order", "work order", "loa", "letter of award", "contract")):
        score += 2.3
    elif any(k in combined for k in ("expansion", "commissioning", "capacity")):
        score += 1.8
    elif any(k in combined for k in ("result", "financial results")):
        score += 1.2

    if raw.get("isCritical"):
        score += 1.2
    if raw.get("attachmentUrl"):
        score += 0.5
    if any(neg in combined for neg in ("penalty", "show cause", "litigation", "resignation", "delay")):
        score -= 2.5

    return round(max(0.0, min(10.0, score)), 1)


def _generate_bac_markdown(scan_date: str, days_back: int, items: list[BACAnnouncementItem]) -> str:
    ranked = sorted(items, key=lambda x: x.catalyst_score, reverse=True)
    lines = [
        f"# BSE Positive Catalyst Scan — {scan_date} (`DAYS_BACK: {days_back}`)",
        "",
        "### 1. Executive Market Scan Summary",
        f"- **Total Announcements Retrieved:** **{len(items)}**",
        f"- **High-Priority Items (Score >= 7.0):** **{sum(1 for i in ranked if i.catalyst_score >= 7.0)}**",
        "- *Note: Independent BAC Analysis output. Never merged into technical PVT/EMA scoring.*",
        "",
        "### 2. Ranked Corporate Catalyst Leaderboard",
        "",
        "| Rank & Score | Company (BSE Code) | Category / SubCategory | Headline | Filing Link |",
        "| :--- | :--- | :--- | :--- | :--- |",
    ]
    for idx, item in enumerate(ranked[:25], start=1):
        comp = item.company_name or "Unknown"
        code = item.bse_scrip_code or item.nse_symbol or "-"
        cat = item.sub_category or item.category or "-"
        head = (item.headline or item.details or "-").replace("|", "/").replace("\n", " ")[:140]
        link = f"[BSE PDF]({item.attachment_url})" if item.attachment_url else "-"
        lines.append(f"| **#{idx} — {item.catalyst_score:.1f}/10** | **{comp}** (`{code}`) | {cat} | {head} | {link} |")
    return "\n".join(lines)


class BACService:
    """Manages reading preserved `bse_scans/` reports and invoking Apify BSE actor."""

    def __init__(
        self,
        settings: Settings | None = None,
        http_client: httpx.Client | None = None,
    ) -> None:
        cfg = settings or get_settings()
        self.scans_dir = Path(cfg.bse_scans_dir)
        self.scans_dir.mkdir(parents=True, exist_ok=True)
        self.apify_token = cfg.apify_token.strip()
        self.actor_id = cfg.apify_bse_actor.strip()
        self._http_client = http_client

    def list_reports(self) -> list[BACReportSummary]:
        raw_files = {
            p.stem.removeprefix("bse_raw_"): p
            for p in self.scans_dir.glob("bse_raw_*.json")
        }
        md_files = {
            p.stem.removeprefix("bse_ranked_"): p
            for p in self.scans_dir.glob("bse_ranked_*.md")
        }
        all_ids = sorted(set(raw_files) | set(md_files), reverse=True)
        summaries: list[BACReportSummary] = []

        for rid in all_ids:
            count = 0
            raw_path = raw_files.get(rid)
            if raw_path is not None:
                try:
                    data = json.loads(raw_path.read_text(encoding="utf-8"))
                    items = data.get("items") if isinstance(data, dict) else data
                    if isinstance(items, list):
                        count = len(items)
                except Exception:
                    count = 0
            summaries.append(
                BACReportSummary(
                    report_id=rid,
                    report_date=rid[:10],
                    ranked_markdown_file=md_files[rid].name if rid in md_files else None,
                    raw_json_file=raw_path.name if raw_path else None,
                    item_count=count,
                )
            )
        return summaries

    def get_report(self, report_id: str) -> BACReportDetail:
        safe_id = Path(report_id).name
        md_path = self.scans_dir / f"bse_ranked_{safe_id}.md"
        raw_path = self.scans_dir / f"bse_raw_{safe_id}.json"
        if not md_path.exists() and not raw_path.exists():
            raise BACServiceError(f"BAC report '{safe_id}' not found in {self.scans_dir}.", status_code=404)

        md_text = md_path.read_text(encoding="utf-8") if md_path.exists() else None
        items: list[BACAnnouncementItem] = []
        dataset_id: str | None = None

        if raw_path.exists():
            payload = json.loads(raw_path.read_text(encoding="utf-8"))
            if isinstance(payload, dict):
                dataset_id = payload.get("datasetId")
                raw_items = payload.get("items") or []
            elif isinstance(payload, list):
                raw_items = payload
            else:
                raw_items = []
            for raw in raw_items:
                item = BACAnnouncementItem.model_validate(raw)
                item.catalyst_score = _score_bac_announcement(raw)
                items.append(item)

        return BACReportDetail(
            report_id=safe_id,
            report_date=safe_id[:10],
            markdown_report=md_text,
            items=items,
            dataset_id=dataset_id,
        )

    def run_apify_scan(self, req: BACRunRequest) -> BACReportDetail:
        if not self.apify_token:
            raise BACServiceError(
                "APIFY_TOKEN is not configured. Set APIFY_TOKEN in .env to run new Apify BSE scans (existing reports remain viewable).",
                status_code=401,
            )

        actor_input: dict[str, Any] = {
            "daysBack": req.days_back,
            "exchanges": req.exchanges,
            "categories": req.categories,
            "excludeKeywords": req.exclude_keywords,
            "includePdfText": req.include_pdf_text,
            "maxResults": req.max_results,
        }
        if req.bse_scrip_codes:
            actor_input["bseScripCodes"] = req.bse_scrip_codes
        if req.nse_symbols:
            actor_input["nseSymbols"] = req.nse_symbols

        url = f"{APIFY_API_BASE}/acts/{self.actor_id}/run-sync-get-dataset-items?token={self.apify_token}"
        try:
            if self._http_client is not None:
                resp = self._http_client.post(url, json=actor_input, timeout=90.0)
            else:
                with httpx.Client(timeout=90.0) as client:
                    resp = client.post(url, json=actor_input)
        except httpx.HTTPError as exc:
            raise BACServiceError(f"Network error contacting Apify: {exc}") from exc

        if resp.status_code in (401, 403):
            raise BACServiceError(
                f"Apify authentication failed (HTTP {resp.status_code}). Check APIFY_TOKEN.",
                status_code=resp.status_code,
            )
        if resp.status_code >= 400:
            raise BACServiceError(
                f"Apify actor error (HTTP {resp.status_code}): {resp.text[:300]}",
                status_code=resp.status_code,
            )

        raw_items = resp.json()
        if not isinstance(raw_items, list):
            raise BACServiceError("Unexpected Apify dataset response format (expected list).")

        now_ist = datetime.now(IST)
        report_id = now_ist.strftime("%Y-%m-%d_%H%M%S")
        # Keep YYYY-MM-DD naming if not already existing today, else timestamped so existing files are never overwritten
        date_id = now_ist.strftime("%Y-%m-%d")
        if not (self.scans_dir / f"bse_raw_{date_id}.json").exists():
            report_id = date_id

        raw_out_path = self.scans_dir / f"bse_raw_{report_id}.json"
        md_out_path = self.scans_dir / f"bse_ranked_{report_id}.md"

        parsed_items: list[BACAnnouncementItem] = []
        for raw in raw_items:
            item = BACAnnouncementItem.model_validate(raw)
            item.catalyst_score = _score_bac_announcement(raw)
            parsed_items.append(item)

        md_text = _generate_bac_markdown(report_id, req.days_back, parsed_items)
        raw_out_path.write_text(
            json.dumps({"scrapedAt": datetime.now(timezone.utc).isoformat(), "items": raw_items}, indent=2),
            encoding="utf-8",
        )
        md_out_path.write_text(md_text, encoding="utf-8")

        return BACReportDetail(
            report_id=report_id,
            report_date=report_id[:10],
            markdown_report=md_text,
            items=parsed_items,
            dataset_id=None,
        )
