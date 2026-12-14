"""NVIDIA NIM OpenAI-compatible client with retries, token limits, and Pydantic JSON validation."""

import json
import logging
import re
import time
from datetime import datetime, timezone
from typing import Any

import httpx
from pydantic import BaseModel, Field, ValidationError

from stock_intel.config import Settings, get_settings

logger = logging.getLogger(__name__)


class AIServiceError(Exception):
    """Raised when NVIDIA API configuration, connectivity, or response validation fails."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code


class AIResearchReport(BaseModel):
    symbol: str
    model_used: str
    generated_at: datetime
    why_shortlisted: str
    technical_setup: str
    fundamental_condition: str
    positive_developments: list[str] = Field(default_factory=list)
    negative_developments: list[str] = Field(default_factory=list)
    potential_catalysts: list[str] = Field(default_factory=list)
    major_risks: list[str] = Field(default_factory=list)
    invalidation_criteria: list[str] = Field(default_factory=list)
    what_to_monitor_next: list[str] = Field(default_factory=list)
    reported_facts: list[str] = Field(default_factory=list)
    interpretations_and_assumptions: list[str] = Field(default_factory=list)


class NewsAIExplanation(BaseModel):
    business_impact_explanation: str
    affected_company_or_sector: str
    confirmed_or_speculative: str


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, flags=re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1).strip()
    elif not cleaned.startswith("{"):
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end > start:
            cleaned = cleaned[start : end + 1]
    return json.loads(cleaned)


class NvidiaAIClient:
    """Configurable NVIDIA NIM API client. Never performs deterministic math or runs in routine scans."""

    def __init__(
        self,
        settings: Settings | None = None,
        http_client: httpx.Client | None = None,
    ) -> None:
        cfg = settings or get_settings()
        self.api_key = cfg.nvidia_api_key.strip()
        self.base_url = cfg.nvidia_base_url.rstrip("/")
        self.model = cfg.nvidia_model.strip()
        self.max_tokens = cfg.nvidia_max_tokens
        self.temperature = cfg.nvidia_temperature
        self.timeout_seconds = cfg.nvidia_timeout_seconds
        self.max_retries = cfg.nvidia_max_retries
        self._http_client = http_client

    def is_configured(self) -> bool:
        return bool(self.api_key and self.model and self.base_url)

    def _chat_completion_json(self, system_prompt: str, user_prompt: str, max_tokens: int | None = None) -> dict[str, Any]:
        if not self.api_key:
            raise AIServiceError(
                "NVIDIA_API_KEY is not configured. Set NVIDIA_API_KEY in .env to enable AI analysis.",
                status_code=401,
            )

        url = f"{self.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": self.temperature,
            "max_tokens": max_tokens or self.max_tokens,
        }

        resp: httpx.Response | None = None
        for attempt in range(self.max_retries + 1):
            try:
                if self._http_client is not None:
                    resp = self._http_client.post(url, headers=headers, json=payload, timeout=self.timeout_seconds)
                else:
                    with httpx.Client(timeout=self.timeout_seconds) as client:
                        resp = client.post(url, headers=headers, json=payload)
            except httpx.HTTPError as exc:
                if attempt < self.max_retries:
                    time.sleep(0.5 * (2**attempt))
                    continue
                raise AIServiceError(f"Network error contacting NVIDIA API: {exc}") from exc

            if resp.status_code in (429, 500, 502, 503, 504) and attempt < self.max_retries:
                time.sleep(0.6 * (2**attempt))
                continue
            break

        assert resp is not None
        if resp.status_code in (401, 403):
            raise AIServiceError(
                f"NVIDIA API authentication failed (HTTP {resp.status_code}). Check NVIDIA_API_KEY.",
                status_code=resp.status_code,
            )
        if resp.status_code == 404:
            raise AIServiceError(
                f"NVIDIA model '{self.model}' unavailable at {self.base_url} (HTTP 404).",
                status_code=404,
            )
        if resp.status_code >= 400:
            raise AIServiceError(
                f"NVIDIA API error (HTTP {resp.status_code}): {resp.text[:300]}",
                status_code=resp.status_code,
            )

        try:
            data = resp.json()
            content = data["choices"][0]["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise AIServiceError(f"Unexpected NVIDIA response structure: {exc}") from exc

        try:
            return _extract_json_object(content)
        except json.JSONDecodeError as exc:
            raise AIServiceError(f"NVIDIA response was not valid JSON: {exc}") from exc

    def generate_stock_research(
        self,
        *,
        symbol: str,
        technical_snapshot: dict[str, Any],
        fundamental_summary: dict[str, Any] | None = None,
        news_items: list[dict[str, Any]] | None = None,
    ) -> AIResearchReport:
        system_prompt = (
            "You are an institutional Indian equity research analyst. "
            "Synthesize ONLY the supplied technical, fundamental, and news facts. "
            "Never invent financial numbers, news, prices, or ratings. "
            "Clearly separate reported facts from interpretations/assumptions. "
            "Return strictly valid JSON with keys: "
            "why_shortlisted (str), technical_setup (str), fundamental_condition (str), "
            "positive_developments (list[str]), negative_developments (list[str]), "
            "potential_catalysts (list[str]), major_risks (list[str]), "
            "invalidation_criteria (list[str]), what_to_monitor_next (list[str]), "
            "reported_facts (list[str]), interpretations_and_assumptions (list[str])."
        )
        context_payload = {
            "symbol": symbol.upper(),
            "technical": technical_snapshot,
            "fundamentals": fundamental_summary or {"status": "Insufficient data provided"},
            "recent_news": (news_items or [])[:10],
        }
        user_prompt = (
            "Generate a structured research brief strictly from this retrieved data:\n"
            + json.dumps(context_payload, default=str)
        )
        raw_obj = self._chat_completion_json(system_prompt, user_prompt)
        try:
            return AIResearchReport(
                symbol=symbol.upper(),
                model_used=self.model,
                generated_at=datetime.now(timezone.utc),
                **raw_obj,
            )
        except (ValidationError, TypeError) as exc:
            raise AIServiceError(f"NVIDIA JSON failed schema validation: {exc}") from exc

    def explain_news_item(
        self,
        *,
        headline: str,
        summary: str,
        source: str,
        category: str,
    ) -> NewsAIExplanation:
        system_prompt = (
            "You analyze Indian financial news objectively. Do not assume positive news guarantees a stock rally. "
            "Return strictly valid JSON with keys: "
            "business_impact_explanation (str), affected_company_or_sector (str), "
            "confirmed_or_speculative (str: 'Confirmed' or 'Speculative')."
        )
        user_prompt = json.dumps(
            {"headline": headline, "summary": summary, "source": source, "category": category}
        )
        raw_obj = self._chat_completion_json(system_prompt, user_prompt, max_tokens=400)
        try:
            return NewsAIExplanation(**raw_obj)
        except (ValidationError, TypeError) as exc:
            raise AIServiceError(f"NVIDIA news explanation failed validation: {exc}") from exc
