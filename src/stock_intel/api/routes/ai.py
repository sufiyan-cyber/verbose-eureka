"""NVIDIA AI Research endpoint (invoked on demand for shortlisted stocks, never in bulk scans)."""

import json
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel
from sqlalchemy.orm import Session

from stock_intel.ai_assistant.nvidia_client import AIResearchReport, AIServiceError, NvidiaAIClient
from stock_intel.api.dependencies import verify_auth
from stock_intel.config import Settings, get_settings
from stock_intel.db.database import get_db

router = APIRouter(prefix="/api/ai", tags=["ai-research"], dependencies=[Depends(verify_auth)])


class GenerateResearchRequest(BaseModel):
    technical_snapshot: dict[str, Any]
    fundamental_summary: dict[str, Any] | None = None
    news_items: list[dict[str, Any]] | None = None


@router.get("/status")
def ai_status(settings: Settings = Depends(get_settings)) -> dict[str, Any]:
    return {
        "provider": settings.ai_provider,
        "model": settings.nvidia_model,
        "base_url": settings.nvidia_base_url,
        "configured": bool(settings.nvidia_api_key.strip()),
        "max_tokens": settings.nvidia_max_tokens,
    }


@router.post("/research/{symbol}", response_model=AIResearchReport)
def generate_ai_research(
    symbol: str,
    req: GenerateResearchRequest,
    settings: Settings = Depends(get_settings),
    _db: Session = Depends(get_db),
) -> AIResearchReport:
    client = NvidiaAIClient(settings=settings)
    try:
        return client.generate_stock_research(
            symbol=symbol,
            technical_snapshot=req.technical_snapshot,
            fundamental_summary=req.fundamental_summary,
            news_items=req.news_items,
        )
    except AIServiceError as exc:
        code = exc.status_code if exc.status_code in (400, 401, 403, 404, 429) else status.HTTP_502_BAD_GATEWAY
        raise HTTPException(status_code=code, detail=exc.message) from exc
