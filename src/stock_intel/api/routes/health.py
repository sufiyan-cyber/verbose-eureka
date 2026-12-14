"""Health & configuration status endpoint (never exposes secrets)."""

from fastapi import APIRouter, Depends
from sqlalchemy import text
from sqlalchemy.orm import Session

from stock_intel import __version__
from stock_intel.config import Settings, get_settings
from stock_intel.db.database import get_db

router = APIRouter(tags=["health"])


@router.get("/health")
def health_check(
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> dict:
    db_ok = False
    try:
        db.execute(text("SELECT 1"))
        db_ok = True
    except Exception:
        db_ok = False

    return {
        "status": "ok" if db_ok else "degraded",
        "version": __version__,
        "database_connected": db_ok,
        "market_data_provider": settings.market_data_provider,
        "upstox_token_configured": bool(settings.effective_upstox_token()),
        "upstox_token_mode": (
            "access_token"
            if settings.upstox_access_token.strip()
            else ("analytics_token" if settings.upstox_analytics_token.strip() else "unconfigured")
        ),
        "ai_provider": settings.ai_provider,
        "nvidia_configured": bool(settings.nvidia_api_key.strip()),
        "nvidia_model": settings.nvidia_model,
        "apify_configured": bool(settings.apify_token.strip()),
        "default_timeframe": settings.default_timeframe,
        "only_completed_candles": settings.only_completed_candles,
        "auth_enabled": settings.auth_enabled,
        "auto_trade_execution": False,
    }
