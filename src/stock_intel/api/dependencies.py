"""FastAPI dependency injection and optional HTTP Basic Auth."""

import secrets
from typing import Annotated

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from sqlalchemy.orm import Session

from stock_intel.config import Settings, get_settings
from stock_intel.db.database import get_db
from stock_intel.market_data.base import MarketDataProvider
from stock_intel.market_data.factory import get_market_data_provider

_security = HTTPBasic(auto_error=False)


def verify_auth(
    credentials: Annotated[HTTPBasicCredentials | None, Depends(_security)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> None:
    if not settings.auth_enabled:
        return
    if credentials is None or not settings.dashboard_password:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required.",
            headers={"WWW-Authenticate": "Basic"},
        )
    user_ok = secrets.compare_digest(credentials.username.encode("utf-8"), settings.dashboard_username.encode("utf-8"))
    pass_ok = secrets.compare_digest(credentials.password.encode("utf-8"), settings.dashboard_password.encode("utf-8"))
    if not (user_ok and pass_ok):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid credentials.",
            headers={"WWW-Authenticate": "Basic"},
        )


def get_provider(
    db: Annotated[Session, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> MarketDataProvider:
    return get_market_data_provider(settings=settings, db=db)
