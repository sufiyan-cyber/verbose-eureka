"""FastAPI application entrypoint."""

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from stock_intel import __version__
from stock_intel.api.routes import (
    ai,
    bac,
    backtest,
    fundamentals,
    health,
    market_data,
    news,
    settings_dashboard,
    technical,
    watchlists,
)
from stock_intel.config import get_settings
from stock_intel.db.database import init_db
from stock_intel.logging_config import configure_logging


@asynccontextmanager
async def lifespan(_app: FastAPI):
    configure_logging()
    init_db()
    yield


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title="Stock Intelligence & Swing Trading Scanner API",
        version=__version__,
        description="Self-hosted NSE stock intelligence backend (research & decision support only).",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(health.router)
    app.include_router(watchlists.router)
    app.include_router(market_data.router)
    app.include_router(technical.router)
    app.include_router(ai.router)
    app.include_router(bac.router)
    app.include_router(news.router)
    app.include_router(fundamentals.router)
    app.include_router(backtest.router)
    app.include_router(settings_dashboard.router)
    return app


app = create_app()
