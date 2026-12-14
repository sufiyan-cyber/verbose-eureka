"""FastAPI application entrypoint."""

from contextlib import asynccontextmanager

from fastapi import FastAPI

from stock_intel import __version__
from stock_intel.api.routes import health, market_data, technical, watchlists
from stock_intel.db.database import init_db
from stock_intel.logging_config import configure_logging


@asynccontextmanager
async def lifespan(_app: FastAPI):
    configure_logging()
    init_db()
    yield


def create_app() -> FastAPI:
    app = FastAPI(
        title="Stock Intelligence & Swing Trading Scanner API",
        version=__version__,
        description="Self-hosted NSE stock intelligence backend (research & decision support only).",
        lifespan=lifespan,
    )
    app.include_router(health.router)
    app.include_router(watchlists.router)
    app.include_router(market_data.router)
    app.include_router(technical.router)
    return app


app = create_app()
