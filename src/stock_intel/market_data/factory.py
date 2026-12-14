"""Provider factory so Upstox, Zerodha Kite, or future adapters plug in cleanly."""

import httpx
from sqlalchemy.orm import Session

from stock_intel.config import Settings, get_settings
from stock_intel.market_data.base import MarketDataError, MarketDataProvider
from stock_intel.market_data.upstox import UpstoxProvider


def get_market_data_provider(
    settings: Settings | None = None,
    db: Session | None = None,
    http_client: httpx.Client | None = None,
    provider_override: str | None = None,
) -> MarketDataProvider:
    cfg = settings or get_settings()
    name = (provider_override or cfg.market_data_provider or "upstox").strip().lower()

    if name == "upstox":
        return UpstoxProvider(
            access_token=cfg.effective_upstox_token(),
            cache_dir=cfg.cache_dir,
            db=db,
            http_client=http_client,
        )

    if name in ("zerodha", "kite"):
        raise MarketDataError(
            "Zerodha Kite Connect adapter is planned via MarketDataProvider interface; "
            "currently configured provider is Upstox.",
            provider=name,
        )

    raise MarketDataError(
        f"Unknown market data provider '{name}'. Supported: upstox.",
        provider=name,
    )
