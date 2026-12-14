"""Typed application configuration loaded from environment variables."""

from functools import lru_cache
from pathlib import Path
from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class TechnicalWeights(BaseSettings):
    """Configurable weights for technical scoring out of 100."""

    pvt_crossover: float = Field(default=25.0, ge=0.0, le=100.0)
    volume_confirmation: float = Field(default=20.0, ge=0.0, le=100.0)
    price_trend: float = Field(default=20.0, ge=0.0, le=100.0)
    breakout_behaviour: float = Field(default=15.0, ge=0.0, le=100.0)
    relative_strength: float = Field(default=10.0, ge=0.0, le=100.0)
    rsi_momentum: float = Field(default=10.0, ge=0.0, le=100.0)

    def total(self) -> float:
        return (
            self.pvt_crossover
            + self.volume_confirmation
            + self.price_trend
            + self.breakout_behaviour
            + self.relative_strength
            + self.rsi_momentum
        )

    def normalized(self) -> "TechnicalWeights":
        total = self.total()
        if total <= 0:
            return TechnicalWeights()
        factor = 100.0 / total
        return TechnicalWeights(
            pvt_crossover=self.pvt_crossover * factor,
            volume_confirmation=self.volume_confirmation * factor,
            price_trend=self.price_trend * factor,
            breakout_behaviour=self.breakout_behaviour * factor,
            relative_strength=self.relative_strength * factor,
            rsi_momentum=self.rsi_momentum * factor,
        )


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Application
    app_env: str = "development"
    app_host: str = "127.0.0.1"
    app_port: int = 8000
    backend_url: str = "http://127.0.0.1:8000"

    # Persistence
    database_url: str = "sqlite:///./data/stock_intel.db"
    cache_dir: Path = Path("./data/cache")

    # Security (never expose secrets to frontend)
    auth_enabled: bool = False
    dashboard_username: str = "admin"
    dashboard_password: str = ""

    # Market Data Provider
    market_data_provider: str = "upstox"
    upstox_api_key: str = ""
    upstox_api_secret: str = ""
    upstox_redirect_uri: str = "http://127.0.0.1:8000/api/auth/upstox/callback"
    upstox_access_token: str = ""

    # Market Data Behaviour
    default_exchange: str = "NSE"
    default_timeframe: str = "4h"
    benchmark_symbol: str = "NIFTY 500"
    ohlcv_lookback_days: int = Field(default=365, ge=30, le=3650)
    only_completed_candles: bool = True

    # Technical Indicator Parameters
    pvt_ema_period: int = Field(default=50, ge=5, le=200)
    rsi_period: int = Field(default=14, ge=2, le=50)
    ema_fast_period: int = Field(default=20, ge=2, le=100)
    ema_mid_period: int = Field(default=50, ge=5, le=200)
    ema_slow_period: int = Field(default=200, ge=20, le=400)
    avg_volume_period: int = Field(default=20, ge=5, le=100)
    breakout_lookback_bars: int = Field(default=20, ge=5, le=120)

    # Technical Scoring Weights
    weight_pvt_crossover: float = 25.0
    weight_volume_confirmation: float = 20.0
    weight_price_trend: float = 20.0
    weight_breakout_behaviour: float = 15.0
    weight_relative_strength: float = 10.0
    weight_rsi_momentum: float = 10.0

    # AI (Phase 6)
    ai_provider: str = "gemini"
    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.5-flash"

    # Automation (Phase 7)
    scheduler_enabled: bool = False
    scan_cron_ist: str = "45 15 * * 1-5"

    @model_validator(mode="after")
    def _ensure_dirs(self) -> "Settings":
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        return self

    def technical_weights(self) -> TechnicalWeights:
        return TechnicalWeights(
            pvt_crossover=self.weight_pvt_crossover,
            volume_confirmation=self.weight_volume_confirmation,
            price_trend=self.weight_price_trend,
            breakout_behaviour=self.weight_breakout_behaviour,
            relative_strength=self.weight_relative_strength,
            rsi_momentum=self.weight_rsi_momentum,
        )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
