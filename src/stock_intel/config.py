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
    cors_origins: list[str] = Field(
        default_factory=lambda: ["http://127.0.0.1:8501", "http://localhost:8501"]
    )

    # Persistence
    database_url: str = "sqlite:///./data/stock_intel.db"
    cache_dir: Path = Path("./data/cache")
    bse_scans_dir: Path = Path("./bse_scans")

    # Security (never expose secrets to frontend)
    auth_enabled: bool = False
    dashboard_username: str = "admin"
    dashboard_password: str = ""

    # Market Data Provider ("upstox" | future: "zerodha")
    market_data_provider: str = "upstox"
    upstox_api_key: str = ""
    upstox_api_secret: str = ""
    upstox_redirect_uri: str = "http://127.0.0.1:8000/api/auth/upstox/callback"
    upstox_access_token: str = ""
    upstox_analytics_token: str = ""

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

    # NVIDIA AI Research Assistant (configurable, never used for deterministic math)
    ai_provider: str = "nvidia"
    nvidia_api_key: str = ""
    nvidia_base_url: str = "https://integrate.api.nvidia.com/v1"
    nvidia_model: str = "meta/llama-3.1-70b-instruct"
    nvidia_max_tokens: int = Field(default=1400, ge=128, le=8192)
    nvidia_temperature: float = Field(default=0.2, ge=0.0, le=1.0)
    nvidia_timeout_seconds: float = Field(default=30.0, ge=5.0, le=120.0)
    nvidia_max_retries: int = Field(default=2, ge=0, le=5)

    # Apify BAC / BSE Scraper (preserved as independent module)
    apify_token: str = ""
    apify_bse_actor: str = "guiltless_baluster~india-corporate-announcements"

    # Independent Market News Intelligence
    news_cache_ttl_minutes: int = Field(default=30, ge=5, le=720)
    news_request_timeout_seconds: float = Field(default=15.0, ge=3.0, le=60.0)

    # Automation Scheduler
    scheduler_enabled: bool = False
    scan_cron_ist: str = "45 15 * * 1-5"

    @model_validator(mode="after")
    def _ensure_dirs(self) -> "Settings":
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        return self

    def effective_upstox_token(self) -> str:
        """Prefer UPSTOX_ACCESS_TOKEN, falling back to free UPSTOX_ANALYTICS_TOKEN."""
        return (self.upstox_access_token or self.upstox_analytics_token or "").strip()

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
