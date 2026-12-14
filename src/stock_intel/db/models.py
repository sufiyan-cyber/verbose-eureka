"""SQLAlchemy ORM models for watchlists, market data, technical scans, and alert deduplication."""

from datetime import datetime, timezone

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from stock_intel.db.database import Base


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Watchlist(Base):
    __tablename__ = "watchlists"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(120), unique=True, nullable=False)
    description: Mapped[str | None] = mapped_column(Text, nullable=True)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, onupdate=utcnow, nullable=False
    )

    items: Mapped[list["WatchlistItem"]] = relationship(
        "WatchlistItem",
        back_populates="watchlist",
        cascade="all, delete-orphan",
        order_by="WatchlistItem.symbol",
    )


class WatchlistItem(Base):
    __tablename__ = "watchlist_items"
    __table_args__ = (
        UniqueConstraint("watchlist_id", "symbol", "exchange", name="uq_watchlist_symbol_exchange"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    watchlist_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("watchlists.id", ondelete="CASCADE"), nullable=False, index=True
    )
    symbol: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    company_name: Mapped[str | None] = mapped_column(String(200), nullable=True)
    exchange: Mapped[str] = mapped_column(String(16), default="NSE", nullable=False)
    tradingview_symbol: Mapped[str | None] = mapped_column(String(64), nullable=True)
    category: Mapped[str | None] = mapped_column(String(100), nullable=True)
    instrument_key: Mapped[str | None] = mapped_column(String(64), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)

    watchlist: Mapped["Watchlist"] = relationship("Watchlist", back_populates="items")


class Instrument(Base):
    __tablename__ = "instruments"
    __table_args__ = (
        UniqueConstraint("provider", "exchange", "symbol", name="uq_provider_exchange_symbol"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    provider: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    exchange: Mapped[str] = mapped_column(String(16), nullable=False)
    symbol: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    instrument_key: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    isin: Mapped[str | None] = mapped_column(String(24), nullable=True)
    company_name: Mapped[str | None] = mapped_column(String(200), nullable=True)
    segment: Mapped[str | None] = mapped_column(String(32), nullable=True)
    instrument_type: Mapped[str | None] = mapped_column(String(32), nullable=True)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, onupdate=utcnow, nullable=False
    )


class OHLCVCandle(Base):
    __tablename__ = "ohlcv_candles"
    __table_args__ = (
        UniqueConstraint(
            "symbol", "exchange", "timeframe", "timestamp_ist",
            name="uq_candle_symbol_tf_ts",
        ),
        Index("ix_candle_lookup", "symbol", "exchange", "timeframe", "timestamp_ist"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    symbol: Mapped[str] = mapped_column(String(64), nullable=False)
    exchange: Mapped[str] = mapped_column(String(16), nullable=False)
    instrument_key: Mapped[str | None] = mapped_column(String(64), nullable=True)
    timeframe: Mapped[str] = mapped_column(String(16), nullable=False)
    timestamp_ist: Mapped[str] = mapped_column(String(32), nullable=False)
    open: Mapped[float] = mapped_column(Float, nullable=False)
    high: Mapped[float] = mapped_column(Float, nullable=False)
    low: Mapped[float] = mapped_column(Float, nullable=False)
    close: Mapped[float] = mapped_column(Float, nullable=False)
    volume: Mapped[float] = mapped_column(Float, nullable=False)
    oi: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    is_completed: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    provider: Mapped[str] = mapped_column(String(32), nullable=False)
    fetched_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)


class MarketFetchLog(Base):
    __tablename__ = "market_fetch_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    symbol: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    exchange: Mapped[str] = mapped_column(String(16), nullable=False)
    timeframe: Mapped[str] = mapped_column(String(16), nullable=False)
    provider: Mapped[str] = mapped_column(String(32), nullable=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False)
    candle_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    latest_candle_timestamp: Mapped[str | None] = mapped_column(String(32), nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    fetched_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)


class TechnicalScanRun(Base):
    __tablename__ = "technical_scan_runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    watchlist_id: Mapped[int | None] = mapped_column(
        Integer, ForeignKey("watchlists.id", ondelete="SET NULL"), nullable=True
    )
    timeframe: Mapped[str] = mapped_column(String(16), nullable=False)
    provider: Mapped[str] = mapped_column(String(32), nullable=False)
    total_symbols: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    succeeded_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    failed_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    signals_detected_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    fresh_crossover_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    status: Mapped[str] = mapped_column(String(24), default="completed", nullable=False)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    results: Mapped[list["TechnicalScanResult"]] = relationship(
        "TechnicalScanResult",
        back_populates="scan_run",
        cascade="all, delete-orphan",
    )


class TechnicalScanResult(Base):
    __tablename__ = "technical_scan_results"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    scan_run_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("technical_scan_runs.id", ondelete="CASCADE"), nullable=False, index=True
    )
    symbol: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    exchange: Mapped[str] = mapped_column(String(16), nullable=False)
    timeframe: Mapped[str] = mapped_column(String(16), nullable=False)
    latest_candle_timestamp: Mapped[str | None] = mapped_column(String(32), nullable=True)
    data_status: Mapped[str] = mapped_column(String(32), nullable=False)
    close_price: Mapped[float | None] = mapped_column(Float, nullable=True)
    pvt: Mapped[float | None] = mapped_column(Float, nullable=True)
    ema_pvt: Mapped[float | None] = mapped_column(Float, nullable=True)
    rsi_14: Mapped[float | None] = mapped_column(Float, nullable=True)
    ema_20: Mapped[float | None] = mapped_column(Float, nullable=True)
    ema_50: Mapped[float | None] = mapped_column(Float, nullable=True)
    ema_200: Mapped[float | None] = mapped_column(Float, nullable=True)
    macd: Mapped[float | None] = mapped_column(Float, nullable=True)
    macd_signal: Mapped[float | None] = mapped_column(Float, nullable=True)
    relative_volume: Mapped[float | None] = mapped_column(Float, nullable=True)
    dist_52w_high_pct: Mapped[float | None] = mapped_column(Float, nullable=True)
    dist_52w_low_pct: Mapped[float | None] = mapped_column(Float, nullable=True)
    rs_vs_nifty500: Mapped[float | None] = mapped_column(Float, nullable=True)
    crossover_timestamp: Mapped[str | None] = mapped_column(String(32), nullable=True)
    candles_since_crossover: Mapped[int | None] = mapped_column(Integer, nullable=True)
    pct_change_since_crossover: Mapped[float | None] = mapped_column(Float, nullable=True)
    signal_stage: Mapped[str] = mapped_column(String(32), default="neutral", nullable=False)
    signals_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    score_total: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    score_breakdown_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)

    scan_run: Mapped["TechnicalScanRun"] = relationship("TechnicalScanRun", back_populates="results")


class AlertDeduplication(Base):
    __tablename__ = "alert_deduplication"
    __table_args__ = (
        UniqueConstraint(
            "symbol", "exchange", "timeframe", "signal_type", "signal_candle_timestamp",
            name="uq_alert_dedup_key",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    symbol: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    exchange: Mapped[str] = mapped_column(String(16), nullable=False)
    timeframe: Mapped[str] = mapped_column(String(16), nullable=False)
    signal_type: Mapped[str] = mapped_column(String(64), nullable=False)
    signal_candle_timestamp: Mapped[str] = mapped_column(String(32), nullable=False)
    first_detected_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)
    scan_run_id: Mapped[int | None] = mapped_column(Integer, nullable=True)


class NewsArticle(Base):
    __tablename__ = "news_articles"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    url_hash: Mapped[str] = mapped_column(String(64), unique=True, nullable=False, index=True)
    title_norm: Mapped[str] = mapped_column(String(300), nullable=False, index=True)
    headline: Mapped[str] = mapped_column(String(500), nullable=False)
    summary: Mapped[str] = mapped_column(Text, default="", nullable=False)
    source: Mapped[str] = mapped_column(String(100), nullable=False, index=True)
    url: Mapped[str] = mapped_column(String(1000), nullable=False)
    published_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, index=True)
    fetched_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)
    category: Mapped[str] = mapped_column(String(80), nullable=False, index=True)
    is_macro: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False, index=True)
    macro_topic: Mapped[str | None] = mapped_column(String(80), nullable=True)
    affected_company_or_sector: Mapped[str] = mapped_column(String(200), default="Indian Equities", nullable=False)
    impact_score: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    impact_tier: Mapped[str] = mapped_column(String(24), default="Low impact", nullable=False)
    sentiment: Mapped[str] = mapped_column(String(24), default="Neutral", nullable=False)
    confirmed_or_speculative: Mapped[str] = mapped_column(String(24), default="Confirmed", nullable=False)
    explanation: Mapped[str] = mapped_column(Text, default="", nullable=False)
    ai_explanation: Mapped[str | None] = mapped_column(Text, nullable=True)


class FundamentalProfile(Base):
    __tablename__ = "fundamental_profiles"
    __table_args__ = (
        UniqueConstraint("symbol", "exchange", name="uq_fundamental_symbol_exchange"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    symbol: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    exchange: Mapped[str] = mapped_column(String(16), default="NSE", nullable=False)
    company_name: Mapped[str | None] = mapped_column(String(200), nullable=True)
    sector: Mapped[str | None] = mapped_column(String(100), nullable=True)
    classification: Mapped[str] = mapped_column(String(32), default="Insufficient data", nullable=False)
    fundamental_score: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    data_completeness_pct: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    metrics_json: Mapped[str] = mapped_column(Text, nullable=False)
    quarterly_json: Mapped[str] = mapped_column(Text, default="[]", nullable=False)
    annual_json: Mapped[str] = mapped_column(Text, default="[]", nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, onupdate=utcnow, nullable=False
    )


class BacktestRunRecord(Base):
    __tablename__ = "backtest_runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    symbol: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    exchange: Mapped[str] = mapped_column(String(16), default="NSE", nullable=False)
    timeframe: Mapped[str] = mapped_column(String(16), nullable=False)
    ema_period: Mapped[int] = mapped_column(Integer, default=50, nullable=False)
    total_signals: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    summary_json: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)

