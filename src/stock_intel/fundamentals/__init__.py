"""Fundamental Analysis module with strict provenance and zero fabricated data."""

from stock_intel.fundamentals.service import (
    AnnualPeriodRecord,
    FundamentalFilterConfig,
    FundamentalInput,
    FundamentalProfileOut,
    MetricWithProvenance,
    QuarterlyPeriodRecord,
    evaluate_fundamental_classification,
    get_fundamental_profile,
    list_fundamental_profiles,
    parse_fundamentals_csv,
    upsert_fundamental_profile,
)

__all__ = [
    "AnnualPeriodRecord",
    "FundamentalFilterConfig",
    "FundamentalInput",
    "FundamentalProfileOut",
    "MetricWithProvenance",
    "QuarterlyPeriodRecord",
    "evaluate_fundamental_classification",
    "get_fundamental_profile",
    "list_fundamental_profiles",
    "parse_fundamentals_csv",
    "upsert_fundamental_profile",
]
