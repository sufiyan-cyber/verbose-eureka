"""Fundamental evaluation, provenance tracking, CSV import, and SQLite persistence."""

import csv
import io
import json
from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from stock_intel.db.models import FundamentalProfile

FundamentalTier = Literal[
    "Strong fundamentals",
    "Average fundamentals",
    "Weak fundamentals",
    "Insufficient data",
]

CORE_METRIC_KEYS = [
    "revenue_growth_yoy_pct",
    "profit_growth_yoy_pct",
    "ebitda_growth_yoy_pct",
    "operating_margin_pct",
    "roe_pct",
    "roce_pct",
    "debt_to_equity",
    "cash_flow_from_operations",
    "free_cash_flow",
    "promoter_pledging_pct",
]


class MetricWithProvenance(BaseModel):
    value: float | None = None
    unit: str = "%"
    source: str
    reporting_period: str
    retrieved_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class QuarterlyPeriodRecord(BaseModel):
    period: str
    revenue: float | None = None
    ebitda: float | None = None
    net_profit: float | None = None
    operating_margin_pct: float | None = None
    source: str
    retrieved_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class AnnualPeriodRecord(BaseModel):
    fiscal_year: str
    revenue: float | None = None
    ebitda: float | None = None
    net_profit: float | None = None
    roe_pct: float | None = None
    roce_pct: float | None = None
    cash_flow_from_operations: float | None = None
    free_cash_flow: float | None = None
    source: str
    retrieved_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class FundamentalFilterConfig(BaseModel):
    min_revenue_growth_yoy: float = 10.0
    min_profit_growth_yoy: float = 10.0
    min_ebitda_growth_yoy: float = 10.0
    min_operating_margin_pct: float = 10.0
    min_roe_pct: float = 15.0
    min_roce_pct: float = 15.0
    max_debt_to_equity: float = 0.8
    max_promoter_pledging_pct: float = 10.0
    require_positive_cfo: bool = True


class FundamentalInput(BaseModel):
    symbol: str
    exchange: str = "NSE"
    company_name: str | None = None
    sector: str | None = None
    metrics: dict[str, MetricWithProvenance] = Field(default_factory=dict)
    quarterly_performance: list[QuarterlyPeriodRecord] = Field(default_factory=list)
    annual_performance: list[AnnualPeriodRecord] = Field(default_factory=list)


class FundamentalProfileOut(BaseModel):
    symbol: str
    exchange: str
    company_name: str | None = None
    sector: str | None = None
    classification: FundamentalTier
    fundamental_score: float
    data_completeness_pct: float
    passes_filters: bool
    filter_notes: list[str] = Field(default_factory=list)
    metrics: dict[str, MetricWithProvenance] = Field(default_factory=dict)
    quarterly_performance: list[QuarterlyPeriodRecord] = Field(default_factory=list)
    annual_performance: list[AnnualPeriodRecord] = Field(default_factory=list)
    updated_at: datetime


def evaluate_fundamental_classification(
    metrics: dict[str, MetricWithProvenance],
    filters: FundamentalFilterConfig | None = None,
) -> tuple[FundamentalTier, float, float, bool, list[str]]:
    """
    Score and classify fundamental quality strictly from supplied metrics.
    Never invents missing values; missing data reduces completeness and forces 'Insufficient data' when < 50%.
    """
    cfg = filters or FundamentalFilterConfig()
    present_core = [k for k in CORE_METRIC_KEYS if k in metrics and metrics[k].value is not None]
    completeness = round((len(present_core) / len(CORE_METRIC_KEYS)) * 100.0, 1)

    if len(present_core) < 5:
        return (
            "Insufficient data",
            0.0,
            completeness,
            False,
            [f"Only {len(present_core)}/{len(CORE_METRIC_KEYS)} core metrics provided; minimum 5 required."],
        )

    score_points = 0.0
    max_points = 0.0
    notes: list[str] = []
    passes_all = True

    def _val(key: str) -> float | None:
        m = metrics.get(key)
        return m.value if m is not None else None

    rev = _val("revenue_growth_yoy_pct")
    if rev is not None:
        max_points += 12.0
        if rev >= cfg.min_revenue_growth_yoy:
            score_points += 12.0
        elif rev >= 0:
            score_points += 6.0
            passes_all = False
            notes.append(f"Revenue growth ({rev:.1f}%) below target ({cfg.min_revenue_growth_yoy:.1f}%).")
        else:
            passes_all = False
            notes.append(f"Negative revenue growth ({rev:.1f}%).")

    pat = _val("profit_growth_yoy_pct")
    if pat is not None:
        max_points += 14.0
        if pat >= cfg.min_profit_growth_yoy:
            score_points += 14.0
        elif pat >= 0:
            score_points += 6.0
            passes_all = False
            notes.append(f"Profit growth ({pat:.1f}%) below target ({cfg.min_profit_growth_yoy:.1f}%).")
        else:
            passes_all = False
            notes.append(f"Negative profit growth ({pat:.1f}%).")

    ebitda = _val("ebitda_growth_yoy_pct")
    if ebitda is not None:
        max_points += 10.0
        if ebitda >= cfg.min_ebitda_growth_yoy:
            score_points += 10.0
        elif ebitda >= 0:
            score_points += 5.0
            passes_all = False
        else:
            passes_all = False
            notes.append(f"Negative EBITDA growth ({ebitda:.1f}%).")

    opm = _val("operating_margin_pct")
    if opm is not None:
        max_points += 10.0
        if opm >= cfg.min_operating_margin_pct:
            score_points += 10.0
        elif opm >= 5.0:
            score_points += 5.0
            passes_all = False
        else:
            passes_all = False
            notes.append(f"Low operating margin ({opm:.1f}%).")

    roe = _val("roe_pct")
    if roe is not None:
        max_points += 12.0
        if roe >= cfg.min_roe_pct:
            score_points += 12.0
        elif roe >= 8.0:
            score_points += 6.0
            passes_all = False
        else:
            passes_all = False
            notes.append(f"Weak ROE ({roe:.1f}%).")

    roce = _val("roce_pct")
    if roce is not None:
        max_points += 12.0
        if roce >= cfg.min_roce_pct:
            score_points += 12.0
        elif roce >= 8.0:
            score_points += 6.0
            passes_all = False
        else:
            passes_all = False
            notes.append(f"Weak ROCE ({roce:.1f}%).")

    de = _val("debt_to_equity")
    if de is not None:
        max_points += 10.0
        if de <= cfg.max_debt_to_equity:
            score_points += 10.0
        elif de <= 1.5:
            score_points += 4.0
            passes_all = False
            notes.append(f"Elevated Debt/Equity ({de:.2f}x > {cfg.max_debt_to_equity:.2f}x).")
        else:
            passes_all = False
            notes.append(f"High Debt/Equity ({de:.2f}x).")

    cfo = _val("cash_flow_from_operations")
    if cfo is not None:
        max_points += 8.0
        if cfo > 0:
            score_points += 8.0
        else:
            if cfg.require_positive_cfo:
                passes_all = False
            notes.append(f"Negative/zero CFO ({cfo:.2f}).")

    fcf = _val("free_cash_flow")
    if fcf is not None:
        max_points += 6.0
        if fcf > 0:
            score_points += 6.0
        else:
            score_points += 2.0

    pledge = _val("promoter_pledging_pct")
    if pledge is not None:
        max_points += 6.0
        if pledge == 0.0:
            score_points += 6.0
        elif pledge <= cfg.max_promoter_pledging_pct:
            score_points += 4.0
        else:
            passes_all = False
            notes.append(f"High promoter pledging ({pledge:.1f}% > {cfg.max_promoter_pledging_pct:.1f}%).")

    score_0_100 = round((score_points / max_points) * 100.0, 2) if max_points > 0 else 0.0
    if score_0_100 >= 75.0:
        tier: FundamentalTier = "Strong fundamentals"
    elif score_0_100 >= 45.0:
        tier = "Average fundamentals"
    else:
        tier = "Weak fundamentals"

    return tier, score_0_100, completeness, passes_all, notes


def upsert_fundamental_profile(
    db: Session,
    payload: FundamentalInput,
    filters: FundamentalFilterConfig | None = None,
) -> FundamentalProfileOut:
    sym = payload.symbol.upper().strip()
    exch = payload.exchange.upper().strip() or "NSE"

    tier, score, completeness, passes, notes = evaluate_fundamental_classification(payload.metrics, filters=filters)
    metrics_serialized = json.dumps({k: v.model_dump(mode="json") for k, v in payload.metrics.items()})
    quarterly_serialized = json.dumps([q.model_dump(mode="json") for q in payload.quarterly_performance])
    annual_serialized = json.dumps([a.model_dump(mode="json") for a in payload.annual_performance])

    existing = db.execute(
        select(FundamentalProfile).where(
            FundamentalProfile.symbol == sym,
            FundamentalProfile.exchange == exch,
        )
    ).scalar_one_or_none()

    if existing is None:
        row = FundamentalProfile(
            symbol=sym,
            exchange=exch,
            company_name=payload.company_name,
            sector=payload.sector,
            classification=tier,
            fundamental_score=score,
            data_completeness_pct=completeness,
            metrics_json=metrics_serialized,
            quarterly_json=quarterly_serialized,
            annual_json=annual_serialized,
        )
        db.add(row)
    else:
        row = existing
        if payload.company_name:
            row.company_name = payload.company_name
        if payload.sector:
            row.sector = payload.sector
        row.classification = tier
        row.fundamental_score = score
        row.data_completeness_pct = completeness
        row.metrics_json = metrics_serialized
        row.quarterly_json = quarterly_serialized
        row.annual_json = annual_serialized

    db.commit()
    db.refresh(row)
    return _row_to_out(row, filters=filters)


def _row_to_out(row: FundamentalProfile, filters: FundamentalFilterConfig | None = None) -> FundamentalProfileOut:
    raw_metrics = json.loads(row.metrics_json or "{}")
    metrics = {k: MetricWithProvenance.model_validate(v) for k, v in raw_metrics.items()}
    quarterly = [QuarterlyPeriodRecord.model_validate(q) for q in json.loads(row.quarterly_json or "[]")]
    annual = [AnnualPeriodRecord.model_validate(a) for a in json.loads(row.annual_json or "[]")]
    tier, score, completeness, passes, notes = evaluate_fundamental_classification(metrics, filters=filters)

    return FundamentalProfileOut(
        symbol=row.symbol,
        exchange=row.exchange,
        company_name=row.company_name,
        sector=row.sector,
        classification=tier,
        fundamental_score=score,
        data_completeness_pct=completeness,
        passes_filters=passes,
        filter_notes=notes,
        metrics=metrics,
        quarterly_performance=quarterly,
        annual_performance=annual,
        updated_at=row.updated_at,
    )


def get_fundamental_profile(
    db: Session,
    symbol: str,
    exchange: str = "NSE",
    filters: FundamentalFilterConfig | None = None,
) -> FundamentalProfileOut | None:
    row = db.execute(
        select(FundamentalProfile).where(
            FundamentalProfile.symbol == symbol.upper().strip(),
            FundamentalProfile.exchange == exchange.upper().strip(),
        )
    ).scalar_one_or_none()
    return _row_to_out(row, filters=filters) if row else None


def list_fundamental_profiles(
    db: Session,
    filters: FundamentalFilterConfig | None = None,
) -> list[FundamentalProfileOut]:
    rows = db.execute(
        select(FundamentalProfile).order_by(FundamentalProfile.fundamental_score.desc())
    ).scalars().all()
    return [_row_to_out(r, filters=filters) for r in rows]


def parse_fundamentals_csv(csv_bytes: bytes) -> list[FundamentalInput]:
    """
    Parse verified fundamental metrics CSV with strict provenance columns:
    symbol, exchange, company_name, sector, source, reporting_period,
    plus any of the 10 CORE_METRIC_KEYS. Missing/blank values stay omitted (never fabricated).
    """
    try:
        text = csv_bytes.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = csv_bytes.decode("latin-1")

    reader = csv.DictReader(io.StringIO(text))
    if not reader.fieldnames:
        raise ValueError("Fundamentals CSV is empty.")

    now_utc = datetime.now(timezone.utc)
    outputs: list[FundamentalInput] = []
    unit_map = {
        "debt_to_equity": "x",
        "cash_flow_from_operations": "INR Cr",
        "free_cash_flow": "INR Cr",
    }

    for idx, row in enumerate(reader, start=2):
        norm = {k.strip().lower(): (v.strip() if v else "") for k, v in row.items() if k}
        sym = norm.get("symbol", "").upper()
        if not sym:
            raise ValueError(f"Row {idx} missing required 'symbol'.")
        source = norm.get("source") or ""
        period = norm.get("reporting_period") or ""
        if not source or not period:
            raise ValueError(f"Row {idx} ({sym}) must specify 'source' and 'reporting_period' for provenance.")

        metrics: dict[str, MetricWithProvenance] = {}
        for key in CORE_METRIC_KEYS:
            raw_val = norm.get(key, "")
            if raw_val != "":
                metrics[key] = MetricWithProvenance(
                    value=float(raw_val),
                    unit=unit_map.get(key, "%"),
                    source=source,
                    reporting_period=period,
                    retrieved_at=now_utc,
                )

        outputs.append(
            FundamentalInput(
                symbol=sym,
                exchange=(norm.get("exchange") or "NSE").upper(),
                company_name=norm.get("company_name") or None,
                sector=norm.get("sector") or None,
                metrics=metrics,
            )
        )
    return outputs
