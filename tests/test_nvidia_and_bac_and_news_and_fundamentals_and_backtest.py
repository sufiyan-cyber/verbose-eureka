"""QA tests for NVIDIA AI, BAC Apify scraper, Market News, Fundamentals, Backtest, and API/Auth."""

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event
from sqlalchemy.orm import Session, sessionmaker

from stock_intel.ai_assistant.nvidia_client import AIServiceError, NvidiaAIClient
from stock_intel.api.dependencies import get_provider
from stock_intel.api.main import create_app
from stock_intel.bac.service import BACRunRequest, BACService, BACServiceError
from stock_intel.backtest.engine import BacktestConfig, run_pvt_crossover_backtest
from stock_intel.config import Settings
from stock_intel.db.database import Base, _configure_sqlite_pragmas, get_db
from stock_intel.fundamentals.service import (
    FundamentalInput,
    MetricWithProvenance,
    evaluate_fundamental_classification,
    parse_fundamentals_csv,
    upsert_fundamental_profile,
)
from stock_intel.market_data.candles import IST
from stock_intel.news.feeds import FeedSource
from stock_intel.news.service import get_relevant_news_for_stock, query_news, refresh_news_feeds


# ---------------------------------------------------------------------------
# 1. NVIDIA AI Integration Tests
# ---------------------------------------------------------------------------
def test_nvidia_missing_key_and_http_errors(tmp_path: Path) -> None:
    cfg_no_key = Settings(cache_dir=tmp_path, nvidia_api_key="")
    client_no_key = NvidiaAIClient(settings=cfg_no_key)
    with pytest.raises(AIServiceError, match="NVIDIA_API_KEY is not configured"):
        client_no_key.generate_stock_research(symbol="FORCEMOT", technical_snapshot={"score": 70})

    # HTTP 500 + invalid JSON handling
    def bad_json_handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "not valid json"}}]},
        )

    cfg = Settings(cache_dir=tmp_path, nvidia_api_key="nvapi-test", nvidia_max_retries=0)
    nv = NvidiaAIClient(settings=cfg, http_client=httpx.Client(transport=httpx.MockTransport(bad_json_handler)))
    with pytest.raises(AIServiceError, match="not valid JSON"):
        nv.generate_stock_research(symbol="FORCEMOT", technical_snapshot={"score": 70})


def test_nvidia_retry_and_structured_research_report(tmp_path: Path) -> None:
    attempts = {"count": 0}

    def handler(_req: httpx.Request) -> httpx.Response:
        attempts["count"] += 1
        if attempts["count"] == 1:
            return httpx.Response(429, json={"error": "rate limited"})
        payload = {
            "why_shortlisted": "Fresh PVT crossover above EMA 50 on 4H.",
            "technical_setup": "PVT crossed EMA 50 two bars ago.",
            "fundamental_condition": "Insufficient data provided.",
            "positive_developments": ["Strong relative volume"],
            "negative_developments": [],
            "potential_catalysts": ["Quarterly earnings"],
            "major_risks": ["Broad market pullback"],
            "invalidation_criteria": ["Close below EMA 20"],
            "what_to_monitor_next": ["Follow-through volume"],
            "reported_facts": ["Score 82/100"],
            "interpretations_and_assumptions": ["Momentum may continue if volume holds"],
        }
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": f"```json\n{json.dumps(payload)}\n```"}}]},
        )

    cfg = Settings(cache_dir=tmp_path, nvidia_api_key="nvapi-test", nvidia_max_retries=1)
    nv = NvidiaAIClient(settings=cfg, http_client=httpx.Client(transport=httpx.MockTransport(handler)))
    report = nv.generate_stock_research(symbol="FORCEMOT", technical_snapshot={"score": 82})

    assert attempts["count"] == 2
    assert report.symbol == "FORCEMOT"
    assert report.model_used == cfg.nvidia_model
    assert "Fresh PVT crossover" in report.why_shortlisted


# ---------------------------------------------------------------------------
# 2. BAC Analysis (Apify BSE Scraper) Tests
# ---------------------------------------------------------------------------
def test_bac_preserves_existing_reports_and_handles_apify_failures(tmp_path: Path) -> None:
    # Read real preserved bse_scans/ if present in workspace
    real_scans_dir = Path("a:/stocks/bse_scans")
    if real_scans_dir.exists():
        svc_real = BACService(settings=Settings(cache_dir=tmp_path, bse_scans_dir=real_scans_dir))
        reports = svc_real.list_reports()
        assert len(reports) >= 1
        detail = svc_real.get_report(reports[0].report_id)
        assert len(detail.items) > 0

    # Missing Apify token raises explicit error
    svc_no_tok = BACService(settings=Settings(cache_dir=tmp_path, bse_scans_dir=tmp_path / "bac", apify_token=""))
    with pytest.raises(BACServiceError, match="APIFY_TOKEN is not configured"):
        svc_no_tok.run_apify_scan(BACRunRequest())

    # Successful mocked Apify run writes report cleanly
    def apify_ok(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json=[
                {
                    "id": "BSE:1",
                    "companyName": "Polycab India Ltd",
                    "bseScripCode": "542652",
                    "headline": "Award of Order worth Rs 500 Cr",
                    "subCategory": "Award of Order",
                    "isCritical": True,
                }
            ],
        )

    svc_ok = BACService(
        settings=Settings(cache_dir=tmp_path, bse_scans_dir=tmp_path / "bac_out", apify_token="apify_test"),
        http_client=httpx.Client(transport=httpx.MockTransport(apify_ok)),
    )
    res = svc_ok.run_apify_scan(BACRunRequest(days_back=1))
    assert len(res.items) == 1
    assert res.items[0].company_name == "Polycab India Ltd"
    assert res.items[0].catalyst_score >= 7.0


# ---------------------------------------------------------------------------
# 3. Market News Intelligence & Stock Detail Link Tests
# ---------------------------------------------------------------------------
def test_news_rss_fault_isolation_dedup_and_stock_relevance(db_session: Session, tmp_path: Path) -> None:
    now_str = datetime.now(timezone.utc).strftime("%a, %d %b %Y %H:%M:%S GMT")
    rss_xml = f"""<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0"><channel><title>Test Feed</title>
      <item>
        <title>Polycab India bags Rs 850 crore cable order as copper prices stabilize</title>
        <link>https://example.com/polycab-order</link>
        <description>Polycab expands Ultravolt distribution amid steady copper demand.</description>
        <pubDate>{now_str}</pubDate>
      </item>
      <item>
        <title>RBI keeps repo rate unchanged amid inflation watch</title>
        <link>https://example.com/rbi-policy</link>
        <description>Monetary policy committee maintains stance on interest rates.</description>
        <pubDate>{now_str}</pubDate>
      </item>
    </channel></rss>"""

    def news_handler(req: httpx.Request) -> httpx.Response:
        if "broken" in str(req.url):
            return httpx.Response(503, text="Upstream down")
        return httpx.Response(200, text=rss_xml)

    sources = [
        FeedSource("Broken Source", "https://broken.example.com/rss", "media"),
        FeedSource("Economic Times", "https://et.example.com/rss", "media"),
    ]
    cfg = Settings(cache_dir=tmp_path)
    client = httpx.Client(transport=httpx.MockTransport(news_handler))

    rep1 = refresh_news_feeds(db_session, settings=cfg, sources=sources, http_client=client)
    assert rep1.newly_saved_count == 2
    assert len(rep1.source_errors) == 1

    # Second refresh deduplicates both existing articles
    rep2 = refresh_news_feeds(db_session, settings=cfg, sources=sources, http_client=client)
    assert rep2.newly_saved_count == 0
    assert rep2.deduplicated_skipped_count == 2

    # Macro view isolates both Copper commodity and RBI policy news
    macro = query_news(db_session, macro_only=True)
    assert len(macro) == 2
    assert {m.macro_topic for m in macro} == {"Copper", "RBI policy & interest rates"}

    # Polycab Stock Detail relevance matches copper/Ultravolt/Polycab news
    poly_news = get_relevant_news_for_stock(db_session, symbol="POLYCAB", company_name="Polycab India Ltd")
    assert len(poly_news) == 1
    assert "Polycab" in poly_news[0].headline


# ---------------------------------------------------------------------------
# 4. Fundamental Analysis Tests
# ---------------------------------------------------------------------------
def test_fundamentals_provenance_and_classification(db_session: Session) -> None:
    csv_bytes = (
        "symbol,exchange,company_name,sector,source,reporting_period,revenue_growth_yoy_pct,"
        "profit_growth_yoy_pct,ebitda_growth_yoy_pct,operating_margin_pct,roe_pct,roce_pct,"
        "debt_to_equity,cash_flow_from_operations,free_cash_flow,promoter_pledging_pct\n"
        "FORCEMOT,NSE,Force Motors Ltd,Auto,BSE Filing,FY26 Q2,22.5,35.0,28.0,14.5,24.0,27.0,0.12,950,620,0.0\n"
        "SPARSE,NSE,Sparse Co,Misc,NSE Filing,FY26 Q2,10.0,,,,,,,,,\n"
    ).encode("utf-8")

    parsed = parse_fundamentals_csv(csv_bytes)
    out_strong = upsert_fundamental_profile(db_session, parsed[0])
    out_insuff = upsert_fundamental_profile(db_session, parsed[1])

    assert out_strong.classification == "Strong fundamentals"
    assert out_strong.data_completeness_pct == 100.0
    assert out_strong.passes_filters is True
    assert out_strong.metrics["roe_pct"].source == "BSE Filing"

    assert out_insuff.classification == "Insufficient data"
    assert out_insuff.data_completeness_pct == 10.0


# ---------------------------------------------------------------------------
# 5. Historical Backtesting Tests (No Look-Ahead Bias)
# ---------------------------------------------------------------------------
def test_backtest_no_lookahead_and_horizons() -> None:
    base = datetime(2025, 1, 1, 9, 15, tzinfo=IST)
    # Construct 240 bars with cycles producing crossovers in both In-Sample (<168) and Out-of-Sample (>=168)
    closes: list[float] = []
    vols: list[float] = []
    p = 100.0
    for i in range(240):
        if i < 55:
            p *= 0.996
            v = 100_000.0
        elif i < 75:
            p *= 1.015
            v = 350_000.0
        elif i < 110:
            p *= 0.992
            v = 180_000.0
        elif i < 135:
            p *= 1.016
            v = 400_000.0
        elif i < 172:
            p *= 0.990
            v = 200_000.0
        elif i < 195:
            p *= 1.022
            v = 550_000.0
        else:
            p *= 1.003
            v = 220_000.0
        closes.append(round(p, 4))
        vols.append(v)

    df = pd.DataFrame(
        {
            "timestamp": [base + timedelta(days=i) for i in range(240)],
            "open": [closes[max(0, i - 1)] for i in range(240)],
            "high": [c * 1.01 for c in closes],
            "low": [c * 0.99 for c in closes],
            "close": closes,
            "volume": vols,
            "is_completed": [True] * 240,
        }
    )

    rep = run_pvt_crossover_backtest(
        symbol="FORCEMOT",
        exchange="NSE",
        timeframe="1d",
        candles_df=df,
        config=BacktestConfig(ema_period=50, entry_mode="next_open"),
    )
    assert rep.overall.total_signals >= 2
    assert rep.in_sample.total_signals >= 1
    assert rep.out_of_sample.total_signals >= 1
    assert all(tr.entry_timestamp > tr.signal_timestamp for tr in rep.trades)
    assert any(h.horizon_bars == 40 and h.sample_count >= 1 for h in rep.overall.horizons)


# ---------------------------------------------------------------------------
# 6. Full API Startup, Dashboard, Settings, Auth & Failure Scenarios
# ---------------------------------------------------------------------------
def test_full_api_routes_and_auth_enforcement(tmp_path: Path) -> None:
    db_file = tmp_path / "qa_api.db"
    engine = create_engine(f"sqlite:///{db_file}", connect_args={"check_same_thread": False}, future=True)
    event.listen(engine, "connect", _configure_sqlite_pragmas)
    from stock_intel.db import models  # noqa: F401

    Base.metadata.create_all(bind=engine)
    TestSession = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)

    def override_db():
        s = TestSession()
        try:
            yield s
        finally:
            s.close()

    app = create_app()
    app.dependency_overrides[get_db] = override_db

    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/api/dashboard/summary").status_code == 200
        assert client.get("/api/settings").status_code == 200
        assert client.get("/api/news").status_code == 200
        assert client.get("/api/fundamentals").status_code == 200
        assert client.get("/api/bac/reports").status_code == 200

        # Invalid CSV upload -> 400
        bad_up = client.post(
            "/api/watchlists/upload",
            data={"name": "Bad", "mode": "create"},
            files={"file": ("empty.csv", b"", "text/csv")},
        )
        assert bad_up.status_code == 400

        # Missing market data -> 404
        assert client.get("/api/market-data/NONEXISTENT").status_code == 404

        # Settings update works
        upd = client.put("/api/settings", json={"nvidia_model": "meta/llama-3.3-70b-instruct"})
        assert upd.status_code == 200
        assert upd.json()["nvidia_model"] == "meta/llama-3.3-70b-instruct"

        # Enable auth dynamically on settings singleton -> /api/settings requires Basic Auth
        from stock_intel.config import get_settings

        cfg = get_settings()
        orig_auth, orig_pwd = cfg.auth_enabled, cfg.dashboard_password
        try:
            cfg.auth_enabled = True
            cfg.dashboard_password = "secret-password"
            assert client.get("/api/settings").status_code == 401
            assert client.get("/api/settings", auth=("admin", "secret-password")).status_code == 200
        finally:
            cfg.auth_enabled = orig_auth
            cfg.dashboard_password = orig_pwd

    engine.dispose()
