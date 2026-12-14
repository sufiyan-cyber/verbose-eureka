"""Streamlit 8-Page Dashboard for NSE Stock Intelligence & Swing Trading Scanner."""

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from api_client import BackendClient

st.set_page_config(
    page_title="NSE Stock Intelligence & Swing Scanner",
    layout="wide",
)

client = BackendClient()

PAGES = [
    "Main Dashboard",
    "Technical Stock Scanner",
    "Stock Detail and Chart Analysis",
    "Fundamental Analysis",
    "Market News Intelligence",
    "BAC Analysis",
    "Historical Backtesting",
    "Settings",
]

with st.sidebar:
    st.title("Stock Intelligence")
    st.caption("Research & decision-support only. Never executes automated trades.")
    page = st.radio("Navigation", PAGES)
    st.divider()
    try:
        health = client.health()
        st.success(f"Backend: {health.get('status')} (v{health.get('version')})")
        st.write(f"Upstox: `{health.get('upstox_token_mode', 'unknown')}`")
        st.write(f"NVIDIA AI: {'Configured' if health.get('nvidia_configured') else 'Not Configured'}")
        st.write(f"Apify BAC: {'Configured' if health.get('apify_configured') else 'Local Reports Only'}")
    except Exception as exc:
        st.error(f"Backend unreachable: {exc}")


def _tv_url(symbol: str, exchange: str = "NSE") -> str:
    return f"https://www.tradingview.com/chart/?symbol={exchange}:{symbol}"


# =============================================================================
# 1. MAIN DASHBOARD
# =============================================================================
if page == "Main Dashboard":
    st.header("Main Dashboard")
    try:
        summary = client.dashboard_summary()
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Total Stocks Scanned", summary["total_stocks_scanned"])
        m2.metric("Fresh PVT Crossovers", summary["fresh_pvt_crossovers"])
        m3.metric("Early Accumulation", summary["early_accumulation_count"])
        m4.metric("Confirmed Bullish", summary["confirmed_bullish_count"])
        m5.metric("Recovery Candidates", summary["recovery_candidates_count"])

        if summary["latest_scan_timestamp"]:
            st.caption(
                f"Latest Scan Run #{summary['latest_scan_run_id']} | "
                f"Timeframe: `{summary['timeframe']}` | "
                f"Timestamp: `{summary['latest_scan_timestamp']}`"
            )
        else:
            st.info("No completed watchlist scans yet. Upload a CSV and run a scan in Technical Stock Scanner.")

        col_left, col_right = st.columns([3, 2])
        with col_left:
            st.subheader("Top 5 Technical Candidates")
            if summary["top_5_technical"]:
                df_top = pd.DataFrame(summary["top_5_technical"])
                st.dataframe(
                    df_top,
                    column_config={"tradingview_url": st.column_config.LinkColumn("TradingView")},
                    use_container_width=True,
                )
            else:
                st.info("Run a watchlist scan to populate Top 5 technical candidates.")

            st.subheader("Stocks with Strong Fundamentals")
            if summary["strong_fundamentals"]:
                st.dataframe(pd.DataFrame(summary["strong_fundamentals"]), use_container_width=True)
            else:
                st.info("No 'Strong fundamentals' profiles stored yet. Upload or add profiles under Fundamental Analysis.")

        with col_right:
            st.subheader("Important Market News")
            if summary["important_market_news"]:
                for n in summary["important_market_news"]:
                    st.markdown(
                        f"**[{n['impact_tier']} | {n['impact_score']}]** "
                        f"[{n['headline']}]({n['url']})  \n"
                        f"`{n['source']}` · `{n['category']}` · `{n['sentiment']}` · `{n['published_at']}`"
                    )
            else:
                st.info("Refresh feeds in Market News Intelligence to populate latest market news.")
    except Exception as exc:
        st.error(f"Failed loading dashboard summary: {exc}")


# =============================================================================
# 2. TECHNICAL STOCK SCANNER
# =============================================================================
elif page == "Technical Stock Scanner":
    st.header("Technical Stock Scanner")

    with st.expander("Upload / Update NSE Watchlist CSV", expanded=False):
        with st.form("csv_upload_form"):
            c1, c2 = st.columns(2)
            with c1:
                wl_name = st.text_input("Watchlist Name", value="NSE Swing Universe")
                mode = st.selectbox("Mode", ["replace", "create", "update"])
            with c2:
                desc = st.text_input("Description", value="")
                uploaded = st.file_uploader("Upload Watchlist CSV", type=["csv"])
            if st.form_submit_button("Upload & Validate CSV"):
                if uploaded is None:
                    st.error("Select a CSV file first.")
                else:
                    try:
                        res = client.upload_watchlist(
                            filename=uploaded.name,
                            file_bytes=uploaded.getvalue(),
                            name=wl_name,
                            mode=mode,
                            description=desc,
                        )
                        st.success(
                            f"Saved '{res['watchlist']['name']}' ({res['watchlist']['item_count']} symbols): "
                            f"+{res['added_count']} added, {res['updated_count']} updated, "
                            f"{res['skipped_duplicate_count']} duplicates, {res['invalid_row_count']} invalid."
                        )
                    except Exception as exc:
                        st.error(f"Upload failed: {exc}")

    watchlists = client.list_watchlists()
    if not watchlists:
        st.info("No watchlists found. Expand the CSV uploader above to create one.")
    else:
        c1, c2, c3 = st.columns(3)
        with c1:
            wl_id = st.selectbox(
                "Watchlist",
                options=[w["id"] for w in watchlists],
                format_func=lambda wid: next(f"{w['name']} ({w['item_count']})" for w in watchlists if w["id"] == wid),
            )
        with c2:
            timeframe = st.selectbox("Timeframe", ["4h", "1d"])
        with c3:
            refresh_data = st.checkbox("Refresh from Upstox Provider", value=False)

        if st.button("Run Technical Scan", type="primary"):
            with st.spinner("Scanning completed candles..."):
                try:
                    st.session_state["last_scan"] = client.scan_watchlist(
                        watchlist_id=wl_id,
                        timeframe=timeframe,
                        refresh_market_data=refresh_data,
                        only_completed_candles=True,
                    )
                except Exception as exc:
                    st.error(f"Scan error: {exc}")

        scan = st.session_state.get("last_scan")
        if scan:
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Scanned", scan["total_symbols"])
            k2.metric("Succeeded", scan["succeeded_count"])
            k3.metric("Fresh Crossovers", scan["fresh_crossover_count"])
            k4.metric("Failures", scan["failed_count"])

            f1, f2, f3 = st.columns(3)
            with f1:
                search_sym = st.text_input("Search Symbol", value="").strip().upper()
            with f2:
                stage_filter = st.selectbox(
                    "Signal Stage Filter",
                    [
                        "All",
                        "fresh_crossover",
                        "early_accumulation",
                        "confirmed_bullish",
                        "breakout",
                        "recovery_candidate",
                        "caution",
                        "neutral",
                    ],
                )
            with f3:
                min_score = st.slider("Min Score", 0, 100, 0)

            rows = []
            for r in scan["results"]:
                if search_sym and search_sym not in r["symbol"]:
                    continue
                if stage_filter != "All" and r["score"]["signal_stage"] != stage_filter:
                    continue
                if r["score"]["total_score"] < min_score:
                    continue
                sig_b = r["signals"]["signal_b"]
                rows.append(
                    {
                        "Symbol": r["symbol"],
                        "Score": r["score"]["total_score"],
                        "Stage": r["score"]["signal_stage"],
                        "Close": r["close_price"],
                        "PVT": r["pvt"],
                        "EMA_PVT(50)": r["ema_pvt"],
                        "Bullish Cross Date": sig_b["crossover_timestamp"],
                        "Bars Since Cross": sig_b["candles_since_crossover"],
                        "% Since Cross": sig_b["pct_change_since_crossover"],
                        "RVol": r["relative_volume"],
                        "RSI(14)": r["rsi_14"],
                        "A:Early": r["signals"]["signal_a"]["triggered"],
                        "B:FreshX": sig_b["triggered"],
                        "C:Trend": r["signals"]["signal_c"]["triggered"],
                        "D:VolAcc": r["signals"]["signal_d"]["triggered"],
                        "E:Breakout": r["signals"]["signal_e"]["triggered"],
                        "F:Recovery": r["signals"]["signal_f"]["triggered"],
                        "Data Status": r["data_status"],
                        "TradingView": _tv_url(r["symbol"], r["exchange"]),
                    }
                )
            st.dataframe(
                pd.DataFrame(rows),
                column_config={"TradingView": st.column_config.LinkColumn("TradingView Chart")},
                use_container_width=True,
            )
            if scan["failures"]:
                st.error("Market Data Retrieval Errors (no fabricated candles used):")
                st.dataframe(pd.DataFrame(scan["failures"]), use_container_width=True)


# =============================================================================
# 3. STOCK DETAIL AND CHART ANALYSIS (+ TradingView Validator + News + NVIDIA AI)
# =============================================================================
elif page == "Stock Detail and Chart Analysis":
    st.header("Stock Detail and Chart Analysis")
    tab_live, tab_tv_val = st.tabs(["Stock Chart, News & NVIDIA Research", "TradingView CSV Validation Utility"])

    with tab_live:
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            symbol = st.text_input("NSE Symbol", value="FORCEMOT").strip().upper()
        with c2:
            exchange = st.selectbox("Exchange", ["NSE", "BSE"])
        with c3:
            timeframe = st.selectbox("Timeframe", ["4h", "1d"])
        with c4:
            refresh = st.checkbox("Fetch Latest from Upstox", value=False)

        if st.button("Analyze Stock", type="primary") and symbol:
            try:
                st.session_state["detail_data"] = client.analyze_symbol(
                    symbol=symbol,
                    exchange=exchange,
                    timeframe=timeframe,
                    refresh_market_data=refresh,
                    only_completed_candles=True,
                )
            except Exception as exc:
                st.error(f"Analysis failed: {exc}")

        detail = st.session_state.get("detail_data")
        if detail:
            snap = detail["snapshot"]
            series_df = pd.DataFrame(detail["series"])
            st.markdown(
                f"**{snap['symbol']} ({snap['exchange']}, {snap['timeframe']})** · "
                f"[Open in TradingView]({_tv_url(snap['symbol'], snap['exchange'])}) · "
                f"Latest Completed Candle: `{snap['latest_candle_timestamp']}` · "
                f"Status: `{snap['data_status']}`"
            )
            k1, k2, k3, k4, k5 = st.columns(5)
            k1.metric("Close", snap["close_price"])
            k2.metric("Technical Score", f"{snap['score']['total_score']}/100")
            k3.metric("Signal Stage", snap["score"]["signal_stage"])
            k4.metric("RSI (14)", snap["rsi_14"])
            k5.metric("Rel Volume", snap["relative_volume"])

            if not series_df.empty:
                fig = make_subplots(
                    rows=3,
                    cols=1,
                    shared_xaxes=True,
                    vertical_spacing=0.04,
                    row_heights=[0.5, 0.25, 0.25],
                    subplot_titles=(f"{snap['symbol']} Candlestick", "Volume", "PVT & EMA 50 of PVT"),
                )
                fig.add_trace(
                    go.Candlestick(
                        x=series_df["timestamp"],
                        open=series_df["open"],
                        high=series_df["high"],
                        low=series_df["low"],
                        close=series_df["close"],
                        name="OHLC",
                    ),
                    row=1,
                    col=1,
                )
                fig.add_trace(go.Scatter(x=series_df["timestamp"], y=series_df["ema_20"], name="EMA 20"), row=1, col=1)
                fig.add_trace(go.Scatter(x=series_df["timestamp"], y=series_df["ema_50"], name="EMA 50"), row=1, col=1)
                fig.add_trace(go.Bar(x=series_df["timestamp"], y=series_df["volume"], name="Volume"), row=2, col=1)
                fig.add_trace(go.Scatter(x=series_df["timestamp"], y=series_df["pvt"], name="PVT"), row=3, col=1)
                fig.add_trace(go.Scatter(x=series_df["timestamp"], y=series_df["ema_pvt"], name="EMA 50 (PVT)", line=dict(dash="dot")), row=3, col=1)
                fig.update_layout(height=760, xaxis_rangeslider_visible=False)
                st.plotly_chart(fig, use_container_width=True)

            sc1, sc2 = st.columns(2)
            with sc1:
                st.subheader("Signals A–F Breakdown")
                st.json(snap["signals"])
            with sc2:
                st.subheader("Score Components")
                st.dataframe(pd.DataFrame(snap["score"]["components"]), use_container_width=True)

            # Connected News (non-blocking)
            st.subheader("Relevant Market & Sector News")
            stock_news = []
            try:
                stock_news = client.get_stock_news(snap["symbol"])
                if stock_news:
                    st.dataframe(
                        pd.DataFrame(stock_news)[
                            ["published_at", "source", "category", "impact_score", "sentiment", "headline", "url"]
                        ],
                        column_config={"url": st.column_config.LinkColumn("Article")},
                        use_container_width=True,
                    )
                else:
                    st.info("No matching recent news found in Market News Intelligence.")
            except Exception as exc:
                st.warning(f"News service unavailable (technical scan unaffected): {exc}")

            # Fundamentals summary
            fund_prof = client.get_fundamentals(snap["symbol"])
            st.subheader("Fundamental Summary")
            if fund_prof:
                st.write(
                    f"**{fund_prof['classification']}** (Score: {fund_prof['fundamental_score']}/100, "
                    f"Data Completeness: {fund_prof['data_completeness_pct']}%)"
                )
            else:
                st.info("No fundamental profile stored for this symbol (Insufficient data).")

            # On-demand NVIDIA AI Research Report
            st.subheader("NVIDIA AI Research Report (On-Demand)")
            if st.button("Generate NVIDIA AI Research Brief"):
                with st.spinner("Calling NVIDIA NIM API on retrieved data only..."):
                    try:
                        report = client.generate_ai_research(
                            symbol=snap["symbol"],
                            technical_snapshot=snap,
                            fundamental_summary=fund_prof,
                            news_items=stock_news,
                        )
                        st.json(report)
                    except Exception as exc:
                        st.error(f"NVIDIA AI generation failed: {exc}")

    with tab_tv_val:
        st.subheader("TradingView CSV Validation Utility (e.g. Force Motors 4H)")
        st.caption(
            "Upload an OHLCV CSV exported from TradingView (time, open, high, low, close, Volume) "
            "to inspect PVT, EMA 50 of PVT, exact crossover candles, scalar-reference parity, and export CSV."
        )
        with st.form("tv_val_form"):
            vc1, vc2, vc3 = st.columns(3)
            with vc1:
                tv_sym = st.text_input("Symbol Label", value="FORCEMOT")
            with vc2:
                tv_tf = st.text_input("Timeframe Label", value="4h")
            with vc3:
                tv_ema = st.number_input("EMA Period", min_value=5, max_value=200, value=50)
            tv_file = st.file_uploader("TradingView OHLCV CSV", type=["csv"], key="tv_csv_uploader")
            run_tv = st.form_submit_button("Validate PVT & EMA 50")

        if run_tv:
            if tv_file is None:
                st.error("Upload a TradingView CSV file first.")
            else:
                try:
                    vres = client.validate_tradingview_csv(
                        filename=tv_file.name,
                        file_bytes=tv_file.getvalue(),
                        symbol=tv_sym,
                        timeframe=tv_tf,
                        ema_period=int(tv_ema),
                    )
                    st.success(
                        f"Validated {vres['total_candles']} bars | Parity Verified: `{vres['parity_verified']}` "
                        f"(Max PVT diff: `{vres['reference_max_pvt_diff']:.2e}`, Max EMA diff: `{vres['reference_max_ema_diff']:.2e}`)"
                    )
                    c_bull, c_bear = st.columns(2)
                    with c_bull:
                        st.markdown("**Bullish Crossovers (PVT > EMA 50)**")
                        st.dataframe(pd.DataFrame(vres["bullish_crossovers"]), use_container_width=True)
                    with c_bear:
                        st.markdown("**Bearish Crossovers (PVT < EMA 50)**")
                        st.dataframe(pd.DataFrame(vres["bearish_crossovers"]), use_container_width=True)

                    st.dataframe(pd.DataFrame(vres["rows"]).tail(50), use_container_width=True)
                    st.download_button(
                        "Download Comparison CSV",
                        data=vres["csv_export"],
                        file_name=f"{tv_sym}_{tv_tf}_pvt_ema{tv_ema}_validation.csv",
                        mime="text/csv",
                    )
                except Exception as exc:
                    st.error(f"Validation failed: {exc}")


# =============================================================================
# 4. FUNDAMENTAL ANALYSIS
# =============================================================================
elif page == "Fundamental Analysis":
    st.header("Fundamental Analysis")
    with st.expander("Import Fundamental Data CSV (with Source & Reporting Period Provenance)"):
        f_file = st.file_uploader("Upload Fundamentals CSV", type=["csv"], key="fund_csv")
        if st.button("Import Fundamentals CSV") and f_file is not None:
            try:
                imported = client.upload_fundamentals_csv(f_file.name, f_file.getvalue())
                st.success(f"Imported/updated {len(imported)} company profiles.")
            except Exception as exc:
                st.error(f"Import failed: {exc}")

    fc1, fc2, fc3 = st.columns(3)
    with fc1:
        min_roe = st.number_input("Min ROE (%)", value=15.0)
    with fc2:
        min_roce = st.number_input("Min ROCE (%)", value=15.0)
    with fc3:
        max_de = st.number_input("Max Debt/Equity", value=0.8)

    try:
        profiles = client.list_fundamentals(min_roe=min_roe, min_roce=min_roce, max_de=max_de)
        if not profiles:
            st.info("No fundamental profiles saved yet.")
        else:
            summary_rows = [
                {
                    "Symbol": p["symbol"],
                    "Company": p["company_name"],
                    "Sector": p["sector"],
                    "Classification": p["classification"],
                    "Score": p["fundamental_score"],
                    "Completeness %": p["data_completeness_pct"],
                    "Passes Filters": p["passes_filters"],
                    "Updated": p["updated_at"],
                }
                for p in profiles
            ]
            st.dataframe(pd.DataFrame(summary_rows), use_container_width=True)
            sel = st.selectbox("Inspect Company Provenance", [p["symbol"] for p in profiles])
            if sel:
                chosen = next(p for p in profiles if p["symbol"] == sel)
                st.json(chosen["metrics"])
    except Exception as exc:
        st.error(f"Error loading fundamentals: {exc}")


# =============================================================================
# 5. MARKET NEWS INTELLIGENCE
# =============================================================================
elif page == "Market News Intelligence":
    st.header("Market News Intelligence (Independent)")
    if st.button("Refresh Permitted RSS & Official Feeds", type="primary"):
        with st.spinner("Fetching RSS feeds..."):
            try:
                rep = client.refresh_news()
                st.success(
                    f"Fetched {rep['fetched_raw_count']} raw items -> "
                    f"{rep['newly_saved_count']} new saved, "
                    f"{rep['deduplicated_skipped_count']} duplicates skipped."
                )
                if rep["source_errors"]:
                    st.warning("Some feeds returned errors (isolated):")
                    st.dataframe(pd.DataFrame(rep["source_errors"]), use_container_width=True)
            except Exception as exc:
                st.error(f"News refresh failed: {exc}")

    tab_all, tab_macro = st.tabs(["Company & Sector News", "Market-Wide Macro & Commodities"])
    with tab_all:
        nc1, nc2, nc3, nc4 = st.columns(4)
        with nc1:
            search_q = st.text_input("Search Keyword / Company", value="")
        with nc2:
            cat_filter = st.selectbox(
                "Category",
                [
                    "All",
                    "Earnings and financial performance",
                    "Large orders and contracts",
                    "Acquisitions and mergers",
                    "Fundraising and debt",
                    "Promoter transactions",
                    "Regulatory developments",
                    "Government policy",
                    "Commodity price movements",
                    "Management changes",
                    "Broker upgrades and downgrades",
                    "Litigation and penalties",
                    "Sector-wide developments",
                ],
            )
        with nc3:
            sent_filter = st.selectbox("Sentiment", ["All", "Positive", "Negative", "Neutral", "Mixed"])
        with nc4:
            min_imp = st.slider("Min Impact Score", 0, 100, 0)

        try:
            data = client.list_news(
                category=cat_filter,
                sentiment=sent_filter,
                macro_only=False,
                min_impact=float(min_imp),
                search=search_q,
            )
            items = data["items"]
            if items:
                st.dataframe(
                    pd.DataFrame(items)[
                        [
                            "published_at",
                            "source",
                            "affected_company_or_sector",
                            "category",
                            "impact_score",
                            "impact_tier",
                            "sentiment",
                            "confirmed_or_speculative",
                            "headline",
                            "url",
                        ]
                    ],
                    column_config={"url": st.column_config.LinkColumn("Original URL")},
                    use_container_width=True,
                )
            else:
                st.info("No matching news articles stored yet.")
        except Exception as exc:
            st.error(f"Failed loading news: {exc}")

    with tab_macro:
        try:
            macro_data = client.list_news(macro_only=True)
            if macro_data["items"]:
                st.dataframe(
                    pd.DataFrame(macro_data["items"])[
                        ["published_at", "macro_topic", "source", "impact_score", "sentiment", "headline", "explanation", "url"]
                    ],
                    column_config={"url": st.column_config.LinkColumn("Original URL")},
                    use_container_width=True,
                )
            else:
                st.info("No macro/commodity articles stored yet. Click Refresh above.")
        except Exception as exc:
            st.error(f"Failed loading macro news: {exc}")


# =============================================================================
# 6. BAC ANALYSIS (INDEPENDENT)
# =============================================================================
elif page == "BAC Analysis":
    st.header("BAC Analysis (Apify BSE Corporate Announcements — Independent)")
    st.caption("Preserved as a standalone catalyst scanner. Strictly decoupled from technical PVT/EMA scoring.")

    with st.expander("Run New Apify BSE Scan"):
        with st.form("bac_run_form"):
            bc1, bc2 = st.columns(2)
            with bc1:
                days_back = st.number_input("Days Back", min_value=1, max_value=30, value=1)
                max_results = st.number_input("Max Results", min_value=10, max_value=1000, value=100)
            with bc2:
                include_pdf = st.checkbox("Include Full PDF Text (extra Apify credits)", value=False)
                cats = st.multiselect(
                    "Categories",
                    ["Result", "Award of Order", "Acquisition", "Expansion", "Dividend", "Board Meeting"],
                    default=["Result", "Award of Order", "Acquisition", "Expansion", "Dividend"],
                )
            if st.form_submit_button("Run Apify BAC Scan"):
                try:
                    rep = client.run_bac_scan(
                        {
                            "days_back": int(days_back),
                            "max_results": int(max_results),
                            "include_pdf_text": include_pdf,
                            "categories": cats,
                        }
                    )
                    st.success(f"Completed BAC scan '{rep['report_id']}' ({len(rep['items'])} announcements).")
                except Exception as exc:
                    st.error(f"Apify BAC scan failed: {exc}")

    try:
        reports = client.list_bac_reports()
        if not reports:
            st.info("No BAC reports found in `bse_scans/`.")
        else:
            sel_id = st.selectbox("Select BAC Report", [r["report_id"] for r in reports])
            detail = client.get_bac_report(sel_id)
            if detail.get("markdown_report"):
                st.markdown(detail["markdown_report"])
            if detail.get("items"):
                st.subheader("Structured Announcements")
                st.dataframe(pd.DataFrame(detail["items"]), use_container_width=True)
    except Exception as exc:
        st.error(f"Failed loading BAC reports: {exc}")


# =============================================================================
# 7. HISTORICAL BACKTESTING
# =============================================================================
elif page == "Historical Backtesting":
    st.header("Historical Backtesting (No Look-Ahead Bias)")
    bc1, bc2, bc3, bc4 = st.columns(4)
    with bc1:
        bt_sym = st.text_input("Symbol", value="RELIANCE").strip().upper()
    with bc2:
        bt_tf = st.selectbox("Timeframe", ["4h", "1d"])
    with bc3:
        bt_cost = st.number_input("Tx Cost (bps/side)", value=10.0)
    with bc4:
        bt_slip = st.number_input("Slippage (bps/side)", value=10.0)

    if st.button("Run Crossover Backtest", type="primary") and bt_sym:
        with st.spinner("Simulating historical PVT/EMA50 crossovers..."):
            try:
                bt = client.run_backtest(
                    bt_sym,
                    {
                        "exchange": "NSE",
                        "timeframe": bt_tf,
                        "refresh_market_data": False,
                        "config": {
                            "ema_period": 50,
                            "entry_mode": "next_open",
                            "transaction_cost_bps_per_side": bt_cost,
                            "slippage_bps_per_side": bt_slip,
                            "in_sample_ratio": 0.7,
                            "primary_horizon": 20,
                        },
                    },
                )
                st.info(bt["verdict"])
                c_is, c_oos = st.columns(2)
                with c_is:
                    st.subheader("In-Sample Metrics")
                    st.write(
                        f"Signals: {bt['in_sample']['total_signals']} | "
                        f"Avg MFE: {bt['in_sample']['avg_mfe_pct']}% | "
                        f"Avg MAE: {bt['in_sample']['avg_mae_pct']}% | "
                        f"Max DD: {bt['in_sample']['max_drawdown_pct']}%"
                    )
                    st.dataframe(pd.DataFrame(bt["in_sample"]["horizons"]), use_container_width=True)
                with c_oos:
                    st.subheader("Out-of-Sample Metrics")
                    st.write(
                        f"Signals: {bt['out_of_sample']['total_signals']} | "
                        f"Avg MFE: {bt['out_of_sample']['avg_mfe_pct']}% | "
                        f"Avg MAE: {bt['out_of_sample']['avg_mae_pct']}% | "
                        f"Max DD: {bt['out_of_sample']['max_drawdown_pct']}%"
                    )
                    st.dataframe(pd.DataFrame(bt["out_of_sample"]["horizons"]), use_container_width=True)

                if bt["trades"]:
                    st.subheader("Historical Crossover Trades")
                    st.dataframe(pd.DataFrame(bt["trades"]), use_container_width=True)
            except Exception as exc:
                st.error(f"Backtest failed: {exc}")


# =============================================================================
# 8. SETTINGS
# =============================================================================
elif page == "Settings":
    st.header("Settings")
    try:
        cfg = client.get_settings()
        st.json(
            {
                "market_data_provider": cfg["market_data_provider"],
                "upstox_token_configured": cfg["upstox_token_configured"],
                "ai_provider": cfg["ai_provider"],
                "nvidia_configured": cfg["nvidia_configured"],
                "apify_configured": cfg["apify_configured"],
                "auth_enabled": cfg["auth_enabled"],
            }
        )
        with st.form("settings_form"):
            sc1, sc2 = st.columns(2)
            with sc1:
                tf = st.selectbox("Default Timeframe", ["4h", "1d"], index=0 if cfg["default_timeframe"] == "4h" else 1)
                only_comp = st.checkbox("Completed Candles Only", value=cfg["only_completed_candles"])
                pvt_ema = st.number_input("PVT EMA Period", value=int(cfg["pvt_ema_period"]), min_value=5, max_value=200)
                nv_model = st.text_input("NVIDIA Model ID", value=cfg["nvidia_model"])
            with sc2:
                w = cfg["weights"]
                w_pvt = st.number_input("Weight: PVT Crossover", value=float(w["pvt_crossover"]))
                w_vol = st.number_input("Weight: Volume Confirmation", value=float(w["volume_confirmation"]))
                w_tr = st.number_input("Weight: Price Trend", value=float(w["price_trend"]))
                w_brk = st.number_input("Weight: Breakout", value=float(w["breakout_behaviour"]))
                w_rs = st.number_input("Weight: Relative Strength", value=float(w["relative_strength"]))
                w_rsi = st.number_input("Weight: RSI & Momentum", value=float(w["rsi_momentum"]))
            if st.form_submit_button("Save Runtime Settings"):
                updated = client.update_settings(
                    {
                        "default_timeframe": tf,
                        "only_completed_candles": only_comp,
                        "pvt_ema_period": int(pvt_ema),
                        "nvidia_model": nv_model,
                        "weights": {
                            "pvt_crossover": w_pvt,
                            "volume_confirmation": w_vol,
                            "price_trend": w_tr,
                            "breakout_behaviour": w_brk,
                            "relative_strength": w_rs,
                            "rsi_momentum": w_rsi,
                        },
                    }
                )
                st.success("Runtime settings updated.")
    except Exception as exc:
        st.error(f"Failed loading settings: {exc}")
