"""Streamlit UI for Phase 1 & Phase 2: CSV Watchlists, Market Data Status, PVT/EMA50 Charts, and Technical Scanner."""

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from api_client import BackendClient

st.set_page_config(
    page_title="Stock Intelligence & Swing Scanner (NSE)",
    layout="wide",
)

client = BackendClient()

st.title("NSE Stock Intelligence & Swing Trading Scanner")
st.caption("Research & decision-support platform only. Never executes automated trades.")

with st.sidebar:
    st.header("Navigation")
    page = st.radio(
        "Section",
        [
            "Watchlists & CSV Upload (Phase 1)",
            "Technical Scanner (Phase 2)",
            "Stock Detail & PVT Chart (Phase 2)",
        ],
    )
    st.divider()
    try:
        health = client.health()
        st.success(f"Backend: {health.get('status')} (v{health.get('version')})")
        st.write(f"Provider: `{health.get('market_data_provider')}`")
        st.write(f"Upstox Token: {'Configured' if health.get('upstox_token_configured') else 'Not Configured'}")
    except Exception as exc:
        st.error(f"Backend unreachable: {exc}")

if page == "Watchlists & CSV Upload (Phase 1)":
    st.subheader("Upload NSE Watchlist CSV")
    with st.form("csv_upload_form"):
        col1, col2 = st.columns(2)
        with col1:
            wl_name = st.text_input("Watchlist Name", value="NSE Swing Universe")
            mode = st.selectbox("Upload Mode", ["replace", "create", "update"])
        with col2:
            description = st.text_input("Description (optional)", value="")
            uploaded = st.file_uploader("Upload CSV", type=["csv"])
        submitted = st.form_submit_button("Upload & Validate CSV")

    if submitted:
        if uploaded is None:
            st.error("Please select a CSV file first.")
        else:
            try:
                res = client.upload_watchlist(
                    filename=uploaded.name,
                    file_bytes=uploaded.getvalue(),
                    name=wl_name,
                    mode=mode,
                    description=description,
                )
                st.success(
                    f"Saved '{res['watchlist']['name']}' ({res['watchlist']['item_count']} symbols): "
                    f"+{res['added_count']} added, {res['updated_count']} updated, "
                    f"{res['skipped_duplicate_count']} duplicates skipped, "
                    f"{res['invalid_row_count']} invalid rows."
                )
                if res["duplicates"]:
                    st.warning("Duplicate rows detected and skipped:")
                    st.dataframe(pd.DataFrame(res["duplicates"]), use_container_width=True)
                if res["invalid_rows"]:
                    st.error("Invalid rows rejected:")
                    st.dataframe(pd.DataFrame(res["invalid_rows"]), use_container_width=True)
            except Exception as exc:
                st.error(f"Upload failed: {exc}")

    st.subheader("Saved Watchlists")
    try:
        watchlists = client.list_watchlists()
        if not watchlists:
            st.info("No watchlists saved yet. Upload a CSV above.")
        else:
            st.dataframe(pd.DataFrame(watchlists), use_container_width=True)
            sel_id = st.selectbox(
                "Inspect Watchlist",
                options=[w["id"] for w in watchlists],
                format_func=lambda wid: next(w["name"] for w in watchlists if w["id"] == wid),
            )
            if sel_id:
                detail = client.get_watchlist(sel_id)
                st.dataframe(pd.DataFrame(detail["items"]), use_container_width=True)
    except Exception as exc:
        st.error(f"Failed loading watchlists: {exc}")

elif page == "Technical Scanner (Phase 2)":
    st.subheader("Technical Scanner (PVT / EMA 50 / Signals A–E)")
    try:
        watchlists = client.list_watchlists()
    except Exception as exc:
        st.error(f"Could not fetch watchlists: {exc}")
        watchlists = []

    if not watchlists:
        st.info("Create or upload a watchlist first.")
    else:
        col1, col2, col3 = st.columns(3)
        with col1:
            wl_id = st.selectbox(
                "Watchlist",
                options=[w["id"] for w in watchlists],
                format_func=lambda wid: next(w["name"] for w in watchlists if w["id"] == wid),
            )
        with col2:
            timeframe = st.selectbox("Timeframe", ["4h", "1d"])
        with col3:
            refresh_data = st.checkbox("Refresh from Market Data Provider", value=False)

        if st.button("Run Technical Scan", type="primary"):
            with st.spinner("Scanning watchlist on completed candles..."):
                try:
                    scan = client.scan_watchlist(
                        watchlist_id=wl_id,
                        timeframe=timeframe,
                        refresh_market_data=refresh_data,
                        only_completed_candles=True,
                    )
                    m1, m2, m3, m4 = st.columns(4)
                    m1.metric("Symbols Scanned", scan["total_symbols"])
                    m2.metric("Succeeded", scan["succeeded_count"])
                    m3.metric("Fresh Crossovers", scan["fresh_crossover_count"])
                    m4.metric("Failures", scan["failed_count"])

                    if scan["results"]:
                        rows = []
                        for r in scan["results"]:
                            sig_b = r["signals"]["signal_b"]
                            rows.append(
                                {
                                    "Symbol": r["symbol"],
                                    "Close": r["close_price"],
                                    "Score": r["score"]["total_score"],
                                    "Stage": r["score"]["signal_stage"],
                                    "PVT": r["pvt"],
                                    "EMA_PVT(50)": r["ema_pvt"],
                                    "Crossover Date": sig_b["crossover_timestamp"],
                                    "Bars Since Cross": sig_b["candles_since_crossover"],
                                    "% Since Cross": sig_b["pct_change_since_crossover"],
                                    "RVol": r["relative_volume"],
                                    "RSI(14)": r["rsi_14"],
                                    "Data Status": r["data_status"],
                                }
                            )
                        st.dataframe(pd.DataFrame(rows), use_container_width=True)

                    if scan["failures"]:
                        st.error("Symbols with market data errors (no fabricated fallback used):")
                        st.dataframe(pd.DataFrame(scan["failures"]), use_container_width=True)
                except Exception as exc:
                    st.error(f"Scan failed: {exc}")

elif page == "Stock Detail & PVT Chart (Phase 2)":
    st.subheader("Stock Detail: Candlestick, PVT & EMA 50 of PVT")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        symbol = st.text_input("NSE Symbol", value="RELIANCE").strip().upper()
    with c2:
        exchange = st.selectbox("Exchange", ["NSE", "BSE"])
    with c3:
        timeframe = st.selectbox("Timeframe", ["4h", "1d"])
    with c4:
        refresh = st.checkbox("Fetch Latest from Provider", value=False)

    if st.button("Analyze Symbol", type="primary") and symbol:
        try:
            data = client.analyze_symbol(
                symbol=symbol,
                exchange=exchange,
                timeframe=timeframe,
                refresh_market_data=refresh,
                only_completed_candles=True,
            )
            snap = data["snapshot"]
            series_df = pd.DataFrame(data["series"])

            st.info(
                f"Latest Completed Candle: `{snap['latest_candle_timestamp']}` | "
                f"Data Status: `{snap['data_status']}` | "
                f"Completed Bars: `{snap['completed_candle_count']}`"
            )

            k1, k2, k3, k4, k5 = st.columns(5)
            k1.metric("Close", snap["close_price"])
            k2.metric("Technical Score", f"{snap['score']['total_score']}/100")
            k3.metric("Stage", snap["score"]["signal_stage"])
            k4.metric("RSI (14)", snap["rsi_14"])
            k5.metric("Rel Volume", snap["relative_volume"])

            if not series_df.empty:
                fig = make_subplots(
                    rows=3,
                    cols=1,
                    shared_xaxes=True,
                    vertical_spacing=0.04,
                    row_heights=[0.5, 0.25, 0.25],
                    subplot_titles=(f"{symbol} ({timeframe})", "Volume", "PVT & EMA 50 of PVT"),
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
                fig.add_trace(
                    go.Scatter(x=series_df["timestamp"], y=series_df["ema_20"], name="EMA 20", line=dict(width=1.2)),
                    row=1,
                    col=1,
                )
                fig.add_trace(
                    go.Scatter(x=series_df["timestamp"], y=series_df["ema_50"], name="EMA 50", line=dict(width=1.2)),
                    row=1,
                    col=1,
                )
                fig.add_trace(
                    go.Bar(x=series_df["timestamp"], y=series_df["volume"], name="Volume"),
                    row=2,
                    col=1,
                )
                fig.add_trace(
                    go.Scatter(x=series_df["timestamp"], y=series_df["pvt"], name="PVT", line=dict(width=1.8)),
                    row=3,
                    col=1,
                )
                fig.add_trace(
                    go.Scatter(x=series_df["timestamp"], y=series_df["ema_pvt"], name="EMA 50 (PVT)", line=dict(width=1.8, dash="dot")),
                    row=3,
                    col=1,
                )
                fig.update_layout(height=780, xaxis_rangeslider_visible=False)
                st.plotly_chart(fig, use_container_width=True)

            st.subheader("Signal Breakdown")
            st.json(snap["signals"])
            st.subheader("Score Components")
            st.dataframe(pd.DataFrame(snap["score"]["components"]), use_container_width=True)
        except Exception as exc:
            st.error(f"Analysis failed: {exc}")
