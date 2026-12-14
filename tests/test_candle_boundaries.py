"""Phase 1 tests: NSE candle boundaries, 4H resampling, and freshness status."""

from datetime import datetime

import pandas as pd

from stock_intel.market_data.candles import (
    IST,
    evaluate_data_freshness,
    is_candle_completed,
    resample_to_nse_4h,
)


def test_nse_4h_and_1d_completed_candle_boundaries() -> None:
    # Monday 2026-12-14 at 13:20 IST
    now_1320 = datetime(2026, 12, 14, 13, 20, tzinfo=IST)
    morning_4h = datetime(2026, 12, 14, 9, 15, tzinfo=IST)
    afternoon_4h = datetime(2026, 12, 14, 13, 15, tzinfo=IST)
    prev_day_1d = datetime(2026, 12, 11, 0, 0, tzinfo=IST)
    today_1d = datetime(2026, 12, 14, 0, 0, tzinfo=IST)

    assert is_candle_completed(morning_4h, "4h", now_1320) is True
    assert is_candle_completed(afternoon_4h, "4h", now_1320) is False
    assert is_candle_completed(prev_day_1d, "1d", now_1320) is True
    assert is_candle_completed(today_1d, "1d", now_1320) is False

    # After NSE close 15:35 IST
    now_1535 = datetime(2026, 12, 14, 15, 35, tzinfo=IST)
    assert is_candle_completed(afternoon_4h, "4h", now_1535) is True
    assert is_candle_completed(today_1d, "1d", now_1535) is True


def test_resample_to_nse_4h_buckets() -> None:
    # Hourly bars for one NSE session
    rows = [
        {"timestamp": "2026-12-14T09:15:00+05:30", "open": 100, "high": 103, "low": 99, "close": 102, "volume": 1000},
        {"timestamp": "2026-12-14T10:15:00+05:30", "open": 102, "high": 106, "low": 101, "close": 105, "volume": 1500},
        {"timestamp": "2026-12-14T11:15:00+05:30", "open": 105, "high": 107, "low": 104, "close": 106, "volume": 1200},
        {"timestamp": "2026-12-14T12:15:00+05:30", "open": 106, "high": 108, "low": 105, "close": 107, "volume": 1300},
        {"timestamp": "2026-12-14T13:15:00+05:30", "open": 107, "high": 110, "low": 106, "close": 109, "volume": 2000},
        {"timestamp": "2026-12-14T14:15:00+05:30", "open": 109, "high": 111, "low": 108, "close": 110, "volume": 2500},
    ]
    res = resample_to_nse_4h(pd.DataFrame(rows), now_ist=datetime(2026, 12, 14, 16, 0, tzinfo=IST))
    assert len(res) == 2
    assert res.iloc[0]["timestamp"].strftime("%H:%M") == "09:15"
    assert res.iloc[0]["open"] == 100
    assert res.iloc[0]["high"] == 108
    assert res.iloc[0]["close"] == 107
    assert res.iloc[0]["volume"] == 5000

    assert res.iloc[1]["timestamp"].strftime("%H:%M") == "13:15"
    assert res.iloc[1]["open"] == 107
    assert res.iloc[1]["close"] == 110
    assert res.iloc[1]["volume"] == 4500


def test_data_freshness_classification() -> None:
    now_market = datetime(2026, 12, 14, 11, 30, tzinfo=IST)
    status_live, delayed_live, _ = evaluate_data_freshness(
        datetime(2026, 12, 14, 9, 15, tzinfo=IST), "4h", now_ist=now_market
    )
    assert status_live == "intraday_live"
    assert delayed_live is False

    status_old, delayed_old, _ = evaluate_data_freshness(
        datetime(2026, 12, 1, 9, 15, tzinfo=IST), "4h", now_ist=now_market
    )
    assert status_old == "delayed"
    assert delayed_old is True
