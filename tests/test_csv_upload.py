"""Phase 1 tests: CSV parsing, symbol validation, duplicate detection, and watchlist modes."""

from sqlalchemy.orm import Session

from stock_intel.watchlist.csv_parser import parse_watchlist_csv
from stock_intel.watchlist.service import list_watchlists, save_watchlist_from_csv


def test_csv_parse_normalizes_and_detects_duplicates() -> None:
    csv_data = (
        "Symbol,Company Name,Exchange,TradingView Symbol,Category\n"
        "reliance,Reliance Industries,NSE,NSE:RELIANCE,Energy\n"
        "NSE:TCS,Tata Consultancy Services,,NSE:TCS,IT\n"
        "infy.ns,Infosys,,NSE:INFY,IT\n"
        "m&m,Mahindra & Mahindra,NSE,,Auto\n"
        "RELIANCE,Duplicate Reliance,NSE,,Energy\n"
        "BAD$SYM,Broken Corp,NSE,,\n"
        "AAPL,Apple Inc,NASDAQ,,US Tech\n"
    ).encode("utf-8")

    parsed = parse_watchlist_csv(csv_data)

    assert parsed.total_rows == 7
    assert [r.symbol for r in parsed.valid_rows] == ["RELIANCE", "TCS", "INFY", "M&M"]
    assert all(r.exchange == "NSE" for r in parsed.valid_rows)
    assert len(parsed.duplicates) == 1
    assert parsed.duplicates[0].symbol == "RELIANCE"
    assert parsed.duplicates[0].first_row_number == 2
    assert parsed.duplicates[0].row_number == 6
    assert len(parsed.invalid_rows) == 2


def test_watchlist_create_replace_update_modes(db_session: Session) -> None:
    csv_v1 = (
        "Symbol,Company Name,Category\n"
        "RELIANCE,Reliance Industries,Energy\n"
        "TCS,TCS Ltd,IT\n"
    ).encode("utf-8")
    res1 = save_watchlist_from_csv(
        db_session,
        name="Core Swing",
        parse_result=parse_watchlist_csv(csv_v1),
        mode="create",
    )
    assert res1.added_count == 2
    assert res1.watchlist.item_count == 2

    # Update mode: adds INFY, updates TCS category
    csv_update = (
        "Symbol,Company Name,Category\n"
        "TCS,TCS Ltd,Large Cap IT\n"
        "INFY,Infosys Ltd,Large Cap IT\n"
    ).encode("utf-8")
    res2 = save_watchlist_from_csv(
        db_session,
        name="Core Swing",
        parse_result=parse_watchlist_csv(csv_update),
        mode="update",
    )
    assert res2.added_count == 1
    assert res2.updated_count == 1
    assert [i.symbol for i in res2.watchlist.items] == ["INFY", "RELIANCE", "TCS"]

    # Replace mode: wipes old items and replaces with HDFC only
    csv_replace = "Symbol,Company Name\nHDFCBANK,HDFC Bank\n".encode("utf-8")
    res3 = save_watchlist_from_csv(
        db_session,
        name="Core Swing",
        parse_result=parse_watchlist_csv(csv_replace),
        mode="replace",
    )
    assert res3.watchlist.item_count == 1
    assert res3.watchlist.items[0].symbol == "HDFCBANK"
    assert len(list_watchlists(db_session)) == 1
