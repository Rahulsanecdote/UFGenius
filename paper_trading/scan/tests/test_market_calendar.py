"""2026-12-01: NYSE holiday / half-day guard (trading/market_calendar.py) and its wiring."""
import os
from datetime import date, datetime

import pandas as pd
import pytest

from lib import market_calendar as mc
from lib.bars import ET


# ---------------------------------------------------------------- calendar core
def test_dec_24_2026_half_day():
    d = date(2026, 12, 24)
    assert mc.is_trading_day(d) and mc.is_half_day(d) and not mc.is_holiday(d)
    assert mc.close_hm(d) == "13:00"
    assert mc.session_close(d) == datetime(2026, 12, 24, 13, 0, tzinfo=ET)
    assert mc.session_open(d) == datetime(2026, 12, 24, 9, 30, tzinfo=ET)
    assert mc.close_relative_hm("15:50", d) == "12:50"
    assert mc.close_relative_hm("15:45", d) == "12:45"
    assert mc.close_relative_hm("15:55", d) == "12:55"
    assert mc.cap_hm("12:00", d, 30) == "12:00" and mc.cap_hm("14:30", d, 30) == "12:30"


def test_dec_25_2026_closed():
    d = date(2026, 12, 25)
    assert not mc.is_trading_day(d) and mc.is_holiday(d) and not mc.is_half_day(d)
    assert mc.holiday_name(d) == "Christmas Day"
    assert mc.session_close(d) is None and mc.close_hm(d) is None
    assert mc.next_trading_day(d) == date(2026, 12, 28)
    assert mc.previous_trading_day(d) == date(2026, 12, 24)


def test_jan_1_2027_closed():
    d = date(2027, 1, 1)
    assert not mc.is_trading_day(d) and mc.is_holiday(d)
    assert mc.holiday_name(d) == "New Year's Day"
    assert mc.next_trading_day(d) == date(2027, 1, 4)
    assert mc.previous_trading_day(d) == date(2026, 12, 31)
    assert mc.is_trading_day(date(2026, 12, 31)) and not mc.is_half_day(date(2026, 12, 31))


def test_nov_27_2026_half_day():
    d = date(2026, 11, 27)
    assert mc.is_trading_day(d) and mc.is_half_day(d)
    assert mc.session_close(d).strftime("%H:%M") == "13:00"
    assert not mc.is_trading_day(date(2026, 11, 26))  # Thanksgiving
    assert mc.previous_trading_day(d) == date(2026, 11, 25)


def test_normal_day():
    d = date(2026, 12, 1)
    assert mc.is_trading_day(d) and not mc.is_half_day(d) and not mc.is_holiday(d)
    assert mc.close_hm(d) == "16:00"
    assert mc.session_close(d) == datetime(2026, 12, 1, 16, 0, tzinfo=ET)
    assert mc.close_relative_hm("15:50", d) == "15:50"
    assert mc.cap_hm("12:00", d, 30) == "12:00"
    assert not mc.is_trading_day(date(2026, 12, 5))  # Saturday


def test_july_rules_2026_2027():
    assert not mc.is_trading_day(date(2026, 7, 3))  # Jul 4 2026 is Saturday -> Fri Jul 3 closed (no half day)
    assert not mc.is_trading_day(date(2027, 7, 5))  # Jul 4 2027 is Sunday -> Mon Jul 5 closed
    assert mc.is_half_day(date(2025, 7, 3))         # normal case: Jul 3 (Thu) 13:00 close
    assert not mc.is_half_day(date(2027, 7, 2))


def test_datetime_and_string_inputs():
    assert mc.is_half_day("2026-12-24")
    assert mc.is_half_day(datetime(2026, 12, 24, 12, 55, tzinfo=ET))
    assert mc.is_half_day(pd.Timestamp("2026-12-24 12:55", tz=ET))
    assert not mc.is_market_open(datetime(2026, 12, 24, 13, 5, tzinfo=ET))
    assert mc.is_market_open(datetime(2026, 12, 24, 12, 59, tzinfo=ET))


def test_matches_pandas_market_calendars_if_available():
    pmc = pytest.importorskip("pandas_market_calendars")
    s = pmc.get_calendar("NYSE").schedule("2020-01-01", "2030-12-31")
    want = {i.date(): r.market_close.tz_convert("America/New_York").strftime("%H:%M") for i, r in s.iterrows()}
    d = date(2020, 1, 1)
    from datetime import timedelta
    while d <= date(2030, 12, 31):
        assert mc.close_hm(d) == want.get(d), d
        d += timedelta(days=1)


# ---------------------------------------------------------------- wiring
def test_run_tiers_holiday_no_entries():
    from lib.tiers import run_tiers
    r = run_tiers(now=datetime(2026, 12, 25, 10, 0, tzinfo=ET), use_alpaca=False, use_yf=False)
    assert r["market_closed"] is True and r["opened"] == [] and "Christmas" in r["reason"]


def _pos(entry_time):
    return {"symbol": "TEST", "qty": 10, "entry": 10.0, "initial_stop": 9.0, "stop": 9.0, "target": 13.0,
            "partial_target_r": 3.0, "be_trigger_r": 5.0, "entry_time": entry_time, "bars_held": 0,
            "strategy": "HTF", "strategy_label": "HTF_100", "highest_price": 10.0}


def _ctx():
    return {"last": 10.1, "bar_high": 10.15, "bar_low": 10.05, "spread": 0.01, "bid": 10.09, "ema9": 10.0,
            "sess": pd.DataFrame(), "df": pd.DataFrame()}


@pytest.mark.parametrize("day,expect_close", [("2026-12-24", True), ("2026-12-23", False)])
def test_tiers_eod_flatten_half_day(tmp_path, day, expect_close):
    from lib import tiers
    state = {"tiers": {k: {"open_positions": [], "closed_positions": [], "realized_pnl": 0.0, "daily_realized_pnl": 0.0}
                       for k in tiers.ACTIVE_TIER_KEYS}}
    k0 = tiers.ACTIVE_TIER_KEYS[0]
    state["tiers"][k0]["open_positions"] = [_pos(f"{day} 10:00")]
    now = pd.Timestamp(f"{day} 12:51", tz=ET).to_pydatetime()
    _, closed = tiers._manage_open_positions(state, {"TEST": _ctx()}, now, use_alpaca=False, use_yf=False,
                                             trades_csv=str(tmp_path / "t.csv"), paper_csv=str(tmp_path / "p.csv"))
    assert bool(closed) is expect_close
    if expect_close:
        assert "12:50" in closed[0]["reason"]


def test_gap_books_holiday_and_half_day_eod():
    from lib import gap_books
    r = gap_books.run_gap_books(now_dt=datetime(2026, 12, 25, 10, 0, tzinfo=ET), use_alpaca=False, dry_run=True)
    assert "market closed" in r["note"]
    r2 = gap_books.run_gap_books(now_dt=datetime(2026, 12, 24, 13, 30, tzinfo=ET), use_alpaca=False, dry_run=True)
    assert r2.get("note") == "outside RTH"  # after the 13:05 half-day cutoff


def test_penny_half_day_times_and_restore():
    import penny_runner as pr
    base = (pr.P["last_entry"], pr.P["eod"])
    assert pr._day_times(pd.Timestamp("2026-12-24 09:30", tz=ET)) == {"last_entry": "12:45", "eod": "12:55"}
    assert pr._day_times(pd.Timestamp("2026-12-23 09:30", tz=ET)) == {}
    with pr._SessionP(pd.Timestamp("2026-11-27 09:30", tz=ET)):
        assert (pr.P["last_entry"], pr.P["eod"]) == ("12:45", "12:55")
    assert (pr.P["last_entry"], pr.P["eod"]) == base
    assert pr._close_hm_for("2026-11-27", "16:05") == "13:05"
    assert pr._close_hm_for("2026-11-30", "16:05") == "16:05"


def test_penny_live_holiday_skips():
    import penny_runner as pr
    r = pr.live(dry_run=True, now=datetime(2027, 1, 1, 10, 0, tzinfo=ET))
    assert r.get("market_closed") is True and r["opened"] == [] and "New Year" in r["note"]


def test_options_check_session_block():
    from lib.strategy_lab import check_open_paper_options
    h = check_open_paper_options(now_time="2026-12-24 12:55")["session"]
    assert h["half_day"] and h["close_et"] == "13:00" and h["eod_flat_time_et"] == "12:50" and h["flatten_now"]
    assert h["entry_window_et"] == ["09:45", "12:00"] and not h["entry_window_open"]
    c = check_open_paper_options(now_time="2026-12-25 10:00")["session"]
    assert c["trading_day"] is False and c["entry_window_open"] is False and c["holiday"] == "Christmas Day"
    n = check_open_paper_options(now_time="2026-12-01 10:00")["session"]
    assert n["entry_window_open"] and n["eod_flat_time_et"] == "15:50" and not n["flatten_now"]
