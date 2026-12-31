import json
import os
import pandas as pd
import numpy as np
from lib.bars import ET
from lib import journal, strategy_lab


def _make_5m_df(rows, date_str="2026-10-26", prev_close=4.00):
    recs = [
        {
            "Datetime": pd.Timestamp(f"2026-10-23 15:55:00", tz=ET),
            "Open": prev_close,
            "High": prev_close + 0.02,
            "Low": prev_close - 0.02,
            "Close": prev_close,
            "Volume": 100000,
        }
    ]
    for ts_hm, o, h, l, c, v in rows:
        recs.append(
            {
                "Datetime": pd.Timestamp(f"{date_str} {ts_hm}:00", tz=ET),
                "Open": o,
                "High": h,
                "Low": l,
                "Close": c,
                "Volume": v,
            }
        )
    return pd.DataFrame(recs)


def test_journal_close_with_book_filter(tmp_path):
    jpath = str(tmp_path / "trade_journal.csv")
    journal.open_trade("ORB", "NOK", 4, 6.53, 6.41, path=jpath)
    journal.open_trade("ORB_TRL", "NOK", 4, 6.56, 6.43, path=jpath)

    # Close only ORB_TRL book while leaving ORB open
    r = journal.close_trade("NOK", 6.72, book="ORB_TRL", no_bars=True, path=jpath)
    assert r["book"] == "ORB_TRL"
    assert r["status"] == "closed"

    df = journal.load(jpath)
    orb_row = df[df["book"] == "ORB"].iloc[0]
    trl_row = df[df["book"] == "ORB_TRL"].iloc[0]
    assert orb_row["status"] == "open"
    assert trl_row["status"] == "closed"

    # Backward-compatible close without --book closes remaining open NOK row
    r2 = journal.close_trade("NOK", 6.65, no_bars=True, path=jpath)
    assert r2["book"] == "ORB"
    assert r2["status"] == "closed"



def _unpause_all_books(monkeypatch):
    """2026-11-09: most books are paused in the live lab config; detector tests evaluate them unpaused."""
    import copy
    from lib import strategy_lab as _sl
    _orig = _sl.load_lab_config
    def _cfg(*a, **k):
        c = copy.deepcopy(_orig(*a, **k))
        for b in c.get("books", {}).values():
            if b.get("paused"):
                b["active"] = True
                b["paused"] = False
        return c
    monkeypatch.setattr(_sl, "load_lab_config", _cfg)


def test_strategy_lab_check_fpb_qualifies(monkeypatch):
    _unpause_all_books(monkeypatch)
    df = _make_5m_df(
        [
            ("09:30", 4.05, 4.25, 4.03, 4.22, 180000),
            ("09:35", 4.22, 4.32, 4.20, 4.30, 160000),
            ("09:40", 4.30, 4.29, 4.21, 4.23, 80000),
            ("09:45", 4.23, 4.36, 4.22, 4.35, 220000),
        ],
        prev_close=4.00,
    )
    res = strategy_lab.check_symbol(
        "TEST", df, prev_close=4.00, cash=30.0, max_risk=0.60, include_extras=False
    )
    assert res["qualifies"] is True
    assert res["book"] in ("FPB", "ORB_TRL", "VWP")
    assert res["size"] >= 1
    assert res["dollar_risk"] <= 0.60 + 1e-6
    assert "regime" in res and "dilution" in res and "setup_stats" in res


def test_strategy_lab_rejects_wide_spread():
    df = _make_5m_df(
        [
            ("09:30", 4.05, 4.25, 4.03, 4.22, 180000),
            ("09:35", 4.22, 4.32, 4.20, 4.30, 160000),
            ("09:40", 4.30, 4.29, 4.21, 4.23, 80000),
            ("09:45", 4.23, 4.36, 4.22, 4.35, 220000),
        ],
        prev_close=4.00,
    )
    res = strategy_lab.check_symbol(
        "WIDE", df, prev_close=4.00, cash=30.0, max_risk=0.60,
        include_extras=False, bid=4.20, ask=4.40
    )
    assert res["qualifies"] is False
    assert "spread" in res["reason"]


def test_multi_tier_sizing_and_higher_tier_qualification(monkeypatch):
    _unpause_all_books(monkeypatch)
    from lib import tiers

    # USAR at $9.65, stop $9.3917 -> $100 (7 sh), $200 (15 sh), $500 (38 sh), $30 (2 sh)
    sz = tiers.compute_tier_sizing(9.65, 9.3917)
    assert sz["$100"]["shares"] == 7 and sz["$100"]["qualifies"] is True
    assert sz["$200"]["shares"] == 15 and sz["$200"]["qualifies"] is True
    assert sz["$500"]["shares"] == 38 and sz["$500"]["qualifies"] is True
    assert sz["$30"]["shares"] == 2 and sz["$30"]["qualifies"] is True
    assert sz["$500_1pct"]["shares"] == 19 and sz["$500_1pct"]["qualifies"] is True
    assert sz["$100K_1pct"]["shares"] > 3800 and sz["$100K_1pct"]["qualifies"] is True

    # A $42 stock with $0.80 stop distance: too expensive for $30 tier, but qualifies on $100, $200, and $500!
    df_42 = _make_5m_df(
        [
            ("09:30", 40.50, 42.50, 40.30, 42.20, 180000),
            ("09:35", 42.20, 43.20, 42.00, 43.00, 160000),
            ("09:40", 43.00, 42.90, 42.10, 42.30, 80000),
            ("09:45", 42.30, 43.60, 42.20, 43.50, 220000),
        ],
        prev_close=40.00,
    )
    res_30 = strategy_lab.check_symbol(
        "MID42", df_42, prev_close=40.00, cash=30.0, max_risk=0.60, include_extras=False
    )
    assert res_30["tier_sizing"]["$30"]["qualifies"] is False
    assert res_30["tier_sizing"]["$100"]["qualifies"] is True
    assert res_30["tier_sizing"]["$200"]["qualifies"] is True
    assert res_30["tier_sizing"]["$500"]["qualifies"] is True
    assert res_30["qualifies_any_tier"] is True

    res_default = strategy_lab.check_symbol(
        "MID42", df_42, prev_close=40.00, include_extras=False
    )
    assert res_default["qualifies"] is True
    assert "$100" in res_default["qualifies_tiers"]
    assert "$200" in res_default["qualifies_tiers"]
    assert "$500" in res_default["qualifies_tiers"]


def test_tier_books_backfill_and_lifecycle(tmp_path):
    from lib import tiers
    from datetime import datetime

    books_p = str(tmp_path / "tier_books.json")
    trades_p = str(tmp_path / "tier_trades.csv")
    paper_p = str(tmp_path / "paper_trades.csv")

    bf = tiers.backfill_usar_odp(books_path=books_p, trades_csv=trades_p, paper_csv=paper_p)
    assert bf["$100"]["shares"] == 7 and bf["$100"]["pnl_usd"] == 2.59
    assert bf["$200"]["shares"] == 15 and bf["$200"]["pnl_usd"] == 5.55
    assert bf["$500"]["shares"] == 38 and bf["$500"]["pnl_usd"] == 14.06

    st = tiers.load_tier_books(books_p, today_str="2026-10-27")
    assert st["tiers"]["TIER_100"]["realized_pnl"] == 2.59
    assert st["tiers"]["TIER_200"]["realized_pnl"] == 5.55
    assert st["tiers"]["TIER_500"]["realized_pnl"] == 14.06


def test_evolved_10_active_strategies_and_walk_forward():
    import json
    from lib import strategy_lab

    with open(strategy_lab.LAB_JSON) as f:
        data = json.load(f)

    strats = data["books"]
    active = {k for k, v in strats.items() if v.get("active")}
    # 2026-11-09 research: only HOD_COIL/HTF/POWER_HOUR_HOD (watch-only) + ODP (paper log-only) stay active
    expected_active = {"HTF", "POWER_HOUR_HOD", "HOD_COIL", "ODP"}
    assert expected_active == active
    for code in ("BIG_GAINER_FLAG", "FPB", "ORB_TRL", "VWAP_SPRING", "EMA9_SURF", "AFT_2ND_LEG"):
        assert strats[code]["active"] is False and strats[code].get("paused") is True
    assert strats["ODP"].get("paper_log_only") is True and strats["ODP"]["mode"] == "paper"
    expected_active = {"HTF", "POWER_HOUR_HOD", "HOD_COIL"}
    assert strats["PMH_BREAK_HOLD"]["active"] is False
    for code in expected_active:
        bt = strats[code]["backtest"]
        assert bt["avg_R"] > 0
        assert bt["train_avg_R"] > 0
        assert bt["oos_avg_R"] > 0
        assert bt["walk_forward_pass"] is True


def test_wednesday_odp_live_promotion_and_status():
    from lib import strategy_lab as sl

    st = sl.get_status()
    # 2026-11-09: ODP demoted to paper; no live books at all
    assert st["live_books"] == []
    assert "ODP" in st["paper_books"]
    assert sl.LIVE_TRADING_ENABLED is False
    import pytest as _pt
    with _pt.raises(RuntimeError):
        sl.promote_book("ODP")

    live_exec = st["live_execution"]
    assert live_exec["account_number"] == "REDACTED"
    assert live_exec["account_masked"] == "[REDACTED ACCOUNT]"
    assert live_exec["risk_pct_of_cash"] == 0.02
    assert live_exec["max_live_positions"] == 1
    assert live_exec["whole_shares_only"] is True
    assert live_exec["promoted_book"] == ""

    # Dynamic 2% scaling on $30 cash vs $150 cash
    sz30 = sl.compute_live_sizing(9.65, 9.3917, cash=30.0, spread_pct=0.20)
    assert sz30["safety_pass"] is True
    assert sz30["risk_budget_dollars"] == 0.60
    assert sz30["shares"] == 2
    assert sz30["dollar_risk"] <= 0.60

    sz150 = sl.compute_live_sizing(9.65, 9.3917, cash=150.0, spread_pct=0.20)
    assert sz150["safety_pass"] is True
    assert sz150["risk_budget_dollars"] == 3.00
    assert sz150["shares"] == 11
    assert sz150["dollar_risk"] <= 3.00

    # Block when max_live_positions (1) already open
    sz_blocked = sl.compute_live_sizing(9.65, 9.3917, cash=30.0, spread_pct=0.20, open_live_positions=1)
    assert sz_blocked["safety_pass"] is False
    assert sz_blocked["shares"] == 0


def test_wednesday_paper_options_rules_enforced():
    from lib import strategy_lab as sl

    rules = sl.get_options_rules()
    assert rules["min_delta"] == 0.50
    assert rules["max_delta"] == 0.60
    assert rules["min_dte"] == 14
    assert rules["max_spread_pct"] == 5.0
    assert rules["time_stop_minutes"] == 60
    assert rules["time_stop_min_underlying_r"] == 0.5

    # Reject OTM 0.34 delta call (like NOK $8C on Oct 27)
    bad = sl.validate_paper_option_entry(delta=0.34, spread_pct=3.5, dte=20, book="HOD_COIL")
    assert bad["qualifies"] is False
    assert "delta 0.34 < min_delta 0.50" in bad["reason"]
    # ODP is paper log-only (negative EV) -> never an options trigger
    assert sl.validate_paper_option_entry(delta=0.55, spread_pct=3.5, dte=20, book="ODP")["qualifies"] is False
    # DTE < 14, premium > 2% of book, late entry, earnings within 3d all rejected
    r = sl.validate_paper_option_entry(delta=0.55, spread_pct=3.5, dte=7, book="HOD_COIL", premium_at_risk=5.0,
                                       book_equity=100.0, minutes_since_trigger=20, days_to_earnings=2)
    assert r["qualifies"] is False and len(r["reasons"]) >= 4

    # Accept ATM/slight-ITM 0.52 delta call on active positive-EV book
    good = sl.validate_paper_option_entry(delta=0.55, spread_pct=3.5, dte=20, book="HOD_COIL",
                                          premium_at_risk=1.5, book_equity=100.0, minutes_since_trigger=5)
    assert good["qualifies"] is True

    # 60-minute +0.5R underlying progress exit rule
    # Stalled at +0.20R after 62 minutes -> exit
    exit_chk = sl.evaluate_options_progress_rule(
        entry_time="2026-10-28 10:00:00-04:00",
        now_time="2026-10-28 11:02:00-04:00",
        underlying_entry=10.00,
        underlying_stop=9.50,
        underlying_current=10.10,
        underlying_high_since_entry=10.15,
    )
    assert exit_chk["should_exit_time_stop"] is True
    assert exit_chk["elapsed_minutes"] == 62.0

    # Progressed to +0.70R after 62 minutes -> hold
    hold_chk = sl.evaluate_options_progress_rule(
        entry_time="2026-10-28 10:00:00-04:00",
        now_time="2026-10-28 11:02:00-04:00",
        underlying_entry=10.00,
        underlying_stop=9.50,
        underlying_current=10.35,
        underlying_high_since_entry=10.40,
    )
    assert hold_chk["should_exit_time_stop"] is False
