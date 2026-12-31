"""2026-12-01 review plan (Rahul: "Yes, apply the whole plan") - PAPER only: sizing, fail-closed gates, vetoes,
pessimistic fills, cents ledger, loss limits, signal log, frozen research, gate math."""
import csv, json, math, os
from datetime import datetime
import pandas as pd
import pytest
import penny_runner as pr
from lib import penny_review as R
from lib.bars import ET


@pytest.fixture(autouse=True)
def _restore(tmp_path, monkeypatch):
    saved = dict(pr.P); saved_cfg = dict(R.CFG)
    monkeypatch.setattr(R, "SIGNAL_LOG", str(tmp_path / "signals.csv"))
    monkeypatch.setattr(R, "CACHE_DIR", str(tmp_path / "cache"))
    yield
    pr.P.clear(); pr.P.update(saved); R.CFG.clear(); R.CFG.update(saved_cfg)


def test_live_trading_off():
    assert pr.LIVE_TRADING_ENABLED is False and R.LIVE_TRADING_ENABLED is False


# ---------------------------------------------------------------- sizing
def test_size_shares_review_example_and_caps():
    q, why, inf = R.size_shares(500, 2.00, 1.80, 1e6)          # the review's example: floor(2.50 / 0.20) = 12
    assert (q, why) == (12, "") and inf["risk_dollars"] == pytest.approx(2.40)
    q, why, _ = R.size_shares(100, 1.27, 1.15, 1e6)            # $0.50 risk / 0.12 = 4 shares
    assert q == 4
    q, why, _ = R.size_shares(100, 1.20, 0.50, 1e6)            # 0.5% -> 0 shares, 1 share risks 0.70% <= 1% -> 1 share
    assert q == 1
    q, why, _ = R.size_shares(100, 3.00, 1.50, 1e6)            # 1 share risks 1.5% > 1% -> skip with reason
    assert q == 0 and "1 share risks" in why
    q, why, _ = R.size_shares(500, 10.0, 9.99, 1e9)           # 250 shares by risk, 25% cap = 12
    assert q == 12
    q, why, _ = R.size_shares(500, 2.00, 1.80, 1000.0)        # 1% of $1,000 5-min volume = $10 -> 5 shares
    assert q == 5
    q, why, _ = R.size_shares(500, 2.00, 1.80, 100.0)
    assert q == 0 and "5-min" in why
    for eq, e, s in [(100, 1.5, 1.4), (200, 2.2, 2.0), (500, 1.1, 0.9), (69.06, 1.33, 1.21)]:
        q, _, _ = R.size_shares(eq, e, s, 1e7)
        assert q == 0 or q * (e - s) <= 0.01 * eq + 1e-9


def test_run_day_review_sizing_and_skip_log():
    pr.P.update(fill_mode="pess", sizing="review", poll_min=1, poll_lag=0, chase_cap_r=None, late10s=False, spread_mult=1.0)
    pr.SIZING_SKIPS.clear()
    df = _pmh_day()
    tr = pr.run_day("X", df, 1.0, 0.0, 100, setups=["PMH_BREAK"])
    assert tr and tr[0]["qty"] * (tr[0]["fill"] - tr[0]["stop"]) <= 1.0 + 1e-9
    tr = pr.run_day("X", df, 1.0, 0.0, 10, setups=["PMH_BREAK"])  # $10 account: 1 share risks > 1% -> skipped + logged
    assert tr == [] and pr.SIZING_SKIPS and "skip" in pr.SIZING_SKIPS[-1]["reason"]


# ---------------------------------------------------------------- fills
def test_ticks_and_pess_entry_not_capped_at_bar_high():
    assert R.round_up_tick(1.5779) == 1.58 and R.round_down_tick(1.5779) == 1.57
    assert R.round_up_tick(0.21691) == 0.2170 and R.round_down_tick(0.21699) == 0.2169
    pr.P.update(fill_mode="pess", spread_mult=1.0, late10s=False)
    f = pr.entry_fill(1.90, 1.90, 1.91)
    assert f > 1.91 and f == pytest.approx(R.round_up_tick(1.90 * (1 + 0.0234 / 2) * 1.0005))
    pr.P["spread_mult"] = 2.0
    assert pr.entry_fill(1.90, 1.90, 1.91) > f
    pr.P.update(spread_mult=1.0, late10s=True)
    assert pr.entry_fill(1.90, 1.90, 2.50) > f                 # 10 s late proxy pays part of the bar's run-up


def test_pess_stop_and_market_fills():
    pr.P.update(fill_mode="pess", spread_mult=1.0)
    hs = 0.0234 / 2
    assert pr.exit_fill(1.82, 1.85, 1.70, "stop") == R.round_down_tick(1.82 * (1 - hs))
    assert pr.exit_fill(1.82, 1.60, 1.55, "stop") == R.round_down_tick(1.60 * (1 - hs))  # gap / LULD reopen below the stop
    assert pr.exit_fill(1.81, 1.81, 1.81, "stop_mkt") < 1.81 * 0.995                    # worse than the old 0.5% model
    assert pr.exit_fill(1.81, 1.81, 1.81, "stop", spread_pct=0.004) == R.round_down_tick(1.81 * 0.998)  # live quote spread


def test_limit_exit_needs_trade_through_and_volume():
    assert not R.limit_filled(1.50, 1.50, 1000)                 # touch only
    assert R.limit_filled(1.50, 1.51, 1000)                     # through by a tick
    assert not R.limit_filled(1.50, 1.60, 0)                    # no volume
    pr.P.update(fill_mode="pess")
    pos = pr.new_pos("X", {"price": 1.0, "stop": 0.9, "t1": 1.5, "t2": 2.0, "setup": "PMH_BREAK"}, 30, 1.00, "T", "t")
    pos["fill_mode"] = "pess"; pos["stop_mode"] = "intrabar"
    ev = []
    pr.step(pos, "t1", 1.2, 1.50, 1.19, 1.45, [1.0], ev, v=1000)   # touches +50% exactly -> no fill
    assert not [e for e in ev if e["event"] == "SCALE"]
    pr.step(pos, "t2", 1.45, 1.51, 1.44, 1.50, [1.0, 1.19], ev, v=1000)
    sc = [e for e in ev if e["event"] == "SCALE"]
    assert len(sc) == 1 and sc[0]["price"] == 1.50 and sc[0]["qty"] == 10


def test_pess_ledger_reconciles_to_the_cent():
    pr.P.update(fill_mode="pess")
    entry = 0.2333
    pos = pr.new_pos("X", {"price": 0.23, "stop": 0.2, "t1": 0.35, "t2": 0.46, "setup": "PMH_BREAK"}, 1557, entry, "T", "t")
    pos["fill_mode"] = "pess"; pos["stop_mode"] = "intrabar"; pos["cost_left"] = R.cents(1557 * entry)
    cash = round(500 - pos["cost_left"], 2)
    ev = []
    pr.step(pos, "a", 0.30, 0.3601, 0.29, 0.35, [0.22], ev, v=5e5)    # +50% scale
    pr.step(pos, "b", 0.35, 0.36, 0.17, 0.18, [0.22, 0.29], ev, v=5e5)  # trail/BE stop
    assert pos["qty"] == 0
    for e in ev:
        cash = round(cash + e["cash_in"], 2)
    assert round(500 + sum(e["pnl"] for e in ev), 2) == cash
    assert all(e["fees"] >= 0.01 for e in ev)


# ---------------------------------------------------------------- universe / quotes / vetoes
def test_universe_check():
    ok, f, u = R.universe_check(1.5, 0.30, 2e6, True)
    assert ok and not f and not u
    ok, f, u = R.universe_check(0.5, 0.30, 2e6, True)
    assert not ok and "prior close" in f[0]
    ok, f, u = R.universe_check(2.0, 0.10, 2e6, True)
    assert not ok and "gap" in f[0]
    ok, f, u = R.universe_check(2.0, 0.30, None, True)
    assert not ok and u == ["premarket $ volume"]               # unknown -> fail closed


def test_quote_sanity_and_premarket_parse():
    q = R.get_quote("X", fetch=lambda s: {"source": "t", "bid": 2.92, "ask": 2.17, "last": 2.49})
    assert not q["quote_ok"] and "crossed" in q["quote_note"]
    q = R.get_quote("X", fetch=lambda s: {"source": "t", "bid": 2.97, "ask": 4.04, "last": 4.61})
    assert not q["quote_ok"]
    q = R.get_quote("X", fetch=lambda s: {"source": "t", "bid": 2.36, "ask": 2.38, "last": 2.375, "realtime": True})
    assert q["quote_ok"] and q["spread_pct"] == pytest.approx(0.02 / 2.37, abs=1e-5)
    pm = R.premarket("X", "2026-12-02", fetch=lambda s: {"volume": "2,227,816", "high": "$1.51 (09:30:01 AM)",
                                                       "low": "$1.17 (04:33:04 AM)", "upd": "Data last updated Dec 2, 2026 09:30 AM ET."})
    assert pm["pm_volume"] == 2227816 and pm["pm_dollar_est"] == round(2227816 * 1.17)
    pm = R.premarket("Y", "2026-12-02", fetch=lambda s: {"volume": "5,000", "low": "$1.00", "upd": "Data last updated Dec 1, 2026 09:30 AM ET."})
    assert pm["pm_volume"] is None and "stale" in pm["note"]


def _subs(rows):
    return {"filings": {"recent": {"form": [r[0] for r in rows], "acceptanceDateTime": [r[1] for r in rows],
                                   "filingDate": [r[1][:10] for r in rows]}}}


def test_sec_filing_vetoes():
    asof = datetime(2026, 12, 2, 9, 45, tzinfo=ET)
    v = R.sec_filing_vetoes("X", asof, _subs([("S-1", "2026-11-20T21:00:00.000Z"), ("424B4", "2026-12-03T12:00:00.000Z")]))
    assert any(x.startswith("S-1") for x in v["vetoes"]) and not any("424B4" in x for x in v["vetoes"])  # no look-ahead
    v = R.sec_filing_vetoes("X", asof, _subs([("S-3", "2025-01-10T21:00:00.000Z"), ("EFFECT", "2025-01-20T21:00:00.000Z")]))
    assert any("shelf" in x and "effective" in x for x in v["vetoes"])
    v = R.sec_filing_vetoes("X", asof, _subs([("S-3", "2025-01-10T21:00:00.000Z"), ("RW", "2025-02-01T21:00:00.000Z")]))
    assert v["vetoes"] == []                                      # withdrawn shelf
    v = R.sec_filing_vetoes("X", asof, _subs([("S-3", "2022-01-10T21:00:00.000Z"), ("10-Q", "2026-11-10T21:00:00.000Z")]))
    assert v["vetoes"] == []                                      # shelf older than 3 years


def test_vetoes_fail_closed_and_flags():
    now = datetime(2026, 12, 2, 9, 45, tzinfo=ET)
    clean_sec = {"skip": False, "filings": [], "dilution_reasons": []}
    v = R.vetoes("X", now, clean_sec, {}, {"feed_ok": False, "reason": "halt feed unavailable"}, None, {"vetoes": []})
    assert "halt feed down, no entry" in v["vetoes"]
    v = R.vetoes("X", now, clean_sec, {}, {"feed_ok": True, "halted": False}, {"news_checked": True, "news": []}, {"vetoes": []})
    assert v["vetoes"] == [] and any("no-news" in f for f in v["flags"]) and v["unchecked"]
    v = R.vetoes("X", now, None, {}, {"feed_ok": True}, None, {"vetoes": []})
    assert any("SEC filings unchecked" in x for x in v["vetoes"])
    v = R.vetoes("X", now, {"skip": True, "reason": "SC TO-I"}, {}, {"feed_ok": True}, None, {"vetoes": []})
    assert any("tender" in x for x in v["vetoes"])
    v = R.vetoes("X", now, clean_sec, {"recent_split": "2026-11-09 ratio 0.025"}, {"feed_ok": True}, None, {"vetoes": []})
    assert any("reverse split" in x for x in v["vetoes"])
    v = R.vetoes("X", now, {**clean_sec, "filings": [{"tags": ["DIL_ATM"]}, {"tags": ["DIL_warrants"]}]}, {}, {"feed_ok": True}, None, {"vetoes": []})
    assert any("ATM" in x for x in v["vetoes"]) and any("warrant" in x for x in v["vetoes"])


# ---------------------------------------------------------------- loss limits
def test_weekly_and_program_stops():
    now = datetime(2026, 12, 2, 10, 0, tzinfo=ET)
    tb = {"cash": 100.0, "open": [], "stopped_out_today": False}
    assert R.entry_block(tb, now) is None
    for _ in range(3):  # three -1R losers of $0.50 each
        tb["cash"] -= 0.5
        R.record_close(tb, {"entry": 1.0, "init_stop": 0.9, "init_qty": 5, "realized": -0.5}, now)
    assert "weekly stop" in R.entry_block(tb, now)
    assert R.entry_block(tb, datetime(2026, 12, 7, 10, 0, tzinfo=ET)) is None      # new ISO week resets
    tb2 = {"cash": 100.0, "open": []}
    R.ensure_tier_state(tb2, now)
    tb2["cash"] = 84.9
    R.record_close(tb2, {"entry": 1.0, "init_stop": 0.5, "init_qty": 30, "realized": -15.1}, now)
    assert "program stop" in R.entry_block(tb2, now)


# ---------------------------------------------------------------- live book integration (_paper_enter)
def _day(rows, day="2026-12-02", start="09:30"):
    idx = pd.date_range(pd.Timestamp(f"{day} {start}", tz=ET), periods=len(rows), freq="1min")
    return pd.DataFrame(rows, columns=["Open", "High", "Low", "Close", "Volume"], index=idx)


def _pmh_day(day="2026-12-02"):
    pm = _day([(1.10, 1.20, 1.08, 1.15, 50_000)] * 10, day, "09:20")
    rth = _day([(1.21, 1.23, 1.15, 1.18, 200_000), (1.18, 1.26, 1.17, 1.25, 300_000), (1.26, 1.27, 1.25, 1.265, 300_000)]
               + [(1.265, 1.27, 1.25, 1.26, 100_000)] * 30, day)
    return pd.concat([pm, rth])


@pytest.fixture
def book_env(tmp_path, monkeypatch):
    monkeypatch.setattr(pr, "BOOK_JSON", str(tmp_path / "book.json"))
    monkeypatch.setattr(pr, "TRADES_CSV", str(tmp_path / "trades.csv"))
    monkeypatch.setattr(pr, "_sec_check", lambda *a, **k: {"skip": False, "filings": [], "dilution_reasons": []})
    monkeypatch.setattr(R, "sec_filing_vetoes", lambda *a, **k: {"vetoes": [], "error": None})
    pr.P.update(review_gates=True, sizing="review", fill_mode="pess", chase_cap_r=None)
    df = _pmh_day()
    g = pr.signals(df[df.index <= pd.Timestamp("2026-12-02 09:31", tz=ET)], 1.0, 0.0, 1, ["PMH_BREAK"])[-1]
    return df, g


GOOD_Q = lambda s: {"source": "test", "bid": 1.26, "ask": 1.265, "bid_size": 900, "ask_size": 500, "last": 1.262, "realtime": True}
GOOD_PM = lambda s: {"volume": "2,000,000", "low": "$1.05", "upd": "Data last updated Dec 2, 2026 09:30 AM ET."}
OK_HALT = {"feed_ok": True, "halted": False, "recently_resumed": False, "reason": "not halted"}


def _rows():
    return list(csv.DictReader(open(R.SIGNAL_LOG)))


def test_paper_enter_halt_feed_down_alerts_but_no_entry(book_env):
    df, g = book_env
    book = pr._load_book("2026-12-02"); res = {"opened": []}; alert = {"symbol": "XPMH"}
    now = datetime(2026, 12, 2, 9, 32, 20, tzinfo=ET)
    n = pr._paper_enter(book, "XPMH", g, 1.262, 1.27, df.index[-1], pr.DEFAULT_EXIT, res, alert, now=now, pc=1.0, df=df,
                        halt={"feed_ok": False, "reason": "halt feed unavailable - treat as unknown"}, quote_fn=GOOD_Q, pm_fn=GOOD_PM)
    assert n == 0 and res["opened"] == [] and "halt feed down, no entry" in alert["book"] and alert["halt"] == "halt feed down, no entry"
    r = _rows()[-1]
    assert r["decision"].startswith("skip") and r["bid"] == "1.26" and r["ask"] == "1.265" and r["halt_feed_ok"] == "False"


def test_paper_enter_wide_spread_or_no_quote_skips(book_env):
    df, g = book_env
    now = datetime(2026, 12, 2, 9, 32, 20, tzinfo=ET)
    for qf, word in [(lambda s: {"source": "t", "bid": 1.20, "ask": 1.27, "last": 1.25, "realtime": True}, "spread"),
                     (lambda s: {"source": "none"}, "no usable live quote")]:
        book = pr._load_book("2026-12-02"); res = {"opened": []}; alert = {}
        assert pr._paper_enter(book, "XPMH", g, 1.262, 1.27, df.index[-1], pr.DEFAULT_EXIT, res, alert, now=now, pc=1.0,
                               df=df, halt=OK_HALT, quote_fn=qf, pm_fn=GOOD_PM) == 0
        assert word in alert["book"]


def test_paper_enter_passes_with_risk_sizing_and_logs_fill_time(book_env):
    df, g = book_env
    book = pr._load_book("2026-12-02"); res = {"opened": []}; alert = {}
    now = datetime(2026, 12, 2, 9, 32, 20, tzinfo=ET)
    n = pr._paper_enter(book, "XPMH", g, 1.262, 1.27, df.index[-1], pr.DEFAULT_EXIT, res, alert, now=now, pc=1.0, df=df,
                        halt=OK_HALT, quote_fn=GOOD_Q, pm_fn=GOOD_PM)
    assert n == 3
    fill = R.entry_from_quote(1.265)
    for o in res["opened"]:
        eq = pr.TIERS[o["tier"]]
        assert o["price"] == fill and o["qty"] * (fill - g["stop"]) <= 0.01 * eq + 1e-9 and o["qty"] * fill <= 0.25 * eq + 1e-9
        assert book["tiers"][o["tier"]]["cash"] == round(eq - R.cents(o["qty"] * fill), 2)
    r = _rows()[-1]
    assert r["decision"] == "entered" and float(r["signal_to_fill_sec"]) == pytest.approx(20.0) and r["quote_source"] == "test"
    p = book["tiers"]["TIER_500"]["open"][0]
    assert p["fill_mode"] == "pess" and p["spread_pct"] == pytest.approx(0.005 / 1.2625, abs=1e-5)


def test_paper_enter_respects_weekly_stop(book_env):
    df, g = book_env
    book = pr._load_book("2026-12-02"); res = {"opened": []}
    now = datetime(2026, 12, 2, 9, 32, 20, tzinfo=ET)
    for tb in book["tiers"].values():
        R.ensure_tier_state(tb, now)["week_R"] = -3.0
    assert pr._paper_enter(book, "XPMH", g, 1.262, 1.27, df.index[-1], pr.DEFAULT_EXIT, res, {}, now=now, pc=1.0, df=df,
                           halt=OK_HALT, quote_fn=GOOD_Q, pm_fn=GOOD_PM) == 0
    assert "weekly stop" in _rows()[-1]["decision"]


# ---------------------------------------------------------------- frozen research + trials
def test_frozen_research_never_applies(tmp_path, monkeypatch):
    cfgp = tmp_path / "live_config.json"
    cfgp.write_text(json.dumps({"live_setups": ["PMH_BREAK"], "frozen": {"since": "2026-12-01", "spec": "x.md"}}))
    monkeypatch.setattr(pr, "LIVE_CONFIG_JSON", str(cfgp))
    monkeypatch.setattr(pr, "TRIALS_JSON", str(tmp_path / "trials.json"))
    assert pr._frozen()["since"] == "2026-12-01"
    assert pr._count_trials(60, "test") == 981
    assert pr._count_trials(4, "test2") == 985


def test_live_config_has_review_plan_and_frozen():
    c = json.load(open(pr.LIVE_CONFIG_JSON))
    assert c["review_plan"]["enabled"] and c["frozen"]["setups"] == ["PMH_BREAK"]
    assert c["live_setups"] == ["PMH_BREAK"] and c["rules"]["fill_mode"] == "pess"


def test_pmh_break_source_frozen():
    import hashlib, inspect
    src = inspect.getsource(pr.sig_pmh) + inspect.getsource(pr._mk) + inspect.getsource(pr._ok_time)
    assert hashlib.sha256(src.encode()).hexdigest() == "5a0fff21f313890b661073898b4d85ae1f10d49298cf986607583a9ac70c5a5a", \
        "PMH_BREAK is FROZEN (penny/FROZEN_RULES_PMH_BREAK_2026-12-01.md) - log a new hypothesis instead of editing it"
    assert pr.EXITS["C_thirds50_100_trail10"] == dict(scales=[(0.5, 1 / 3), (1.0, 1 / 3)], be_at=0.5, trail_after=0.5, trail_min=10)
