import json, os
import pandas as pd
import pytest
from lib import setup_stats, regime, dilution, journal, check


# ---- setup_stats ----
def test_stats_and_flag():
    s = setup_stats.stats([1, -1, -1] * 10, [0.8, -1.2, -1.2] * 10)
    assert s["n"] == 30 and s["win_rate"] == pytest.approx(1 / 3, abs=1e-3)
    assert s["avg_R"] < 0 and s["avg_R_2x_costs"] < s["avg_R"]
    assert setup_stats.ev_flag(s) == "negative"
    assert setup_stats.ev_flag({"n": 10, "avg_R": -1}) == "insufficient"
    assert setup_stats.ev_flag({"n": 40, "avg_R": 0.1}) == "positive"
    assert setup_stats.bucket(0.7) == "<1" and setup_stats.bucket(7) == "5-10" and setup_stats.bucket(None) is None


def test_lookup_real_data():
    r = setup_stats.lookup("BRK", "HOS", 7.0)
    assert r["overall"]["n"] >= 30 and r["price_bucket"] == "5-10" and r["ev_flag"] in ("negative", "positive")
    assert setup_stats.lookup("ORB")["overall"]["avg_R_2x_costs"] is not None
    assert "error" in setup_stats.lookup("NOPE")


# ---- regime ----
def test_regime_classify():
    up = {s: {"price": 101, "vwap": 100, "chg_pct": 1.0, "sma20": 95} for s in ("SPY", "QQQ", "IWM")}
    dn = {s: {"price": 99, "vwap": 100, "chg_pct": -1.0, "sma20": 105} for s in ("SPY", "QQQ", "IWM")}
    assert regime.classify(up, {"pct_above_sma20": 70, "pct_up": 70})[0] == "risk_on"
    assert regime.classify(dn, {"pct_above_sma20": 30, "pct_up": 20})[0] == "risk_off"
    assert regime.classify(up, {"pct_above_sma20": 30, "pct_up": 20})[0] in ("neutral", "risk_on")
    assert regime.classify({"SPY": {}}, {})[0] == "neutral"


def test_regime_cache(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(regime, "compute", lambda: calls.append(1) or {"regime": "neutral", "ts": __import__("time").time()})
    p = str(tmp_path / "c.json")
    regime.get(path=p); r = regime.get(path=p)
    assert len(calls) == 1 and r["cached"]


# ---- dilution ----
SUB = {"filings": {"recent": {"form": ["424B5", "8-K", "8-K", "S-3", "10-Q", "S-1"],
                              "filingDate": ["2026-10-20", "2026-10-15", "2026-10-10", "2026-10-01", "2026-10-05", "2026-08-01"],
                              "accessionNumber": ["0001-26-1", "0001-26-2", "0001-26-3", "0001-26-4", "0001-26-5", "0001-26-6"],
                              "primaryDocument": ["a.htm", "b.htm", "c.htm", "d.htm", "e.htm", "f.htm"],
                              "items": ["", "3.02,9.01", "2.02", "", "", ""]}}}


def test_dilution_scan():
    from datetime import date
    fl = dilution.scan_filings(SUB, 123, 30, date(2026, 10, 23))
    forms = [f["form"] for f in fl]
    assert forms == ["424B5", "8-K", "S-3"]
    assert fl[0]["level"] == "high" and fl[2]["level"] == "medium"
    assert fl[0]["link"].endswith("/123/000126" + "1/a.htm")


def test_dilution_fail_open(monkeypatch):
    def boom(*a, **k): raise ConnectionError("no net")
    monkeypatch.setattr(dilution, "cik_for", boom)
    r = dilution.check("ZZZZ")
    assert r["risk"] == "unknown" and "error" in r


# ---- journal ----
def test_journal_math():
    bars = pd.DataFrame({"High": [10.2, 10.6, 10.1], "Low": [9.9, 10.0, 9.7]},
                        index=pd.date_range("2026-10-23 10:00", periods=3, freq="1min"))
    row = journal.build_row("BRK", "X", 2, 10.0, 9.5, pd.Timestamp("2026-10-23 10:00:30"), 9.98, "t",
                            pd.Timestamp("2026-10-23 10:02"), 9.8, "stop", bars, "1m")
    assert row["R"] == pytest.approx(-0.4) and row["mfe_R"] == pytest.approx(1.2) and row["mae_R"] == pytest.approx(-0.6)
    assert row["slippage"] == pytest.approx(0.02) and "gave back" in row["verdict"]
    assert journal.signal_from("buy-stop 4.47 touched") == 4.47
    assert journal.signal_from("entry_limit 1.375, stop") == pytest.approx(1.365)
    assert journal.exit_reason_from("ORB stop hit: 9:40") == "stop"


def test_journal_backfill_report(tmp_path):
    p = tmp_path / "paper.csv"; j = str(tmp_path / "j.csv")
    p.write_text('time,strategy,symbol,side,qty,price,stop,R,reason,book_pnl\n'
                 '2026-10-22 09:35:15,ORB,ZURA,buy,3,4.48,4.30,0.54,"buy-stop 4.47 touched",0\n'
                 '2026-10-22 09:40:00,ORB,ZURA,sell,3,4.27,4.30,-1.17,"ORB stop hit",-0.63\n'
                 '2026-10-22 10:00,BRK,TRON,buy,8,1.37,1.305,0.52,"entry_limit 1.375",0\n')
    before = p.read_text()
    rows = journal.backfill(None, False, j, str(p))
    assert len(rows) == 2 and p.read_text() == before
    journal.backfill(None, False, j, str(p))          # idempotent
    d = journal.load(j); assert len(d) == 2
    rep = journal.report(j)
    assert rep["ORB"]["closed"] == 1 and rep["ORB"]["avg_R"] == pytest.approx(-1.167, abs=1e-3)
    assert rep["BRK"]["open"] == 1


# ---- check integration ----
def test_check_extras_fail_open(monkeypatch):
    monkeypatch.setattr(regime, "get", lambda: (_ for _ in ()).throw(RuntimeError("down")))
    monkeypatch.setattr(dilution, "check", lambda t: {"ticker": t, "risk": "unknown", "error": "x"})
    monkeypatch.setattr(check, "EXTRAS_LOG", os.devnull)
    v = {"qualifies": True, "reasons": []}
    check.add_extras(v, "HOS", 7.0)
    assert v["qualifies"] is True and v["reasons"] == []
    assert "error" in v["regime"] and v["setup_stats"]["setup"] == "BRK" and len(v["extras_warnings"]) == 2
