"""2026-12-01 penny_runner honest fills, chase cap in R, poll model, and the 1-minute `fast` PAPER entry loop."""
import json, os
from datetime import datetime
import pandas as pd
import pytest
import penny_runner as pr
from lib.bars import ET


@pytest.fixture(autouse=True)
def _restore_p(tmp_path, monkeypatch):
    """2026-12-01 review plan: these tests cover the PRE-review mechanics (bar fills, full buying power, no entry
    gates), so they run against a copy of live_config without the review_plan block. The review plan itself is
    covered in tests/test_penny_review_2026_12_01.py."""
    saved = dict(pr.P)
    try:
        c = json.load(open(pr.LIVE_CONFIG_JSON))
    except Exception:
        c = {}
    c.pop("review_plan", None)
    c.setdefault("rules", {}).update(fill_mode="bar", sizing="full")
    cp = tmp_path / "live_config_legacy.json"
    cp.write_text(json.dumps(c))
    monkeypatch.setattr(pr, "LIVE_CONFIG_JSON", str(cp))
    pr.P.update(review_gates=False, sizing="full")
    yield
    pr.P.clear(); pr.P.update(saved)


def test_live_trading_off():
    assert pr.LIVE_TRADING_ENABLED is False


def test_entry_fill_inside_bar():
    pr.P.update(fill_mode="bar", fill_slip=0.005)
    # SEER 2026-11-30: trigger 1.90, bar o 1.90 h 1.92 -> 1.90 * 1.005 = 1.9095 (old model 1.93 was above the 1.92 high)
    assert pr.entry_fill(1.90, 1.90, 1.92) == pytest.approx(1.9095)
    assert pr.entry_fill(1.90, 1.95, 1.96) == pytest.approx(1.95 * 1.005)   # gap over trigger -> pay the open
    assert pr.entry_fill(2.00, 1.80, 1.85) == pytest.approx(1.85 * 1.005)   # trigger above the bar -> capped at high
    for trig, o, h in [(1.0, 1.1, 1.2), (0.5, 0.4, 0.45), (3, 3, 3)]:
        assert pr.entry_fill(trig, o, h) <= h * 1.005 + 1e-12


def test_exit_fill_inside_bar():
    pr.P.update(fill_mode="bar", fill_slip=0.005)
    # SEER close-stop: sold at next bar open 1.81 (low 1.81) -> 1.80095, not 1.7696
    assert pr.exit_fill(1.81, 1.81, 1.81, "stop_mkt") == pytest.approx(1.81 * 0.995)
    assert pr.exit_fill(1.82, 1.85, 1.70, "stop") == pytest.approx(1.82 * 0.995)  # intrabar stop at the stop
    assert pr.exit_fill(1.82, 1.75, 1.70, "stop") == pytest.approx(1.75 * 0.995)  # gap below the stop -> the open
    assert pr.exit_fill(3.0, 2.0, 1.9, "limit") == 3.0                             # resting +50% limit
    for px, o, l, k in [(1.0, 0.9, 0.95, "stop"), (0.2, 0.25, 0.21, "stop"), (1.0, 1.0, 0.99, "market")]:
        assert pr.exit_fill(px, o, l, k) >= l * 0.995 - 1e-12


def test_slip_ticks():
    pr.P.update(fill_mode="bar", fill_slip=0.0, fill_slip_ticks=1)
    assert pr.entry_fill(2.0, 2.0, 2.1) == pytest.approx(2.01)
    assert pr.entry_fill(0.5, 0.5, 0.6) == pytest.approx(0.5001)


def test_legacy_mode_unchanged():
    pr.P.update(fill_mode="legacy")
    assert pr.entry_fill(1.9, 1.9, 1.92) == pytest.approx(1.9 * (1 + pr.cost_side(1.9)))
    assert pr.exit_fill(1.81, 1.81, 1.81, "stop_mkt") == pytest.approx(1.81 * (1 - pr.cost_side(1.81) - 0.01))
    assert pr.exit_fill(3.0, 2.0, 1.9, "limit") == pytest.approx(3.0 * (1 - pr.cost_side(3.0)))


def test_chase_cap_r():
    pr.P["chase_cap_r"] = None
    assert pr.chase_ok_r(1.0, 0.9, 5.0)
    pr.P["chase_cap_r"] = 0.25
    assert pr.chase_ok_r(1.0, 0.9, 1.025)
    assert not pr.chase_ok_r(1.0, 0.9, 1.026)


def test_step_close_stop_inside_bar():
    pr.P.update(fill_mode="bar", fill_slip=0.005)
    pos = pr.new_pos("X", {"price": 1.90, "stop": 1.82, "t1": 2.85, "t2": 3.8, "setup": "PMH_BREAK"}, 10, 1.9095, "T", "t")
    pos["stop_mode"] = "close"
    ev = []
    assert pr.step(pos, "t1", 1.84, 1.85, 1.81, 1.815, [], ev) is False and pos.get("pending_exit")
    assert pr.step(pos, "t2", 1.81, 1.83, 1.80, 1.82, [], ev) is True
    assert ev[-1]["price"] >= 1.80 * 0.995 and ev[-1]["price"] == pytest.approx(1.81 * 0.995, abs=1e-4)


def _day(rows, day="2026-12-02", start="09:30"):
    idx = pd.date_range(pd.Timestamp(f"{day} {start}", tz=ET), periods=len(rows), freq="1min")
    return pd.DataFrame(rows, columns=["Open", "High", "Low", "Close", "Volume"], index=idx)


def _pmh_day(day="2026-12-02"):
    pm = _day([(1.10, 1.20, 1.08, 1.15, 50_000)] * 10, day, "09:20")          # premarket high 1.20
    rth = _day([(1.21, 1.23, 1.15, 1.18, 200_000),                                  # 09:30 open gap +21%, close < PMH
                (1.18, 1.26, 1.17, 1.25, 300_000),                                  # 09:31 close 1.25 > PMH & prior highs -> signal
                (1.26, 1.27, 1.25, 1.265, 300_000)]                                 # 09:32 forming / entry bar
               + [(1.265, 1.27, 1.25, 1.26, 100_000)] * 30, day)
    return pd.concat([pm, rth])


def test_entry_index_poll_model():
    df = _pmh_day()
    i = list(df.index.strftime("%H:%M")).index("09:31")
    pr.P.update(poll_min=1, poll_lag=0, entry_delay=0)
    assert df.index[pr._entry_index(df, i)].strftime("%H:%M") == "09:32"
    pr.P.update(poll_min=5, poll_lag=1)
    assert df.index[pr._entry_index(df, i)].strftime("%H:%M") == "09:36"   # */5 routine at 09:35 + 1 min run latency


def test_run_day_fill_inside_bar():
    pr.P.update(fill_mode="bar", fill_slip=0.005, poll_min=1, poll_lag=0, chase_cap_r=None)
    df = _pmh_day()
    tr = pr.run_day("X", df, 1.0, 0.0, 100, setups=["PMH_BREAK"])
    assert tr, "expected a PMH_BREAK trade"
    t = tr[0]
    bar = df.loc[t["entry_ts"]]
    assert t["fill"] <= bar.High * 1.005 + 1e-9 and t["fill"] == pytest.approx(max(1.25, 1.26) * 1.005, abs=1e-4)
    pr.P["chase_cap_r"] = 0.01  # 1.26 open is > 0.01R over the 1.25 signal -> skipped
    assert pr.run_day("X", df, 1.0, 0.0, 100, setups=["PMH_BREAK"]) == []


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    monkeypatch.setattr(pr, "BOOK_JSON", str(tmp_path / "book.json"))
    monkeypatch.setattr(pr, "TRADES_CSV", str(tmp_path / "trades.csv"))
    monkeypatch.setattr(pr, "FAST_DIR", str(tmp_path / "fast"))
    monkeypatch.setattr(pr._book_lock, "PATH", str(tmp_path / "book.lock"))
    monkeypatch.setattr(pr, "_notes", lambda s: {"dilution": "low"})
    monkeypatch.setattr(pr, "_sec_check", lambda *a, **k: None)
    import lib.halts as H
    monkeypatch.setattr(H, "fetch", lambda *a, **k: ([], False))
    real_wr = pr._write_reported

    def wr(today, res):  # redirect reported_<day>.json into tmp
        old = pr.SCAN_DIR
        pr.SCAN_DIR = str(tmp_path)
        try:
            return real_wr(today, res)
        finally:
            pr.SCAN_DIR = old
    monkeypatch.setattr(pr, "_write_reported", wr)
    return tmp_path


def test_fast_enters_once_and_writes_events(sandbox):
    df = _pmh_day()
    cands = lambda: [{"symbol": "XPMH", "prev_close": 1.0, "price": 1.26, "chg": 0.26}]
    bars = lambda syms: {"XPMH": df}
    now = datetime(2026, 12, 2, 9, 32, 20, tzinfo=ET)
    r = pr.fast(now=now, bars_fn=bars, cands_fn=cands)
    assert len(r["opened"]) == 3 and r["opened"][0]["price"] == pytest.approx(1.265 * 1.005, abs=1e-4)
    assert r["opened"][0]["price"] <= 1.27 * 1.005
    rep = json.load(open(sandbox / "reported_2026-12-02.json"))
    assert "XPMH" in rep["penny_runner"] and len(rep["penny_trade_events"]) == 3
    assert all(e["key"].startswith("TIER_") and "|XPMH|OPEN|" in e["key"] for e in rep["penny_trade_events"])
    book = json.load(open(sandbox / "book.json"))
    assert book["entries_today"]["XPMH"] == 1 and book["signals_taken"] == ["XPMH|PMH_BREAK|09:31"]
    # next minute: same signal is never entered again, no extra events
    r2 = pr.fast(now=datetime(2026, 12, 2, 9, 33, 5, tzinfo=ET), bars_fn=bars, cands_fn=cands)
    assert r2["opened"] == [] and r2.get("quiet")
    # the 5-min live book's shared helper also refuses the same signal
    g = pr.signals(df[df.index <= pd.Timestamp("2026-12-02 09:31", tz=ET)], 1.0, 0.0, 1, ["PMH_BREAK"])[-1]
    res = {"opened": []}
    book["tiers"]["TIER_100"]["open"] = []
    assert pr._paper_enter(book, "XPMH", g, 1.3, 1.3, df.index[-1], pr.DEFAULT_EXIT, res) == 0


def test_fast_stale_signal_not_entered(sandbox):
    df = _pmh_day()
    r = pr.fast(now=datetime(2026, 12, 2, 9, 40, 5, tzinfo=ET), bars_fn=lambda s: {"XPMH": df},
                cands_fn=lambda: [{"symbol": "XPMH", "prev_close": 1.0, "price": 1.26, "chg": 0.26}])
    assert r["opened"] == [] and r.get("stale")


def test_fast_drops_small_gaps_and_is_quiet(sandbox):
    df = _pmh_day()
    df.loc[df.index.strftime("%H:%M") == "09:30", "Open"] = 1.05  # only +5% open gap -> not a PMH_BREAK name
    calls = []
    bars = lambda s: calls.append(list(s)) or {"XPMH": df}
    cands = lambda: [{"symbol": "XPMH", "prev_close": 1.0, "price": 1.26, "chg": 0.26}]
    r = pr.fast(now=datetime(2026, 12, 2, 9, 32, 20, tzinfo=ET), bars_fn=bars, cands_fn=cands)
    assert r["opened"] == [] and r.get("quiet")
    pr.fast(now=datetime(2026, 12, 2, 9, 33, 20, tzinfo=ET), bars_fn=bars, cands_fn=cands)
    assert len(calls) == 1  # dropped name is not re-fetched (Yahoo rate limits)


def test_fast_outside_window_and_holiday(sandbox):
    assert "outside" in pr.fast(now=datetime(2026, 12, 2, 11, 30, tzinfo=ET))["note"]
    assert pr.fast(now=datetime(2026, 12, 25, 9, 45, tzinfo=ET))["note"] == "market closed"


def test_research_pick_excludes_hod3x():
    rows = [dict(setups="PMH_BREAK", exit="C_thirds50_100_trail10", trades=16, total=90.1, PF=1.91, maxDD=-88.28, H1=174.5, H2=-84.4, ex_best=19.0),
            dict(setups="HOD_3X", exit="C_thirds50_100_trail10", trades=26, total=72.29, PF=1.4, maxDD=-120.83, H1=177.96, H2=-105.67, ex_best=28.95)]
    assert "HOD_3X" in pr.RESEARCH_EXCLUDE
    cfg = pr._pick(pd.DataFrame(rows), 20, 2989)
    assert cfg["live_setups"] == ["PMH_BREAK"]


# ---------------------------------------------------------------- 2026-12-01 jemfix
def _gap_day(day="2026-12-02"):
    """Prior close 1.00; premarket high 2.50; opens 2.10 (+110%); 09:35 closes 2.80 (> PMH, +33% over the open)."""
    pm = _day([(2.0, 2.5, 1.9, 2.2, 50_000)] * 10, day, "09:20")
    rth = _day([(2.10, 2.20, 2.00, 2.15, 400_000)] * 5                    # 09:30-09:34 chop, $ volume > 300K
               + [(2.20, 2.85, 2.20, 2.80, 600_000),                       # 09:35 signal bar (GAP_PMH + GAP_RUN)
                  (2.80, 2.90, 2.75, 2.85, 300_000)]                       # 09:36 forming
               + [(2.85, 2.9, 2.8, 2.85, 100_000)] * 20, day)
    return pd.concat([pm, rth])


@pytest.fixture
def gap_sandbox(sandbox, monkeypatch):
    gd = sandbox / "gapper"; gd.mkdir()
    (gd / "flagged_2026-12-02.json").write_text(json.dumps({"XGAP": {"first_flag": "06:00", "first_price": 2.2, "pc": 1.0}}))
    monkeypatch.setattr(pr, "GAPPER_DIR", str(gd))
    monkeypatch.setattr(pr, "SCAN_DIR", str(sandbox))  # reported_<day>.json read/write in tmp
    return sandbox


def test_fast_gapper_alerts_alert_only_and_dedupe(gap_sandbox):
    df = _gap_day()
    calls = []
    bars = lambda syms: calls.append(list(syms)) or {"XGAP": df}
    now = datetime(2026, 12, 2, 9, 36, 10, tzinfo=ET)
    r = pr.fast(now=now, bars_fn=bars, cands_fn=lambda: [])
    keys = sorted(a["key"] for a in r["alerts"])
    assert keys == ["XGAP|GAP_PMH", "XGAP|GAP_RUN"]
    assert r["opened"] == [] and all("alert-only" in a["book"] for a in r["alerts"])
    assert all(a["signal_time"] == "09:35" and a["source"] == "fast_1m_gapper" for a in r["alerts"])
    rep = json.load(open(gap_sandbox / "reported_2026-12-02.json"))
    assert {"XGAP|GAP_PMH", "XGAP|GAP_RUN"} <= set(rep["penny_runner"])
    assert set(r["undelivered_alerts"]) >= {"XGAP|GAP_PMH", "XGAP|GAP_RUN"}
    book = json.load(open(gap_sandbox / "book.json"))
    assert all(not t["open"] for t in book["tiers"].values()) and not book["entries_today"]
    # next minute: nothing re-alerted, and no bar request once both keys are decided
    r2 = pr.fast(now=datetime(2026, 12, 2, 9, 37, 10, tzinfo=ET), bars_fn=bars, cands_fn=lambda: [])
    assert r2["alerts"] == [] and r2.get("quiet") and len(calls) == 1


def test_fast_gapper_skips_keys_already_reported_by_live(gap_sandbox):
    (gap_sandbox / "reported_2026-12-02.json").write_text(json.dumps({"penny_runner": {"XGAP|GAP_PMH": {"symbol": "XGAP"}},
                                                                     "penny_delivered_to_rahul": ["XGAP|GAP_PMH"]}))
    r = pr.fast(now=datetime(2026, 12, 2, 9, 36, 10, tzinfo=ET), bars_fn=lambda s: {"XGAP": _gap_day()}, cands_fn=lambda: [])
    assert [a["key"] for a in r["alerts"]] == ["XGAP|GAP_RUN"]


def test_fast_gapper_alerts_even_when_book_locked_and_stale_not_sent(gap_sandbox):
    df = _gap_day()
    pr._atomic(pr.BOOK_JSON, {**pr._load_book("2026-12-02")})
    b = json.load(open(pr.BOOK_JSON))
    for t in b["tiers"].values():
        t["stopped_out_today"] = True
    pr._atomic(pr.BOOK_JSON, b)
    r = pr.fast(now=datetime(2026, 12, 2, 9, 36, 10, tzinfo=ET), bars_fn=lambda s: {"XGAP": df}, cands_fn=lambda: [])
    assert len(r["alerts"]) == 2 and r["opened"] == []


def test_fast_gapper_stale_signal_not_alerted(gap_sandbox):
    r = pr.fast(now=datetime(2026, 12, 2, 9, 50, 10, tzinfo=ET), bars_fn=lambda s: {"XGAP": _gap_day()}, cands_fn=lambda: [])
    assert r["alerts"] == [] and sorted(r["gap_stale"]) == ["XGAP|GAP_PMH", "XGAP|GAP_RUN"]


def test_paper_enter_one_open_position_per_tier(sandbox):
    df = _pmh_day()
    g = pr.signals(df[df.index <= pd.Timestamp("2026-12-02 09:31", tz=ET)], 1.0, 0.0, 1, ["PMH_BREAK"])[-1]
    book = pr._load_book("2026-12-02")
    other = pr.new_pos("OTHR", g, 10, 1.0, "TIER_100", df.index[0])
    book["tiers"]["TIER_100"]["open"] = [other]
    book["tiers"]["TIER_100"]["cash"] = 50.0  # leftover cash alone must not allow a second position
    res = {"opened": []}
    n = pr._paper_enter(book, "XPMH", g, 1.26, 1.27, df.index[-1], pr.DEFAULT_EXIT, res)
    assert n == 2 and sorted(o["tier"] for o in res["opened"]) == ["TIER_200", "TIER_500"]
    assert [p["symbol"] for p in book["tiers"]["TIER_100"]["open"]] == ["OTHR"]
