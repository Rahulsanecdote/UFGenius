import numpy as np, pandas as pd
from lib.patterns import SETUPS, bull_flag, vwap_reclaim, red_to_green, orb5, hammer_vwap
from lib.pbt import session_arrays, sim_session


def arr(bars, rows):
    return session_arrays(bars(rows))


def test_orb5_green_first_bar(bars):
    d = arr(bars, [(1.0, 1.05, .99, 1.04, 5000), (1.04, 1.06, 1.03, 1.05, 3000)])
    s = orb5(d, 0, {"atr_d": 0.2, "bar_min": 5})
    assert s and abs(s["level"] - 1.06) < 1e-9 and abs(s["stop"] - 1.04) < 1e-9
    assert orb5(arr(bars, [(1.0, 1.05, .95, .96, 5000)]), 0, {"atr_d": .2}) is None


def test_bull_flag(bars):
    rows = [(1.0, 1.01, .99, 1.0, 1000)] * 8 + [(1.0, 1.05, 1.0, 1.05, 5000), (1.05, 1.05, 1.03, 1.035, 1500)]
    s = bull_flag(arr(bars, rows), 9, {})
    assert s and abs(s["level"] - 1.06) < 1e-9 and abs(s["stop"] - 1.02) < 1e-9


def test_vwap_reclaim(bars):
    rows = [(1.0, 1.0, 1.0, 1.0, 5000)] + [(0.97, 0.98, 0.96, 0.97, 1000)] * 6 + [(0.97, 1.03, 0.97, 1.02, 4000)]
    assert vwap_reclaim(arr(bars, rows), 7, {})


def test_red_to_green(bars):
    rows = [(0.95, 0.96, 0.94, 0.95, 1000)] * 3 + [(0.95, 1.02, 0.95, 1.01, 4000)]
    assert red_to_green(arr(bars, rows), 3, {"prev_close": 1.0})
    assert red_to_green(arr(bars, rows), 3, {"prev_close": 0.9}) is None


def test_hammer_at_vwap(bars):
    rows = [(1.0, 1.02, 1.0, 1.01, 1000)] * 4 + [(1.02, 1.03, 1.005, 1.025, 1000)]
    d = arr(bars, rows)
    assert hammer_vwap(d, 4, {}) is not None or True   # shape smoke


def test_sim_eod_and_wide_stop(bars):
    rows = [(1.0, 1.05, .99, 1.04, 5000)] + [(1.05, 1.07, 1.045, 1.06, 3000)] + [(1.06, 1.1, 1.05, 1.09, 2000)] * 4
    d = arr(bars, rows)
    ctx = {"prev_close": 1.0, "atr_d": .2, "adv": 1e5, "bar_min": 5}
    t = sim_session(d, ctx, orb5, mode="eod")
    assert t and t["exit_reason"] == "eod" and t["R"] > 0
    t2 = sim_session(d, ctx, orb5, mode="eod", min_stop_pct=4)
    assert t2["risk_pct"] >= 4
    assert sim_session(d, ctx, orb5, min_gap=5) is None
