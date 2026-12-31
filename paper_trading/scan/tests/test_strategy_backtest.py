import pandas as pd
from lib.strategy import breakout_at, manage, StratParams
from lib.backtest import simulate_day, Costs, metrics, size_whole


def day(bars, tail):
    rows = [(1.0, 1.02, .98, 1.0, 1000)] * 6 + tail
    return bars(rows)


def test_breakout_detected(bars):
    s = day(bars, [(1.0, 1.06, 1.0, 1.05, 5000)])
    b = breakout_at(s, 6)
    assert b and b["stop"] == .99 and abs(b["risk"] - .06) < 1e-9 and b["vol_surge"] == 5


def test_no_breakout_without_volume_or_vwap(bars):
    assert breakout_at(day(bars, [(1.0, 1.06, 1.0, 1.05, 1500)]), 6) is None
    assert breakout_at(day(bars, [(1.0, 1.06, 1.0, 1.01, 5000)]), 6) is None  # lower-half close


def test_manage_be_and_half():
    pos = {"entry": 1.0, "stop": .94, "risk": .06}
    bar = pd.Series({"Open": 1.0, "High": 1.13, "Low": 1.0, "Close": 1.12})
    prev = pd.Series({"Open": 1.0, "High": 1.05, "Low": 1.02, "Close": 1.04})
    r = manage(pos, bar, prev, ema9=1.05)
    assert r["position"]["be_armed"] and r["position"]["half_sold"] and r["position"]["stop"] >= 1.0


def test_sim_winner_and_loser_with_costs(bars):
    win = day(bars, [(1.0, 1.06, 1.0, 1.05, 5000), (1.05, 1.10, 1.05, 1.09, 4000), (1.09, 1.25, 1.09, 1.24, 4000),
                     (1.24, 1.26, 1.20, 1.21, 2000)] + [(1.21, 1.22, 1.15, 1.16, 1000)] * 3)
    t = simulate_day(win, prev_close=1.0, prev_high=1.02)
    assert len(t) == 1 and t[0]["half_hit"] and t[0]["R"] > 1
    lose = day(bars, [(1.0, 1.06, 1.0, 1.05, 5000), (1.05, 1.05, .95, .96, 4000)] + [(.96, .97, .95, .96, 1000)] * 3)
    t = simulate_day(lose, prev_close=1.0, prev_high=1.02)
    assert t[0]["exit_reason"] == "stop" and t[0]["R"] < -1    # costs + entry at next open make it worse than -1R


def test_costs_floor():
    assert Costs().per_side(1.0) >= 0.005


def test_metrics_and_sizing():
    df = pd.DataFrame([{"date": "d", "entry_time": "10:00", "entry": 1.0, "risk": .05, "R": 2.0, "risk_pct": 5, "half_hit": True},
                       {"date": "d", "entry_time": "11:00", "entry": 1.0, "risk": .05, "R": -1.0, "risk_pct": 5, "half_hit": False}])
    m = metrics(df)
    assert m["trades"] == 2 and m["win_rate_pct"] == 50 and m["expectancy_R"] == .5 and m["max_drawdown_R"] == -1
    assert size_whole(1.0, .95) == 12 and size_whole(25, 24) == 0
