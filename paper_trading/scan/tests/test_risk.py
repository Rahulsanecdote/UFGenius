from datetime import datetime
import pandas as pd
from lib.risk import size, guard, day_trades, load_trades, RiskParams


def tr(rows):
    df = pd.DataFrame(rows, columns=["time", "symbol", "side", "qty", "price", "realized_pnl"])
    df["time"] = pd.to_datetime(df["time"])
    return df


def test_size_whole_shares():
    assert size(1.26, 1.20)["shares"] == 10           # 0.60/0.06=10, cash 30/1.26=23
    assert size(20.62, 20.29)["shares"] == 1          # risk .33
    assert size(20.62, 19.90)["shares"] == 0          # 1 sh risks .72 > .60
    assert size(35, 34.9)["shares"] == 0              # can't afford
    assert size(1, 1.1)["shares"] == 0


def test_daily_cap_and_cooldown():
    t = tr([("2026-10-21 10:00", "A", "buy", 10, 1, 0), ("2026-10-21 10:30", "A", "sell", 10, .88, -1.20)])
    g = guard(t, datetime(2026, 10, 21, 10, 45))
    assert not g["allowed"] and any("daily loss" in r for r in g["reasons"]) and g["cooldown_until"] == "11:00"
    t2 = tr([("2026-10-21 10:00", "A", "buy", 10, 1, 0), ("2026-10-21 10:30", "A", "sell", 10, .95, -.50)])
    assert not guard(t2, datetime(2026, 10, 21, 10, 45))["allowed"]
    assert guard(t2, datetime(2026, 10, 21, 11, 5))["allowed"]


def test_pdt_rolling():
    t = tr([("2026-10-15 10:00", "A", "buy", 1, 1, 0), ("2026-10-15 11:00", "A", "sell", 1, 1, 0),
            ("2026-10-20 10:00", "B", "buy", 1, 1, 0), ("2026-10-20 11:00", "B", "sell", 1, 1, 0),
            ("2026-10-21 10:00", "C", "buy", 1, 1, 0), ("2026-10-21 11:00", "C", "sell", 1, 1, 0),
            ("2026-10-21 12:00", "D", "buy", 1, 1, 0)])
    now = datetime(2026, 10, 21, 13, 0)
    assert len(day_trades(t, now)) == 3
    g = guard(t, now)
    assert not g["allowed"] and "PDT" in g["reasons"][0]
    assert guard(t, now, holding_overnight_ok=True)["allowed"]
    assert len(day_trades(t, datetime(2026, 10, 22, 9, 0))) == 2   # 10-15 rolls off


def test_real_log_counts_today():
    t = load_trades()
    if t.empty:
        return
    dts = day_trades(t, datetime(2026, 10, 21, 15, 0))
    assert ("2026-10-21", "PDSB") in dts
