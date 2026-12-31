"""Intraday replay of lib.strategy rules with costs (adapted from UFGenius backtest/intraday_engine.py).
  python -m lib.backtest --symbols A B C [--period 60d] [--early] [--out results.csv]
Fills: entry at NEXT bar open + cost (no look-ahead); stops fill at min(stop, bar open) - cost;
same-bar stop-and-target ambiguity resolved pessimistically (stop first)."""
from __future__ import annotations
import argparse, json, math, sys
from dataclasses import dataclass
import numpy as np
import pandas as pd
from .bars import rth
from .early import evaluate_early, EarlyParams
from .features import vwap_series, ema
from .strategy import breakout_at, StratParams


@dataclass
class Costs:
    half_spread_min: float = 0.005    # half a 1c spread
    half_spread_pct: float = 0.15     # or 0.15% of price, whichever larger
    slippage_pct: float = 0.05

    def per_side(self, price):
        return max(self.half_spread_min, price * self.half_spread_pct / 100) + price * self.slippage_pct / 100


def simulate_day(sess, prev_close, prev_high, p=StratParams(), c=Costs(), use_early=False, ep=EarlyParams()):
    trades = []
    if len(sess) < p.min_bars + 2 or not prev_close:
        return trades
    vw = vwap_series(sess)
    e9 = ema(sess["Close"])
    i = p.min_bars
    n = len(sess)
    while i < n - 1:
        bo = breakout_at(sess, i, p, vw)
        if bo and use_early:
            v = evaluate_early(sess.iloc[:i + 1], prev_close, prev_high=prev_high, p=ep)
            if not v["fire"]:
                bo = None
        if not bo:
            i += 1
            continue
        if not (0.5 <= bo["entry"] <= 10):
            i += 1
            continue
        j = i + 1
        o = float(sess["Open"].iloc[j])
        entry = o + c.per_side(o)
        stop = bo["stop"]
        risk = entry - stop
        if risk <= 0:
            i += 1
            continue
        pos = {"entry": entry, "stop": stop, "risk": risk, "be_armed": False, "half_sold": False}
        legs = []   # (fraction, exit_price)
        rem = 1.0
        exit_reason = None
        k = j
        while k < n:
            bar = sess.iloc[k]
            # 1) stop check first (pessimistic)
            if bar["Low"] <= pos["stop"]:
                px = min(pos["stop"], float(bar["Open"]))
                legs.append((rem, px - c.per_side(px))); rem = 0; exit_reason = "stop"
                break
            # 2) half target
            tgt = entry + p.half_r * risk
            if not pos["half_sold"] and bar["High"] >= tgt:
                legs.append((0.5, tgt - c.per_side(tgt))); rem = 0.5; pos["half_sold"] = True
            # 3) BE
            if not pos["be_armed"] and bar["High"] >= entry + p.be_r * risk:
                pos["be_armed"] = True
                pos["stop"] = max(pos["stop"], entry)
            # 4) end-of-bar: 9EMA close exit once BE armed, flat time
            t = sess.index[k].strftime("%H:%M")
            if (pos["be_armed"] and bar["Close"] < e9.iloc[k]) or t >= p.flat_at or k == n - 1:
                px = float(bar["Close"])
                legs.append((rem, px - c.per_side(px))); rem = 0
                exit_reason = "ema9" if pos["be_armed"] and bar["Close"] < e9.iloc[k] else "eod"
                break
            # 5) trail after half
            if pos["half_sold"]:
                pos["stop"] = max(pos["stop"], float(bar["Low"]) - p.tick)
            k += 1
        px_avg = sum(f * x for f, x in legs)
        r_mult = (px_avg - entry) / risk
        trades.append({"date": str(sess.index[j].date()), "entry_time": sess.index[j].strftime("%H:%M"),
                       "entry": round(entry, 4), "stop0": stop, "risk": round(risk, 4),
                       "risk_pct": round(risk / entry * 100, 2), "exit_avg": round(px_avg, 4),
                       "exit_time": sess.index[min(k, n - 1)].strftime("%H:%M"), "exit_reason": exit_reason,
                       "half_hit": pos["half_sold"], "R": round(r_mult, 3), "ret_pct": round((px_avg / entry - 1) * 100, 2),
                       "chg_at_entry": round((bo["entry"] / prev_close - 1) * 100, 1)})
        if p.first_only:
            break
        i = k + 1
    return trades


def run_symbol(sym, bars, **kw):
    r = rth(bars)
    out = []
    days = sorted(set(r.index.date))
    for a, b in zip(days, days[1:]):
        prev = r[r.index.date == a]
        sess = r[r.index.date == b]
        for t in simulate_day(sess, float(prev["Close"].iloc[-1]), float(prev["High"].max()), **kw):
            t["symbol"] = sym
            out.append(t)
    return out


def size_whole(entry, stop, account=30.0, max_risk=0.60):
    rps = entry - stop
    if rps <= 0:
        return 0
    return int(min(max_risk / rps, account / entry) + 1e-9)


def metrics(df: pd.DataFrame, account=30.0) -> dict:
    if df.empty:
        return {"trades": 0}
    df = df.sort_values(["date", "entry_time"]).copy()
    df["shares"] = [size_whole(e, e - r, account) for e, r in zip(df.entry, df.risk)]
    df["pnl_usd"] = df.shares * df.risk * df.R
    taken = df[df.shares >= 1]
    eq = account + taken.pnl_usd.cumsum()
    peak = np.maximum.accumulate(np.concatenate([[account], eq.values]))
    dd = (np.concatenate([[account], eq.values]) - peak).min()
    rcurve = df.R.cumsum()
    rdd = (rcurve - np.maximum.accumulate(np.concatenate([[0], rcurve.values]))[1:]).min()
    wins = df[df.R > 0]; losses = df[df.R <= 0]
    return {"trades": int(len(df)), "win_rate_pct": round(len(wins) / len(df) * 100, 1),
            "avg_R": round(df.R.mean(), 3), "median_R": round(df.R.median(), 3),
            "avg_win_R": round(wins.R.mean(), 3) if len(wins) else None,
            "avg_loss_R": round(losses.R.mean(), 3) if len(losses) else None,
            "expectancy_R": round(df.R.mean(), 3), "total_R": round(df.R.sum(), 2),
            "max_drawdown_R": round(float(rdd), 2), "half_target_hit_pct": round(df.half_hit.mean() * 100, 1),
            "avg_risk_pct": round(df.risk_pct.mean(), 2),
            "account30": {"trades_sizable_1sh": int(len(taken)), "skipped_lt_1sh": int(len(df) - len(taken)),
                          "total_pnl_usd": round(float(taken.pnl_usd.sum()), 2),
                          "avg_pnl_usd": round(float(taken.pnl_usd.mean()), 3) if len(taken) else None,
                          "max_drawdown_usd": round(float(dd), 2)}}


def main(argv=None):
    ap = argparse.ArgumentParser(prog="lib.backtest")
    ap.add_argument("--symbols", nargs="+", required=True)
    ap.add_argument("--period", default="60d")
    ap.add_argument("--interval", default="5m")
    ap.add_argument("--alpaca", action="store_true", help="fetch bars from Alpaca Stock Market Data v2")
    ap.add_argument("--early", action="store_true")
    ap.add_argument("--all-breakouts", action="store_true")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    from .data import yf_bars
    rows = []
    for s in a.symbols:
        try:
            b = yf_bars(s, period=a.period, interval=a.interval, prefer_alpaca=True)
        except Exception:
            continue
        if b.empty:
            continue
        rows += run_symbol(s, b, use_early=a.early, p=StratParams(first_only=not a.all_breakouts))
    df = pd.DataFrame(rows)
    if a.out and not df.empty:
        df.to_csv(a.out, index=False)
    print(json.dumps(metrics(df), indent=1))


if __name__ == "__main__":
    sys.exit(main())
