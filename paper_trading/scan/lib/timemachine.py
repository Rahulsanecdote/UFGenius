"""Time Machine: Monte Carlo replay of the rest of the session + historical analogs.

Ported/adapted from trader-timemachine/timemachine.py in
https://github.com/Jakeschincariol/day-trader-skill (MIT License, Copyright (c) Jake Schincariol).
Algorithm kept: pool of past FULL 78-bar RTH sessions; for each bar slot, bars as (o,h,l,c)/prev close;
each replay walks bars k+1..last, drawing slot j = i +/- window from the pool, scaled to the running price;
stop checked before target in every bar. Changes here: numpy-vectorised, pandas bar input (lib.bars),
our cost model (lib.backtest.Costs) applied to expected R, and analogs can use any lib.patterns setup.

    python -m lib.timemachine T --bars f.csv --entry E --stop S --target X [--until 15:55] [--entry-time 10:15]
"""
from __future__ import annotations
import argparse, json, sys
from typing import Optional
import numpy as np
import pandas as pd
from .bars import normalize, rth
from .backtest import Costs

SESSION_BARS = 78
MIN_SESSIONS = 20


def full_sessions(bars: pd.DataFrame, before=None) -> list[tuple]:
    """[(date, ndarray (78,4) o,h,l,c)] for complete RTH sessions strictly before `before` (a date)."""
    r = rth(bars)
    out = []
    for d, s in r.groupby(r.index.date):
        if before is not None and d >= before:
            continue
        if len(s) == SESSION_BARS:
            out.append((d, s[["Open", "High", "Low", "Close"]].to_numpy(float)))
    return out


def build_pool(sessions) -> np.ndarray:
    """pool[s, i] = session s bar i as ratios to bar i-1 close. Shape (n_sessions, 78, 4); slot 0 unused."""
    A = np.stack([D for _, D in sessions])
    pc = np.concatenate([np.full((A.shape[0], 1), np.nan), A[:, :-1, 3]], axis=1)
    return A / pc[:, :, None]


def simulate(pool: np.ndarray, entry: float, stop: float, target: float, k: int, last: int,
             replays: int = 10000, seed: int = 19, window: int = 2) -> dict:
    """Replays bars k+1..last (slot indices 0..77). Long only."""
    risk = entry - stop
    if risk <= 0 or target <= entry:
        raise ValueError("need stop < entry < target")
    r_t = (target - entry) / risk
    nb = last - k
    if nb <= 0:
        return {"bars_left": 0, "p_target": 0.0, "p_stop": 0.0, "p_neither": 1.0, "avg_R": 0.0, "r_at_target": r_t}
    rng = np.random.default_rng(seed)
    slots = np.arange(k + 1, last + 1)[None, :] + (rng.integers(-window, window + 1, size=(replays, nb)) if window else 0)
    slots = np.clip(slots, 1, SESSION_BARS - 1)
    sess = rng.integers(0, pool.shape[0], size=(replays, nb))
    bars = pool[sess, slots]                       # (replays, nb, 4)
    closes = entry * np.cumprod(bars[:, :, 3], axis=1)
    prev = np.concatenate([np.full((replays, 1), entry), closes[:, :-1]], axis=1)
    hi, lo = prev * bars[:, :, 1], prev * bars[:, :, 2]
    BIG = nb + 1
    first_stop = np.where((lo <= stop).any(1), (lo <= stop).argmax(1), BIG)
    first_tgt = np.where((hi >= target).any(1), (hi >= target).argmax(1), BIG)
    is_stop = (first_stop <= first_tgt) & (first_stop < BIG)   # same bar -> stop (conservative)
    is_tgt = (first_tgt < first_stop)
    final = closes[:, -1]
    R = np.where(is_tgt, r_t, np.where(is_stop, -1.0, (final - entry) / risk))
    return {"replays": replays, "seed": seed, "window": window, "bars_left": int(nb),
            "p_target": round(float(is_tgt.mean()), 4), "p_stop": round(float(is_stop.mean()), 4),
            "p_neither": round(float(1 - is_tgt.mean() - is_stop.mean()), 4),
            "p_green": round(float((R > 0).mean()), 4), "avg_R": round(float(R.mean()), 4),
            "median_close": round(float(np.median(final)), 4),
            "p5_close": round(float(np.quantile(final, .05)), 4), "p95_close": round(float(np.quantile(final, .95)), 4),
            "r_at_target": round(r_t, 4)}


def history_orb(sessions, or_bars: int, stop_pct: float, target_r: float, last: int) -> dict:
    """Upstream's analog rule: first close above the opening range = entry, stop = stop_pct below,
    target = target_r * risk, else close at `last`. Gross R (no costs), as upstream."""
    Rs = []
    for _, D in sessions:
        oh = D[:or_bars, 1].max()
        kk = next((i for i in range(or_bars, last + 1) if D[i, 3] > oh), None)
        if kk is None:
            continue
        e = D[kk, 3]; s = e * (1 - stop_pct / 100); risk = e - s; t = e + target_r * risk
        oc = None
        for b in D[kk + 1:last + 1]:
            if b[2] <= s: oc = -1.0; break
            if b[1] >= t: oc = target_r; break
        Rs.append(oc if oc is not None else (D[last, 3] - e) / risk)
    return {"sessions": len(sessions), "triggered": len(Rs),
            "avg_R": round(float(np.mean(Rs)), 3) if Rs else None,
            "win_pct": round(float(np.mean(np.array(Rs) > 0) * 100), 1) if Rs else None}


def slot_of(minute_of_day: int) -> int:
    return int((minute_of_day - 570) // 5)


def evaluate(bars: pd.DataFrame, entry: float, stop: float, target: float, entry_minute: int,
             until_minute: int = 15 * 60 + 55, as_of=None, replays: int = 10000, seed: int = 19,
             costs: Costs = Costs(), with_history: bool = True) -> dict:
    """Verdict using only full sessions before `as_of` (date; default = last bar's date).
    entry_minute: ET minute-of-day of the bar in which the entry fills; replays start with that bar."""
    bars = normalize(bars)
    as_of = as_of or bars.index[-1].date()
    S = full_sessions(bars, before=as_of)
    if len(S) < MIN_SESSIONS:
        return {"ok": False, "reason": f"only {len(S)} full sessions before {as_of} (need {MIN_SESSIONS})"}
    pool = build_pool(S)
    k = slot_of(entry_minute) - 1
    last = min(SESSION_BARS - 1, slot_of(until_minute))
    sim = simulate(pool, entry, stop, target, k, last, replays, seed)
    risk = entry - stop
    cost_r = 2 * costs.per_side(entry) / risk
    out = {"ok": True, "sessions": len(S), **sim, "cost_R": round(cost_r, 4),
           "expected_R_net": round(sim["avg_R"] - cost_r, 4),
           "breakeven_p_target": round(1 / (1 + sim["r_at_target"]), 4)}
    if with_history:
        out["history"] = history_orb(S, 1, risk / entry * 100, sim["r_at_target"], last)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(prog="lib.timemachine")
    ap.add_argument("ticker"); ap.add_argument("--bars"); ap.add_argument("--yf", action="store_true"); ap.add_argument("--alpaca", action="store_true")
    ap.add_argument("--entry", type=float, required=True); ap.add_argument("--stop", type=float, required=True)
    ap.add_argument("--target", type=float, required=True)
    ap.add_argument("--entry-time", default=None, help="HH:MM ET of the entry bar (default: now/last bar)")
    ap.add_argument("--until", default="15:55"); ap.add_argument("--replays", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=19)
    a = ap.parse_args(argv)
    try:
        if a.bars:
            bars = pd.read_csv(a.bars)
        elif a.yf or a.alpaca:
            from .data import yf_bars
            bars = yf_bars(a.ticker, period="60d", interval="5m", prefer_alpaca=True)
        else:
            ap.error("need --bars, --yf, or --alpaca")
        bars = normalize(bars)
        if a.entry_time:
            h, m = map(int, a.entry_time.split(":"))
        else:
            t = bars.index[-1]; h, m = t.hour, t.minute
        uh, um = map(int, a.until.split(":"))
        v = evaluate(bars, a.entry, a.stop, a.target, h * 60 + m, uh * 60 + um, replays=a.replays, seed=a.seed)
    except Exception as e:
        print(json.dumps({"ticker": a.ticker.upper(), "ok": False, "error": f"{type(e).__name__}: {e}"})); return 3
    print(json.dumps({"ticker": a.ticker.upper(), **v}, default=str))
    return 0 if v.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
