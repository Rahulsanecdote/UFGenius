"""Candidate intraday setups as pure rule functions on numpy arrays of one RTH session.
Each signal fn(d, i, ctx) looks only at bars <= i (completed) and returns None or
{"type": "next_open"|"stop", "level": float|None, "stop": float}.
  next_open: buy at bar i+1 open.  stop: buy-stop at `level`, valid for bar i+1 only.
d = dict of arrays o,h,l,c,v,vwap,ema9,cumv ; ctx = {"prev_close","prev_high","atr_d","adv","bar_min"}."""
from __future__ import annotations
import numpy as np

TICK = 0.01


def _upper_close(d, i, frac=0.5):
    r = d["h"][i] - d["l"][i]
    return r > 0 and (d["c"][i] - d["l"][i]) / r >= frac


def hod_breakout(d, i, ctx):
    """Baseline (current auto-trader): close > prior HOD on >=2x vol, above VWAP, upper-half close."""
    if i < 3 or d["c"][i] <= d["h"][:i].max():
        return None
    base = d["v"][max(0, i - 6):i].mean()
    if base <= 0 or d["v"][i] < 2 * base or d["c"][i] < d["vwap"][i] or not _upper_close(d, i):
        return None
    return {"type": "next_open", "level": None, "stop": d["l"][i] - TICK}


def orb5(d, i, ctx):
    """Zarattini-Barbon-Aziz 5-min ORB (long side): first 5-min candle green -> buy-stop above its
    high; stop = 10% of 14-day ATR below entry. Only evaluated once (i = last bar of the OR)."""
    n = max(1, 5 // ctx.get("bar_min", 5))
    if i != n - 1:
        return None
    o, c, h = d["o"][0], d["c"][i], d["h"][:n].max()
    atr = ctx.get("atr_d")
    if c <= o or not atr:
        return None
    return {"type": "stop", "level": h + TICK, "stop": h + TICK - 0.10 * atr, "window": 78}


def bull_flag(d, i, ctx):
    """Impulse (>=3% rise over <=3 bars, the impulse bar(s) on >=2x vol) then a 1-3 bar pullback that
    retraces <50% on lighter volume and holds VWAP; buy-stop above the last pullback bar's high,
    stop under the pullback low. Also covers 'first pullback' (first such flag of the day)."""
    for pb in (1, 2, 3):
        s = i - pb  # impulse peak bar index
        if s < 3:
            continue
        peak = d["h"][s]
        if d["h"][s + 1:i + 1].max() > peak:          # pullback bars must not make new highs
            continue
        start = d["l"][max(0, s - 3):s + 1].min()
        if peak / start - 1 < 0.03:
            continue
        base = d["v"][max(0, s - 9):max(1, s - 3)].mean()
        if base <= 0 or d["v"][max(0, s - 2):s + 1].max() < 2 * base:
            continue
        pl = d["l"][s + 1:i + 1].min()
        if (peak - pl) > 0.5 * (peak - start) or pl < d["vwap"][i]:
            continue
        if d["v"][s + 1:i + 1].mean() >= d["v"][max(0, s - 2):s + 1].mean():
            continue
        return {"type": "stop", "level": d["h"][i] + TICK, "stop": pl - TICK}
    return None


def vwap_reclaim(d, i, ctx):
    """>=3 of prior 6 bars closed below VWAP; bar i closes back above VWAP, green, upper-half,
    volume >=1.5x prior-6 avg. Stop under the lowest low of the last 3 bars."""
    if i < 6:
        return None
    below = (d["c"][i - 6:i] < d["vwap"][i - 6:i]).sum()
    if below < 3 or d["c"][i] <= d["vwap"][i] or d["c"][i - 1] > d["vwap"][i - 1]:
        return None
    base = d["v"][i - 6:i].mean()
    if base <= 0 or d["v"][i] < 1.5 * base or d["c"][i] <= d["o"][i] or not _upper_close(d, i):
        return None
    return {"type": "next_open", "level": None, "stop": d["l"][i - 2:i + 1].min() - TICK}


def hammer_vwap(d, i, ctx):
    """Hammer or bullish engulfing whose low tags VWAP (within 0.5%) while price is above VWAP;
    buy-stop above the signal bar high, stop under its low."""
    if i < 3:
        return None
    o, h, l, c = d["o"][i], d["h"][i], d["l"][i], d["c"][i]
    vw = d["vwap"][i]
    if not (abs(l - vw) / vw <= 0.005 and c > vw):
        return None
    body = abs(c - o)
    rng = h - l
    hammer = rng > 0 and (min(o, c) - l) >= 2 * max(body, TICK) and (c - l) / rng >= 0.66
    po, pc = d["o"][i - 1], d["c"][i - 1]
    engulf = pc < po and c > o and c >= po and o <= pc
    if not (hammer or engulf):
        return None
    return {"type": "stop", "level": h + TICK, "stop": l - TICK}


def red_to_green(d, i, ctx):
    """Opened below prior close; bar i is the first to close above prior close, on >=1.5x vol.
    Stop under bar i low."""
    pc = ctx.get("prev_close")
    if not pc or i < 2 or d["o"][0] >= pc:
        return None
    if d["c"][i] <= pc or (d["c"][:i] > pc).any():
        return None
    base = d["v"][max(0, i - 6):i].mean()
    if base <= 0 or d["v"][i] < 1.5 * base:
        return None
    return {"type": "next_open", "level": None, "stop": d["l"][i] - TICK}


SETUPS = {"hod_breakout": hod_breakout, "orb5": orb5, "bull_flag": bull_flag,
          "vwap_reclaim": vwap_reclaim, "hammer_vwap": hammer_vwap, "red_to_green": red_to_green}
