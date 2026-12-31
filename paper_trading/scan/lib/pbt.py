"""Fast generic replay for lib.patterns setups, same cost model as lib.backtest.Costs.
Exit modes: 'managed' (BE at +1R, half at +2R, trail prior-bar low, 9EMA close exit once BE) or
'eod' (fixed stop, else exit at close of session — the ORB paper's exit). First trade per day per symbol.
Stop-and-target in same bar -> stop first. Flat by 15:55."""
from __future__ import annotations
import numpy as np
import pandas as pd
from .backtest import Costs
from .bars import rth


def session_arrays(sess: pd.DataFrame) -> dict:
    o, h, l, c, v = (sess[k].to_numpy(float) for k in ["Open", "High", "Low", "Close", "Volume"])
    tp = (h + l + c) / 3
    cv = np.cumsum(v)
    vw = np.where(cv > 0, np.cumsum(tp * v) / np.where(cv > 0, cv, 1), c)
    e = pd.Series(c).ewm(span=9, adjust=False).mean().to_numpy()
    mins = np.array([t.hour * 60 + t.minute for t in sess.index])
    return dict(o=o, h=h, l=l, c=c, v=v, vwap=vw, ema9=e, cumv=cv, mins=mins)


def daily_context(r: pd.DataFrame) -> pd.DataFrame:
    g = r.groupby(r.index.date)
    d = pd.DataFrame({"o": g.Open.first(), "h": g.High.max(), "l": g.Low.min(), "c": g.Close.last(), "v": g.Volume.sum()})
    pc = d.c.shift(1)
    tr = pd.concat([d.h - d.l, (d.h - pc).abs(), (d.l - pc).abs()], axis=1).max(axis=1)
    d["prev_close"], d["prev_high"] = pc, d.h.shift(1)
    d["atr_d"] = tr.rolling(14, min_periods=5).mean().shift(1)
    d["adv"] = d.v.rolling(10, min_periods=3).mean().shift(1)
    return d


def sim_session(d, ctx, fn, c=Costs(), mode="managed", first_mins=None, min_rvol=None, min_gap=None,
                min_stop_pct=None, bar_min=5, price_lo=0.5, price_hi=10.0, last_entry=15 * 60):
    n = len(d["c"])
    pc = ctx["prev_close"]
    gap = (d["o"][0] / pc - 1) * 100 if pc else 0
    if min_gap is not None and gap < min_gap:
        return None
    for i in range(n - 1):
        if d["mins"][i] >= last_entry:
            break
        if first_mins is not None and d["mins"][i] >= 9 * 60 + 30 + first_mins:
            break
        sig = fn(d, i, ctx)
        if not sig:
            continue
        j = i + 1
        if sig["type"] == "stop":
            lvl = sig["level"]
            w = sig.get("window", 1)
            hit = [k for k in range(j, min(n, j + w)) if d["h"][k] >= lvl and d["mins"][k] < last_entry]
            if not hit:
                if w > 1:
                    return None
                continue                     # trigger not hit next bar -> setup expires
            j = hit[0]
            if d["l"][j:j+1].size and sig["stop"] >= lvl:
                return None
            fill = max(lvl, d["o"][j])
        else:
            fill = d["o"][j]
        if not (price_lo <= fill <= price_hi):
            return None
        rvol = None
        if ctx.get("adv"):
            rvol = d["cumv"][i] / (ctx["adv"] * (i + 1) / (390 / bar_min))
        if min_rvol is not None and (rvol is None or rvol < min_rvol):
            continue
        entry = fill + c.per_side(fill)
        stop = sig["stop"]
        if min_stop_pct is not None:
            stop = min(stop, entry * (1 - min_stop_pct / 100))
        risk = entry - stop
        if risk <= 0 or risk / entry > 0.25:
            continue
        rem, legs, be, half, st, why = 1.0, [], False, False, stop, None
        # entry bar itself: stop can be hit after fill (pessimistic)
        k = j
        while k < n:
            if d["l"][k] <= st:
                px = min(st, d["o"][k]) if k > j else st
                legs.append((rem, px - c.per_side(px))); why = "stop"; break
            if mode == "managed":
                tgt = entry + 2 * risk
                if not half and d["h"][k] >= tgt:
                    legs.append((0.5, tgt - c.per_side(tgt))); rem = 0.5; half = True
                if not be and d["h"][k] >= entry + risk:
                    be = True; st = max(st, entry)
            ema_exit = mode == "managed" and be and d["c"][k] < d["ema9"][k]
            if ema_exit or d["mins"][k] >= 15 * 60 + 55 or k == n - 1:
                px = d["c"][k]; legs.append((rem, px - c.per_side(px))); why = "ema9" if ema_exit else "eod"; break
            if mode == "managed" and half:
                st = max(st, d["l"][k] - 0.01)
            k += 1
        xa = sum(f * x for f, x in legs)
        return {"entry_min": int(d["mins"][j]), "entry": round(entry, 4), "stop": round(stop, 4), "risk": round(risk, 4),
                "risk_pct": round(risk / entry * 100, 2), "exit_avg": round(xa, 4), "exit_reason": why, "half_hit": half,
                "R": round((xa - entry) / risk, 3), "gap_pct": round(gap, 2), "rvol": round(rvol, 2) if rvol else None}
    return None


def run(frames: dict, fn, bar_min=5, **kw) -> pd.DataFrame:
    rows = []
    for sym, bars in frames.items():
        r = rth(bars)
        if r.empty:
            continue
        dc = daily_context(r)
        for day, sess in r.groupby(r.index.date):
            ctxrow = dc.loc[day]
            if pd.isna(ctxrow.prev_close):
                continue
            ctx = {"prev_close": float(ctxrow.prev_close), "prev_high": float(ctxrow.prev_high),
                   "atr_d": None if pd.isna(ctxrow.atr_d) else float(ctxrow.atr_d),
                   "adv": None if pd.isna(ctxrow.adv) else float(ctxrow.adv), "bar_min": bar_min}
            if len(sess) < 4:
                continue
            t = sim_session(session_arrays(sess), ctx, fn, bar_min=bar_min, **kw)
            if t:
                t["symbol"], t["date"] = sym, str(day)
                rows.append(t)
    return pd.DataFrame(rows)
