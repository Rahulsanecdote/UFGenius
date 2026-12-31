"""Grade alerts/ideas by what price did next (adapted from UFGenius observability/alert_outcomes.py)."""
from __future__ import annotations
from typing import Optional
import pandas as pd


def grade(bars: pd.DataFrame, alert_time, price: float, stop: Optional[float] = None,
          horizons=(30, 60, 120)) -> dict:
    """bars: normalised, ET-indexed. alert_time tz-aware or naive ET."""
    t = pd.Timestamp(alert_time)
    if t.tzinfo is None:
        t = t.tz_localize(bars.index.tz)
    after = bars[(bars.index > t) & (bars.index.date == t.date())]
    out = {"alert_time": str(t), "price": price, "bars_after": len(after)}
    if after.empty or not price:
        out["status"] = "no data after alert"
        return out
    for h in horizons:
        w = after[after.index <= t + pd.Timedelta(minutes=h)]
        if len(w):
            out[f"ret_{h}m_pct"] = round((w["Close"].iloc[-1] / price - 1) * 100, 2)
    out["mfe_pct"] = round((after["High"].max() / price - 1) * 100, 2)
    out["mae_pct"] = round((after["Low"].min() / price - 1) * 100, 2)
    if stop and stop < price:
        r = price - stop
        hit1 = after.index[after["High"] >= price + r]
        hits = after.index[after["Low"] <= stop]
        first1 = hit1[0] if len(hit1) else None
        firsts = hits[0] if len(hits) else None
        out["hit_1r_first"] = bool(first1 is not None and (firsts is None or first1 < firsts))
        out["stopped_first"] = bool(firsts is not None and (first1 is None or firsts <= first1))
        out["mfe_r"] = round((after["High"].max() - price) / r, 2)
    out["status"] = "graded"
    return out
