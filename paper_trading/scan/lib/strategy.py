"""The auto-trader's entry/exit rules as code (shared by lib.check and lib.backtest).
Entry: first breakout of session HOD on a volume surge, closing above VWAP in the upper half of its bar.
Stop: 1 tick under the breakout bar low. Mgmt: BE at +1R, sell half at +2R, then trail under prior bar lows,
exit on a close below 9 EMA once BE is armed. Flat by 15:55 ET."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Optional
import pandas as pd
from .features import vwap_series, ema


@dataclass
class StratParams:
    min_bars: int = 3            # need >=15 min of session before a breakout counts
    vol_mult: float = 2.0        # breakout bar volume vs mean of prior vol_base bars
    vol_base: int = 6
    min_close_pos: float = 0.5   # close in upper half of bar
    tick: float = 0.01
    max_risk_pct: float = 8.0    # skip if stop is >8% away
    be_r: float = 1.0
    half_r: float = 2.0
    first_only: bool = True      # only the first qualifying breakout per day
    last_entry: str = "15:00"
    flat_at: str = "15:55"


def breakout_at(session: pd.DataFrame, i: int, p: StratParams = StratParams(), vw: Optional[pd.Series] = None) -> Optional[dict]:
    """Does completed bar i qualify as a breakout? Returns plan (entry ref = bar close) or None."""
    if i < p.min_bars:
        return None
    bar = session.iloc[i]
    prior = session.iloc[:i]
    hod = float(prior["High"].max())
    if bar["Close"] <= hod:
        return None
    base = prior["Volume"].iloc[-p.vol_base:].mean()
    if not base or bar["Volume"] < p.vol_mult * base:
        return None
    rng = bar["High"] - bar["Low"]
    if rng <= 0 or (bar["Close"] - bar["Low"]) / rng < p.min_close_pos:
        return None
    vw = vw if vw is not None else vwap_series(session)
    if bar["Close"] < vw.iloc[i]:
        return None
    if session.index[i].strftime("%H:%M") > p.last_entry:
        return None
    entry = float(bar["Close"])
    stop = round(float(bar["Low"]) - p.tick, 4)
    risk = entry - stop
    if risk <= 0 or risk / entry * 100 > p.max_risk_pct:
        return None
    return {"time": session.index[i], "hod_broken": hod, "entry": entry, "stop": stop, "risk": risk,
            "be": entry + p.be_r * risk, "target_half": entry + p.half_r * risk,
            "vol_surge": round(float(bar["Volume"] / base), 2)}


def manage(position: dict, bar: pd.Series, prev_bar: pd.Series, ema9: float, p: StratParams = StratParams()) -> dict:
    """Pure position-management step for a completed bar. Returns actions list and updated position."""
    pos = dict(position)
    acts = []
    if bar["High"] >= pos["entry"] + p.be_r * pos["risk"] and not pos.get("be_armed"):
        pos["be_armed"] = True
        pos["stop"] = max(pos["stop"], pos["entry"])
        acts.append("raise stop to breakeven")
    if not pos.get("half_sold") and bar["High"] >= pos["entry"] + p.half_r * pos["risk"]:
        acts.append("sell half at +2R")
        pos["half_sold"] = True
    if pos.get("half_sold"):
        trail = float(prev_bar["Low"]) - p.tick
        if trail > pos["stop"]:
            pos["stop"] = trail
            acts.append(f"trail stop to {trail:.4f}")
    if pos.get("be_armed") and bar["Close"] < ema9:
        acts.append("exit: close below 9 EMA")
    return {"position": pos, "actions": acts}
