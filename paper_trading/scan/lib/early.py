"""Early-mover detection (port of UFGenius early_movers.evaluate_early + signals/precursor),
re-tuned for 5-minute bars. Advisory: says 'look now', never orders."""
from __future__ import annotations
from dataclasses import dataclass, asdict
from typing import Optional
import pandas as pd
from .features import true_range, vwap


@dataclass
class EarlyParams:
    min_change_pct: float = 1.0      # must already be moving a little...
    max_change_pct: float = 15.0     # ...but not extended (pennies move more than UFGenius' 8% large-cap default)
    accel_bars: int = 2              # last 10 min
    base_bars: int = 6               # vs prior 30 min
    min_rvol_accel: float = 2.0
    press_pct: float = 1.0           # within 1% of a reference level
    or_bars: int = 6                 # 30-min opening range on 5m
    coil_bars: int = 4
    coil_base_bars: int = 8
    max_compression: float = 0.70
    min_price: float = 0.50
    max_price: float = 10.0
    require_coil_and_rising_vwap: bool = False  # 60d walk-forward strict mode: requires 3-bar coil + rising VWAP & EMA9>=VWAP


def detect_coil(session: pd.DataFrame, p: EarlyParams = EarlyParams()) -> Optional[dict]:
    """Volatility-contraction measurement over the bars BEFORE the last one."""
    c, b = p.coil_bars, p.coil_base_bars
    if len(session) < c + b + 1:
        return None
    tr = true_range(session)
    coil = tr.iloc[-(c + 1):-1].mean()
    base = tr.iloc[-(c + 1 + b):-(c + 1)].mean()
    if not base or base <= 0:
        return None
    vol = session["Volume"]
    cv, bv = vol.iloc[-(c + 1):-1].mean(), vol.iloc[-(c + 1 + b):-(c + 1)].mean()
    hi = session["High"].iloc[-(c + 1):-1].max()
    lo = session["Low"].iloc[-(c + 1):-1].min()
    return {"compression": round(float(coil / base), 3),
            "volume_dryup": round(float(cv / bv), 3) if bv > 0 else None,
            "coil_high": float(hi), "coil_low": float(lo),
            "broke_coil": bool(session["Close"].iloc[-1] > hi)}


def coil_present(session: pd.DataFrame, p: EarlyParams = EarlyParams()) -> bool:
    m = detect_coil(session, p)
    return bool(m and m["compression"] <= p.max_compression)


def evaluate_early(session: pd.DataFrame, prev_close: float, *, prev_high: Optional[float] = None,
                   pm_high: Optional[float] = None, p: EarlyParams = EarlyParams()) -> dict:
    """Pure rule. `session` = today's RTH bars (normalised). Returns verdict dict with fire/reasons."""
    out = {"fire": False, "reasons": [], "params": asdict(p)}
    if session is None or session.empty or not prev_close:
        out["reasons"].append("no bars / no prev close")
        return out
    last = float(session["Close"].iloc[-1])
    chg = (last / prev_close - 1) * 100
    out.update(last=last, change_pct=round(chg, 2))
    if not (p.min_price <= last <= p.max_price):
        out["reasons"].append(f"price {last:.2f} outside {p.min_price}-{p.max_price}")
    if chg > p.max_change_pct:
        out["reasons"].append(f"extended: +{chg:.1f}% > {p.max_change_pct}%")
    if chg < p.min_change_pct:
        out["reasons"].append(f"not moving: {chg:+.1f}% < {p.min_change_pct}%")
    a, b = p.accel_bars, p.base_bars
    vol = session["Volume"]
    if len(session) >= a + 2:
        base_slice = vol.iloc[max(0, len(vol) - a - b):-a]
        base = float(base_slice.mean()) if len(base_slice) else 0.0
        accel = float(vol.iloc[-a:].mean() / base) if base > 0 else 0.0
    else:
        accel = 0.0
    out["rvol_accel"] = round(accel, 2)
    if accel < p.min_rvol_accel:
        out["reasons"].append(f"volume accel {accel:.2f} < {p.min_rvol_accel}")
    levels = {"hod": float(session["High"].iloc[:-1].max()) if len(session) > 1 else None}
    if len(session) > p.or_bars:
        levels["orh"] = float(session["High"].iloc[:p.or_bars].max())
    if pm_high:
        levels["pmh"] = float(pm_high)
    if prev_high:
        levels["pdh"] = float(prev_high)
    tol = p.press_pct / 100
    pressing = sorted(k for k, v in levels.items() if v and last >= v * (1 - tol))
    coiled = coil_present(session, p)
    out.update(levels={k: v for k, v in levels.items() if v}, pressing=pressing, coiled=coiled,
               vwap=vwap(session))
    if out["vwap"] and last < out["vwap"]:
        out["reasons"].append("below VWAP")
    if not (pressing or coiled):
        out["reasons"].append("not pressing a level and not coiled")
    if p.require_coil_and_rising_vwap:
        if not coiled:
            out["reasons"].append("no tight volatility contraction coil before breakout")
        if len(session) >= 6:
            vw_prev = vwap(session.iloc[:-5])
            ema9_last = float(session["Close"].ewm(span=9, adjust=False).mean().iloc[-1])
            if out["vwap"] and vw_prev and out["vwap"] <= vw_prev:
                out["reasons"].append("VWAP not rising")
            if out["vwap"] and ema9_last < out["vwap"]:
                out["reasons"].append("EMA9 below VWAP")
    out["fire"] = not out["reasons"]
    out["score"] = early_score(out)
    return out


def early_score(v: dict) -> float:
    s = min(60.0, float(v.get("rvol_accel") or 0) * 12.0)
    s += 10.0 * len(v.get("pressing") or []) + (10.0 if v.get("coiled") else 0.0)
    return round(min(100.0, s), 1)
