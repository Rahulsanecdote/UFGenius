"""Intraday features (port of UFGenius src/technical/intraday_features.py) on normalised bars."""
from __future__ import annotations
from typing import Optional
import numpy as np
import pandas as pd
from .bars import last_session


def vwap(session: pd.DataFrame) -> Optional[float]:
    if session.empty:
        return None
    tp = (session["High"] + session["Low"] + session["Close"]) / 3.0
    v = session["Volume"]
    return float((tp * v).sum() / v.sum()) if v.sum() > 0 else None


def vwap_series(session: pd.DataFrame) -> pd.Series:
    tp = (session["High"] + session["Low"] + session["Close"]) / 3.0
    cv = session["Volume"].cumsum().replace(0, np.nan)
    return (tp * session["Volume"]).cumsum() / cv


def opening_range(session: pd.DataFrame, minutes: int = 30, bar_minutes: int = 5) -> Optional[dict]:
    n = max(1, minutes // bar_minutes)
    if len(session) < n:
        return None
    o = session.iloc[:n]
    return {"high": float(o["High"].max()), "low": float(o["Low"].min()), "complete": len(session) > n}


def relative_volume(session: pd.DataFrame, avg_daily_volume: Optional[float], bars_per_day: int = 78) -> Optional[float]:
    """Cumulative session volume vs the pro-rated average daily volume."""
    if session.empty or not avg_daily_volume or avg_daily_volume <= 0:
        return None
    frac = min(1.0, len(session) / bars_per_day)
    return float(session["Volume"].sum() / (avg_daily_volume * frac))


def true_range(df: pd.DataFrame) -> pd.Series:
    pc = df["Close"].shift(1)
    return pd.concat([df["High"] - df["Low"], (df["High"] - pc).abs(), (df["Low"] - pc).abs()], axis=1).max(axis=1)


def atr(df: pd.DataFrame, period: int = 14) -> Optional[float]:
    if len(df) < 2:
        return None
    tr = true_range(df).iloc[1:]
    return float(tr.tail(period).mean()) if len(tr) else None


def ema(series: pd.Series, span: int = 9) -> pd.Series:
    return series.ewm(span=span, adjust=False).mean()


def spread_est(price: float) -> float:
    """Estimated full bid-ask spread in dollars (fallback when no live quote)."""
    px = max(float(price), 0.01)
    return max(0.01, px * (0.0015 if px >= 4.25 else 0.004))
