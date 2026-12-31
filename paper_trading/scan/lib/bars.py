"""Bar normalisation. Any frame with open/high/low/close/volume (any case) and either a
DatetimeIndex or a time/timestamp/begins_at column -> ET-indexed Open/High/Low/Close/Volume."""
from __future__ import annotations
from datetime import time as dtime
from zoneinfo import ZoneInfo
import pandas as pd

ET = ZoneInfo("America/New_York")
RTH_OPEN, RTH_CLOSE = dtime(9, 30), dtime(16, 0)
COLS = ["Open", "High", "Low", "Close", "Volume"]


def normalize(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or len(df) == 0:
        return pd.DataFrame(columns=COLS)
    d = df.copy()
    ren = {c: c.strip().lower() for c in d.columns}
    d = d.rename(columns=ren)
    alias = {"o": "open", "h": "high", "l": "low", "c": "close", "v": "volume",
             "open_price": "open", "high_price": "high", "low_price": "low", "close_price": "close"}
    d = d.rename(columns={k: v for k, v in alias.items() if k in d.columns})
    if not isinstance(d.index, pd.DatetimeIndex):
        for tc in ("time", "timestamp", "datetime", "date", "begins_at", "t"):
            if tc in d.columns:
                d.index = pd.to_datetime(d[tc], utc=False)
                break
        else:
            raise ValueError("bars need a DatetimeIndex or a time column")
    idx = pd.DatetimeIndex(d.index)
    idx = idx.tz_localize(ET) if idx.tz is None else idx.tz_convert(ET)
    d.index = idx
    missing = [c for c in ("open", "high", "low", "close", "volume") if c not in d.columns]
    if missing:
        raise ValueError(f"bars missing columns: {missing}")
    out = d[["open", "high", "low", "close", "volume"]].astype(float)
    out.columns = COLS
    return out.sort_index()[~out.index.duplicated(keep="last")].dropna(subset=["Close"])


def rth(df: pd.DataFrame) -> pd.DataFrame:
    t = df.index.time
    return df[(t >= RTH_OPEN) & (t < RTH_CLOSE)]


def last_session(df: pd.DataFrame, regular_only: bool = True) -> pd.DataFrame:
    """Bars of the most recent session date (RTH only by default)."""
    if df.empty:
        return df
    day = df.index[-1].date()
    s = df[df.index.date == day]
    return rth(s) if regular_only else s


def premarket_high(df: pd.DataFrame):
    if df.empty:
        return None
    day = df.index[-1].date()
    s = df[(df.index.date == day) & (df.index.time < RTH_OPEN)]
    return float(s["High"].max()) if len(s) else None
