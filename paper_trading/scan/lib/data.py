"""Market data helpers: Alpaca Stock Market Data API v2 (primary when keys present) + yfinance fallback."""
from __future__ import annotations
import os
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Tuple
import pandas as pd
import requests
from .bars import normalize, rth

ALPACA_DATA_URL = "https://data.alpaca.markets/v2/stocks"

_INTERVAL_MAP = {
    "1m": "1Min", "1min": "1Min",
    "5m": "5Min", "5min": "5Min",
    "15m": "15Min", "15min": "15Min",
    "30m": "30Min", "30min": "30Min",
    "1h": "1Hour", "60m": "1Hour",
    "1d": "1Day", "1day": "1Day",
}


def _load_env_fallback() -> None:
    if os.environ.get("ALPACA_API_KEY") or os.environ.get("PAPER_API_KEY") or os.environ.get("APCA_API_KEY_ID"):
        return
    for env_path in (Path("/workspace/scan/.env"), Path("/workspace/crypto_bot/.env")):
        if env_path.exists():
            try:
                for line in env_path.read_text().splitlines():
                    line = line.strip()
                    if not line or line.startswith("#") or "=" not in line:
                        continue
                    k, v = line.split("=", 1)
                    os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))
            except Exception:
                pass


def alpaca_headers() -> Optional[Dict[str, str]]:
    """Return Alpaca API headers if keys are configured in environment, else None."""
    _load_env_fallback()
    key = (
        os.environ.get("ALPACA_API_KEY")
        or os.environ.get("PAPER_API_KEY")
        or os.environ.get("APCA_API_KEY_ID")
        or ""
    ).strip()
    secret = (
        os.environ.get("ALPACA_SECRET_KEY")
        or os.environ.get("PAPER_API_SECRET")
        or os.environ.get("APCA_API_SECRET_KEY")
        or ""
    ).strip()
    if not key or not secret:
        return None
    return {"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": secret}


def _period_to_days(period: str) -> int:
    m = re.match(r"^(\d+)\s*([dDwWmMyY])$", str(period or "5d").strip())
    if not m:
        return 7
    n, unit = int(m.group(1)), m.group(2).lower()
    if unit == "d":
        # Add weekend buffer so 5d of trading days covers ~8 calendar days
        return max(n + max(3, (n // 5) * 3), 2)
    if unit == "w":
        return n * 7 + 3
    if unit == "m":
        return n * 31 + 5
    if unit == "y":
        return n * 366
    return 7


def _fetch_alpaca_feed(
    sym: str, tf: str, start_iso: str, end_iso: Optional[str], feed: str, headers: Dict[str, str], timeout: int = 12
) -> list[dict]:
    params: Dict[str, Any] = {
        "symbols": sym,
        "timeframe": tf,
        "start": start_iso,
        "limit": 10000,
        "adjustment": "raw",
        "feed": feed,
    }
    if end_iso:
        params["end"] = end_iso
    bars_raw: list[dict] = []
    token: Optional[str] = None
    while True:
        if token:
            params["page_token"] = token
        r = requests.get(f"{ALPACA_DATA_URL}/bars", headers=headers, params=params, timeout=timeout)
        r.raise_for_status()
        js = r.json()
        chunk = (js.get("bars") or {}).get(sym, [])
        if chunk:
            bars_raw.extend(chunk)
        token = js.get("next_page_token")
        if not token:
            break
    return bars_raw


def _raw_to_df(bars_raw: list[dict], prepost: bool = False) -> pd.DataFrame:
    if not bars_raw:
        return normalize(None)
    rows = [
        {
            "time": b.get("t"),
            "Open": b.get("o"),
            "High": b.get("h"),
            "Low": b.get("l"),
            "Close": b.get("c"),
            "Volume": b.get("v", 0),
        }
        for b in bars_raw
    ]
    df = normalize(pd.DataFrame(rows))
    if not prepost and not df.empty:
        df = rth(df)
    return df


def alpaca_bars(
    symbol: str,
    period: str = "5d",
    interval: str = "5m",
    prepost: bool = False,
    start: Optional[str] = None,
    end: Optional[str] = None,
    feed: str = "auto",
    timeout: int = 12,
) -> pd.DataFrame:
    """Fetch historical 1m/5m/15m/1d bars from Alpaca Stock Market Data v2 (`https://data.alpaca.markets/v2/stocks/bars`).
    When feed='auto', fetches consolidated SIP history and merges the latest 30m of real-time IEX bars."""
    headers = alpaca_headers()
    if not headers:
        return normalize(None)
    sym = symbol.strip().upper()
    tf = _INTERVAL_MAP.get(interval.strip().lower(), interval)
    now_utc = datetime.now(timezone.utc)
    if start:
        ts_start = pd.Timestamp(start)
        if ts_start.tzinfo is None:
            ts_start = ts_start.tz_localize("America/New_York")
        start_iso = ts_start.tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ")
    else:
        days = _period_to_days(period)
        start_iso = (now_utc - timedelta(days=days)).strftime("%Y-%m-%dT%H:%M:%SZ")

    end_iso: Optional[str] = None
    if end:
        ts_end = pd.Timestamp(end)
        if ts_end.tzinfo is None:
            ts_end = ts_end.tz_localize("America/New_York")
        end_iso = ts_end.tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ")

    if feed == "auto":
        bars_sip: list[dict] = []
        try:
            bars_sip = _fetch_alpaca_feed(sym, tf, start_iso, end_iso, "sip", headers, timeout=timeout)
        except Exception:
            bars_sip = []
        # Merge recent real-time IEX bars if querying up to present
        bars_iex: list[dict] = []
        if not end_iso:
            recent_start = (now_utc - timedelta(minutes=45)).strftime("%Y-%m-%dT%H:%M:%SZ")
            try:
                bars_iex = _fetch_alpaca_feed(sym, tf, recent_start if bars_sip else start_iso, None, "iex", headers, timeout=timeout)
            except Exception:
                bars_iex = []
        by_t = {b["t"]: b for b in bars_iex if "t" in b}
        for b in bars_sip:
            if "t" in b:
                by_t[b["t"]] = b  # prefer consolidated SIP where available
        combined = [by_t[k] for k in sorted(by_t.keys())]
        return _raw_to_df(combined, prepost=prepost)

    raw = _fetch_alpaca_feed(sym, tf, start_iso, end_iso, feed, headers, timeout=timeout)
    return _raw_to_df(raw, prepost=prepost)


def alpaca_snapshots(symbols: Iterable[str], feed: str = "iex", timeout: int = 10) -> Dict[str, Any]:
    """Fetch real-time snapshots (latestQuote, latestTrade, minuteBar, dailyBar, prevDailyBar) from Alpaca."""
    headers = alpaca_headers()
    if not headers:
        return {}
    syms = [str(s).strip().upper() for s in symbols if str(s).strip()]
    if not syms:
        return {}
    r = requests.get(
        f"{ALPACA_DATA_URL}/snapshots",
        headers=headers,
        params={"symbols": ",".join(syms), "feed": feed},
        timeout=timeout,
    )
    r.raise_for_status()
    data = r.json()
    return data.get("snapshots", data) if isinstance(data, dict) else {}


def alpaca_quote(symbol: str, feed: str = "iex", timeout: int = 8) -> Optional[Dict[str, Any]]:
    """Return real-time bid/ask quote & daily reference levels for `symbol` from Alpaca snapshots."""
    sym = symbol.strip().upper()
    try:
        snaps = alpaca_snapshots([sym], feed=feed, timeout=timeout)
    except Exception:
        return None
    snap = snaps.get(sym) if isinstance(snaps, dict) else None
    if not isinstance(snap, dict):
        return None
    q = snap.get("latestQuote") or {}
    t = snap.get("latestTrade") or {}
    db = snap.get("dailyBar") or {}
    pdb = snap.get("prevDailyBar") or {}
    bid = float(q.get("bp") or 0.0)
    ask = float(q.get("ap") or 0.0)
    last = float(t.get("p") or db.get("c") or 0.0)
    mid = 0.5 * (bid + ask) if (bid > 0 and ask > 0) else last
    spread = (ask - bid) if (bid > 0 and ask >= bid) else None
    spread_pct = round((spread / mid) * 100.0, 4) if (spread is not None and mid > 0) else None
    return {
        "symbol": sym,
        "bid": bid if bid > 0 else None,
        "ask": ask if ask > 0 else None,
        "bid_size": q.get("bs"),
        "ask_size": q.get("as"),
        "last": last if last > 0 else None,
        "spread": round(spread, 4) if spread is not None else None,
        "spread_pct": spread_pct,
        "prev_close": float(pdb["c"]) if pdb.get("c") else None,
        "prev_high": float(pdb["h"]) if pdb.get("h") else None,
        "daily_high": float(db["h"]) if db.get("h") else None,
        "daily_volume": int(db["v"]) if db.get("v") else None,
        "as_of": q.get("t") or t.get("t"),
        "source": f"alpaca_{feed}",
    }


def yf_bars(
    symbol: str,
    period: str = "5d",
    interval: str = "5m",
    prepost: bool = False,
    prefer_alpaca: bool = True,
) -> pd.DataFrame:
    """Fetch intraday bars using Alpaca Stock Market Data v2 first when keys are present, falling back to yfinance."""
    if prefer_alpaca and alpaca_headers():
        try:
            df_alp = alpaca_bars(symbol, period=period, interval=interval, prepost=prepost)
            if df_alp is not None and not df_alp.empty:
                return df_alp
        except Exception:
            pass
    import yfinance as yf
    df = yf.download(symbol, period=period, interval=interval, prepost=prepost, progress=False, auto_adjust=False)
    if df is None or df.empty:
        return normalize(None)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return normalize(df)


def prior_session(bars: pd.DataFrame) -> Tuple[Optional[float], Optional[float]]:
    """(prev_close, prev_high) from the latest prior RTH session in the bars, or (None, None)."""
    r = rth(bars)
    if r.empty:
        return None, None
    last = r.index[-1].date()
    prev = r[r.index.date < last]
    if prev.empty:
        return None, None
    d = prev.index[-1].date()
    p = prev[prev.index.date == d]
    return float(p["Close"].iloc[-1]), float(p["High"].max())
