"""Fetches REAL public 15-minute crypto bars and live bid/ask quotes from Alpaca's market-data API."""
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Iterable
import requests
from . import config


def _auth_headers() -> Dict[str, str]:
    import os
    k, sec = os.environ.get("ALPACA_API_KEY"), os.environ.get("ALPACA_SECRET_KEY")
    return {"APCA-API-KEY-ID": k, "APCA-API-SECRET-KEY": sec} if k and sec else {}


def _get_with_retry(url: str, params: Dict[str, Any], timeout: int = 20, attempts: int = 4):
    """GET with backoff on 429/5xx/network errors; authenticated when keys exist (higher rate limit)."""
    import time
    headers = _auth_headers()
    r = None
    for i in range(attempts):
        try:
            r = requests.get(url, params=params, headers=headers, timeout=timeout)
            if r.status_code == 401 and headers:
                headers = {}  # fall back to public access
                continue
            if r.status_code != 429 and r.status_code < 500:
                return r
            wait = float(r.headers.get("Retry-After") or 0) or (2 ** i) * 1.5
        except requests.RequestException:
            if i == attempts - 1:
                raise
            wait = (2 ** i) * 1.5
        time.sleep(min(wait, 15))
    return r


def fetch_bars(symbols: Iterable[str], timeframe: str = config.TIMEFRAME, lookback_hours: int = config.BAR_LOOKBACK_HOURS) -> Dict[str, Any]:
    start = (datetime.now(timezone.utc) - timedelta(hours=lookback_hours)).strftime("%Y-%m-%dT%H:%M:%SZ")
    params = {"symbols": ",".join(symbols), "timeframe": timeframe, "start": start, "limit": 10000}
    out, token = {}, None
    while True:
        if token:
            params["page_token"] = token
        r = _get_with_retry(config.DATA_URL, params=params, timeout=20)
        r.raise_for_status()
        js = r.json()
        for sym, bars in js.get("bars", {}).items():
            out.setdefault(sym, []).extend(bars)
        token = js.get("next_page_token")
        if not token:
            return out  # {symbol: [{"t","o","h","l","c","v"},...]}


def fetch_quotes(symbols: Iterable[str]) -> Dict[str, Dict[str, float]]:
    """Fetch real-time bid/ask crypto quotes from Alpaca `/v1beta3/crypto/us/latest/quotes`.
    Returns `{symbol: {"bid": float, "ask": float, "mid": float, "spread": float, "spread_pct": float}}`.
    """
    sym_list = list(symbols)
    if not sym_list:
        return {}
    url = f"{config.ALPACA_DATA_URL}/v1beta3/crypto/us/latest/quotes"
    headers = {}
    if config.ALPACA_KEY and config.ALPACA_SECRET:
        headers = {
            "APCA-API-KEY-ID": config.ALPACA_KEY,
            "APCA-API-SECRET-KEY": config.ALPACA_SECRET,
        }
    try:
        r = requests.get(url, headers=headers, params={"symbols": ",".join(sym_list)}, timeout=10)
        r.raise_for_status()
        raw = (r.json() or {}).get("quotes", {}) or {}
    except Exception:
        return {}
    out: Dict[str, Dict[str, float]] = {}
    for sym, q in raw.items():
        if not isinstance(q, dict):
            continue
        bp = float(q.get("bp") or 0.0)
        ap = float(q.get("ap") or 0.0)
        if bp > 0 and ap >= bp:
            mid = 0.5 * (bp + ap)
            sprd = ap - bp
            out[sym] = {
                "bid": bp,
                "ask": ap,
                "mid": mid,
                "spread": sprd,
                "spread_pct": (sprd / mid * 100.0) if mid > 0 else 0.0,
            }
        elif bp > 0 or ap > 0:
            px = ap if ap > 0 else bp
            out[sym] = {
                "bid": bp if bp > 0 else px,
                "ask": ap if ap > 0 else px,
                "mid": px,
                "spread": 0.0,
                "spread_pct": 0.0,
            }
    return out


def validate_quote_vs_bar(
    quote: Dict[str, float] | None,
    bar_close: float,
    max_deviation_pct: float = 0.08,
    max_spread_pct: float = 5.0,
) -> Dict[str, float]:
    """Sanity-check live quote against latest 15m bar close.
    If quote is missing, non-positive, wide-spread (>5%), or deviates >8% from bar_close
    (e.g. a stale/placeholder $1.00 print), fall back cleanly to bar_close with 6-decimal precision.
    """
    bc = round(float(bar_close), 6)
    if not quote or bc <= 0:
        return {"bid": bc, "ask": bc, "mid": bc, "spread": 0.0, "spread_pct": 0.0, "source": "bar_close"}
    bp = float(quote.get("bid") or 0.0)
    ap = float(quote.get("ask") or 0.0)
    mid = float(quote.get("mid") or 0.0)
    sprd_pct = float(quote.get("spread_pct") or 0.0)
    if bp <= 0 or ap <= 0 or mid <= 0 or ap < bp or sprd_pct > max_spread_pct:
        return {"bid": bc, "ask": bc, "mid": bc, "spread": 0.0, "spread_pct": 0.0, "source": "bar_fallback"}
    if abs(mid - bc) / bc > max_deviation_pct:
        return {"bid": bc, "ask": bc, "mid": bc, "spread": 0.0, "spread_pct": 0.0, "source": "bar_sanity_override"}
    return {
        "bid": round(bp, 6),
        "ask": round(ap, 6),
        "mid": round(mid, 6),
        "spread": round(ap - bp, 6),
        "spread_pct": round(sprd_pct, 4),
        "source": "live_quote",
    }


def format_crypto_price(px: float) -> str:
    """Format sub-$10 coins (e.g., DOT/USD at $1.0031, XRP, ADA, DOGE) with 4 decimals so $1.0031 never rounds to $1.00."""
    val = float(px)
    return f"${val:.4f}" if val < 10.0 else f"${val:,.2f}"
