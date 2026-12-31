"""Alpaca live screener (top movers & most actives) + batch snapshot helpers."""
from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional
from zoneinfo import ZoneInfo
import requests

from .data import alpaca_bars, alpaca_headers, alpaca_quote, alpaca_snapshots, yf_bars

ALPACA_SCREENER_URL = "https://data.alpaca.markets/v1beta1/screener/stocks"
ALPACA_ASSETS_URL = "https://paper-api.alpaca.markets/v2/assets"
ET = ZoneInfo("America/New_York")

_ASSETS_CACHE: Optional[Dict[str, Dict[str, Any]]] = None


def _get_us_equity_assets(headers: Dict[str, str], timeout: int = 10) -> Dict[str, Dict[str, Any]]:
    """Fetch and cache active US equity asset metadata (name, exchange, tradable) from Alpaca."""
    global _ASSETS_CACHE
    if _ASSETS_CACHE is not None:
        return _ASSETS_CACHE
    try:
        r = requests.get(
            ALPACA_ASSETS_URL,
            headers=headers,
            params={"status": "active", "asset_class": "us_equity"},
            timeout=timeout,
        )
        if r.status_code == 200:
            items = r.json() or []
            _ASSETS_CACHE = {str(x.get("symbol", "")).upper(): x for x in items if x.get("symbol")}
            return _ASSETS_CACHE
    except Exception:
        pass
    return {}


def is_common_stock(symbol: str, name: Optional[str] = None, exchange: Optional[str] = None) -> bool:
    """Return True if symbol/name looks like a liquid US common stock (excluding warrants, rights, units, ETFs/ETNs)."""
    sym = str(symbol or "").strip().upper()
    if not sym or "." in sym or "^" in sym or "-" in sym or "/" in sym:
        return False
    # 5-letter Nasdaq symbols ending in W (warrants), R (rights), U (units), Z
    if len(sym) == 5 and sym[-1] in ("W", "R", "U", "Z"):
        return False
    exch = str(exchange or "").upper()
    if exch in ("ARCA", "BATS", "OTC"):
        return False
    nm = str(name or "").upper()
    if nm:
        bad_tokens = (
            "WARRANT",
            "WARRANTS",
            " RIGHT",
            " RIGHTS",
            " UNIT",
            " UNITS",
            " ETF",
            " ETN",
            "ETNS",
            "PROSHARES",
            "DIREXION",
            "GRANITESHARES",
            "ISHARES",
            "LEVERAGE SHARES",
            "MICROSECTORS",
            "ULTRASHORT",
            "ULTRAPRO",
            "TRUST",
            "PREFERRED",
            "DEPOSITARY",
        )
        for tok in bad_tokens:
            if tok in nm:
                return False
    return True


def fetch_alpaca_movers(top: int = 50, timeout: int = 10) -> List[Dict[str, Any]]:
    """Query Alpaca's live screener endpoints (`movers` top gainers + `most-actives`)
    and combine with a batch snapshot (`/v2/stocks/snapshots`) for real-time price,
    daily volume, bid/ask spread, and day % change."""
    headers = alpaca_headers()
    if not headers:
        return []

    top_n = max(1, min(int(top), 50))
    by_sym: Dict[str, Dict[str, Any]] = {}

    # 1. Top Gainers (`movers`)
    try:
        r_mov = requests.get(
            f"{ALPACA_SCREENER_URL}/movers",
            headers=headers,
            params={"top": top_n},
            timeout=timeout,
        )
        r_mov.raise_for_status()
        mov_js = r_mov.json() or {}
        for g in mov_js.get("gainers") or []:
            sym = str(g.get("symbol") or "").strip().upper()
            if not sym:
                continue
            rec = by_sym.setdefault(
                sym,
                {
                    "symbol": sym,
                    "screener_price": g.get("price"),
                    "screener_change_pct": g.get("percent_change"),
                    "screener_change": g.get("change"),
                    "screener_volume": None,
                    "trade_count": None,
                    "sources": [],
                },
            )
            if "alpaca_gainers" not in rec["sources"]:
                rec["sources"].append("alpaca_gainers")
    except Exception:
        pass

    # 2. Most Actives (`most-actives`)
    try:
        r_act = requests.get(
            f"{ALPACA_SCREENER_URL}/most-actives",
            headers=headers,
            params={"top": top_n},
            timeout=timeout,
        )
        r_act.raise_for_status()
        act_js = r_act.json() or {}
        for a in act_js.get("most_actives") or []:
            sym = str(a.get("symbol") or "").strip().upper()
            if not sym:
                continue
            rec = by_sym.setdefault(
                sym,
                {
                    "symbol": sym,
                    "screener_price": None,
                    "screener_change_pct": None,
                    "screener_change": None,
                    "screener_volume": a.get("volume"),
                    "trade_count": a.get("trade_count"),
                    "sources": [],
                },
            )
            rec["screener_volume"] = a.get("volume") or rec.get("screener_volume")
            rec["trade_count"] = a.get("trade_count") or rec.get("trade_count")
            if "alpaca_most_actives" not in rec["sources"]:
                rec["sources"].append("alpaca_most_actives")
    except Exception:
        pass

    if not by_sym:
        return []

    # 3. Enrich with asset metadata & batch snapshot
    assets = _get_us_equity_assets(headers, timeout=timeout)
    all_syms = list(by_sym.keys())
    snaps: Dict[str, Any] = {}
    for idx in range(0, len(all_syms), 100):
        chunk = all_syms[idx : idx + 100]
        try:
            part = alpaca_snapshots(chunk, feed="iex", timeout=timeout)
            if isinstance(part, dict):
                snaps.update(part)
        except Exception:
            pass

    today_str = datetime.now(ET).strftime("%Y-%m-%d")
    results: List[Dict[str, Any]] = []
    for sym, base in by_sym.items():
        snap = snaps.get(sym) if isinstance(snaps.get(sym), dict) else {}
        q = snap.get("latestQuote") or {}
        t = snap.get("latestTrade") or {}
        mb = snap.get("minuteBar") or {}
        db = snap.get("dailyBar") or {}
        pdb = snap.get("prevDailyBar") or {}

        bid = float(q.get("bp") or 0.0)
        ask = float(q.get("ap") or 0.0)
        last_trade = float(t.get("p") or mb.get("c") or db.get("c") or base.get("screener_price") or 0.0)
        if last_trade <= 0 and bid > 0 and ask > 0:
            last_trade = 0.5 * (bid + ask)
        if last_trade <= 0:
            continue

        db_date = str(db.get("t") or "")[:10]
        pdb_date = str(pdb.get("t") or "")[:10]
        # Before today's regular open, dailyBar is yesterday's session unless db_date == today_str
        prev_close = 0.0
        if db_date == today_str and pdb.get("c"):
            prev_close = float(pdb["c"])
        elif db_date and db_date < today_str and db.get("c") and db_date >= "2026-10-20":
            # In pre-market, if screener_change is available, prefer screener_price - screener_change if screener was from yesterday,
            # or use yesterday's dailyBar close for premarket gap calculation
            if base.get("screener_price") and base.get("screener_change") is not None:
                try:
                    pc_scr = float(base["screener_price"]) - float(base["screener_change"])
                    if pc_scr > 0:
                        prev_close = pc_scr
                except Exception:
                    pass
            if prev_close <= 0:
                prev_close = float(db["c"])
        elif base.get("screener_price") and base.get("screener_change") is not None:
            try:
                pc_est = float(base["screener_price"]) - float(base["screener_change"])
                if pc_est > 0:
                    prev_close = pc_est
            except Exception:
                pass
        elif pdb.get("c") and pdb_date >= "2026-10-20":
            prev_close = float(pdb["c"])

        if prev_close > 0:
            change_pct = round((last_trade / prev_close - 1.0) * 100.0, 2)
        elif base.get("screener_change_pct") is not None:
            change_pct = round(float(base["screener_change_pct"]), 2)
        else:
            change_pct = 0.0

        vol_candidates = [
            int(db.get("v") or 0),
            int(base.get("screener_volume") or 0),
            int(mb.get("v") or 0),
        ]
        volume = max(vol_candidates)

        spread: Optional[float] = None
        spread_pct: Optional[float] = None
        if bid > 0 and ask >= bid:
            spread = round(ask - bid, 4)
            mid = 0.5 * (bid + ask)
            if mid > 0:
                spread_pct = round((ask - bid) / mid * 100.0, 4)

        asset_meta = assets.get(sym) or {}
        exchange = asset_meta.get("exchange")
        name = asset_meta.get("name")
        common_flag = is_common_stock(sym, name=name, exchange=exchange)

        results.append(
            {
                "symbol": sym,
                "price": round(last_trade, 4),
                "change_pct": change_pct,
                "volume": int(volume),
                "prev_close": round(prev_close, 4) if prev_close > 0 else None,
                "bid": round(bid, 4) if bid > 0 else None,
                "ask": round(ask, 4) if ask > 0 else None,
                "spread": spread,
                "spread_pct": spread_pct,
                "daily_high": round(float(db["h"]), 4) if db.get("h") else None,
                "daily_low": round(float(db["l"]), 4) if db.get("l") else None,
                "trade_count": base.get("trade_count"),
                "exchange": exchange,
                "name": name,
                "is_common_stock": common_flag,
                "under_10": bool(last_trade <= 10.0),
                "quote_time": t.get("t") or q.get("t") or db.get("t"),
                "sources": list(base.get("sources") or []),
            }
        )

    results.sort(key=lambda r: (-float(r.get("change_pct") or 0.0), -int(r.get("volume") or 0)))
    return results


__all__ = [
    "fetch_alpaca_movers",
    "is_common_stock",
    "alpaca_bars",
    "alpaca_headers",
    "alpaca_quote",
    "alpaca_snapshots",
    "yf_bars",
]
