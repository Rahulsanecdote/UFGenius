#!/usr/bin/env python3
"""Live movers scanner combining Alpaca top-gainers/most-actives screener,
Yahoo Finance screeners, and premarket watchlist symbols.

Filters for liquid US common stocks (default price $0.50 to $25.00, with
`under_10: bool` for the $30 account) and writes the enriched list to:
  /workspace/scan/fallback_movers_latest.json
  /workspace/scan/fallback_movers_latest.csv
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional
from zoneinfo import ZoneInfo
import csv
import glob
import json
import sys

import yfinance as yf

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lib.alpaca_data import (
    alpaca_snapshots,
    fetch_alpaca_movers,
    is_common_stock,
)

YF_SCREENER_IDS = [
    "day_gainers",
    "small_cap_gainers",
    "aggressive_small_caps",
    "most_actives",
]

ET = ZoneInfo("America/New_York")


def _load_premarket_watchlist_symbols() -> Dict[str, Dict[str, Any]]:
    """Load symbols and metadata from the most recent /workspace/trading/premarket_watchlist_*.json."""
    out: Dict[str, Dict[str, Any]] = {}
    paths = sorted(glob.glob("/workspace/trading/premarket_watchlist_*.json"))
    if not paths:
        return out
    latest = paths[-1]
    try:
        data = json.loads(Path(latest).read_text())
    except Exception:
        return out

    def _add(sym: Any, meta: Optional[Dict[str, Any]] = None) -> None:
        s = str(sym or "").strip().upper()
        if not s or "." in s or "^" in s or "-" in s:
            return
        rec = out.setdefault(s, {"symbol": s, "sources": ["premarket_watchlist"]})
        if isinstance(meta, dict):
            if meta.get("price") and not rec.get("price"):
                rec["price"] = float(meta["price"])
            if meta.get("prev_close") and not rec.get("prev_close"):
                rec["prev_close"] = float(meta["prev_close"])
            if meta.get("gap_pct") is not None and rec.get("change_pct") is None:
                rec["change_pct"] = float(meta["gap_pct"])
            if meta.get("pm_vol") and not rec.get("volume"):
                rec["volume"] = int(meta["pm_vol"])
            if meta.get("prev_day_vol") and not rec.get("prev_day_vol"):
                rec["prev_day_vol"] = int(meta["prev_day_vol"])

    for key in ("tier1_prime_935_watch", "tier2_secondary_watch", "watchlist", "candidates"):
        val = data.get(key)
        if isinstance(val, list):
            for item in val:
                if isinstance(item, dict):
                    _add(item.get("symbol"), item)
                elif isinstance(item, str):
                    _add(item)
    return out


def fetch_movers(
    min_price: float = 0.50,
    max_price: float = 25.0,
    min_chg: float = 2.0,
    min_vol: int = 100_000,
    count: int = 150,
    alpaca_top: int = 50,
) -> List[Dict[str, Any]]:
    """Combine Alpaca screener movers + Yahoo Finance screeners + premarket watchlist,
    enrich with Alpaca batch snapshots, and filter for liquid US common stocks."""
    by_sym: Dict[str, Dict[str, Any]] = {}

    # 1. Live Alpaca Screener (top gainers + most actives + snapshots)
    try:
        alp_items = fetch_alpaca_movers(top=alpaca_top)
    except Exception as e:
        print(f"[warn] fetch_alpaca_movers failed: {e}", file=sys.stderr)
        alp_items = []

    for item in alp_items:
        sym = item["symbol"]
        if not item.get("is_common_stock", True):
            continue
        by_sym[sym] = {
            "symbol": sym,
            "price": float(item.get("price") or 0.0),
            "change_pct": float(item.get("change_pct") or 0.0),
            "volume": int(item.get("volume") or 0),
            "prev_close": item.get("prev_close"),
            "bid": item.get("bid"),
            "ask": item.get("ask"),
            "spread": item.get("spread"),
            "spread_pct": item.get("spread_pct"),
            "market_cap": None,
            "name": item.get("name"),
            "exchange": item.get("exchange"),
            "is_common_stock": bool(item.get("is_common_stock", True)),
            "under_10": bool(float(item.get("price") or 0.0) <= 10.0),
            "sources": list(item.get("sources") or ["alpaca_screener"]),
        }

    # 2. Yahoo Finance screeners
    yf_added: List[str] = []
    for sid in YF_SCREENER_IDS:
        try:
            res = yf.screen(sid, count=count)
            quotes = res.get("quotes", []) if isinstance(res, dict) else []
        except Exception as e:
            print(f"[warn] yf.screen({sid}) failed: {e}", file=sys.stderr)
            quotes = []
        for q in quotes:
            sym = str(q.get("symbol") or "").strip().upper()
            if not sym:
                continue
            qtype = str(q.get("quoteType") or "EQUITY").upper()
            if qtype != "EQUITY":
                continue
            name = q.get("longName") or q.get("shortName")
            exch = q.get("exchange")
            if not is_common_stock(sym, name=name, exchange=exch):
                continue
            price = q.get("regularMarketPrice") or q.get("postMarketPrice") or q.get("preMarketPrice")
            chg = q.get("regularMarketChangePercent")
            vol = q.get("regularMarketVolume") or q.get("averageDailyVolume3Month") or 0
            mcap = q.get("marketCap")
            prev_close = q.get("regularMarketPreviousClose")
            if price is None or chg is None:
                continue
            price_f = float(price)
            chg_f = float(chg)
            vol_i = int(vol or 0)

            if sym in by_sym:
                rec = by_sym[sym]
                if sid not in rec["sources"]:
                    rec["sources"].append(sid)
                if rec.get("market_cap") is None and mcap is not None:
                    rec["market_cap"] = mcap
                if not rec.get("name") and name:
                    rec["name"] = name
                if vol_i > int(rec.get("volume") or 0):
                    rec["volume"] = vol_i
                if abs(chg_f) > abs(float(rec.get("change_pct") or 0.0)):
                    rec["change_pct"] = round(chg_f, 2)
            else:
                by_sym[sym] = {
                    "symbol": sym,
                    "price": round(price_f, 4),
                    "change_pct": round(chg_f, 2),
                    "volume": vol_i,
                    "prev_close": round(float(prev_close), 4) if prev_close else None,
                    "bid": None,
                    "ask": None,
                    "spread": None,
                    "spread_pct": None,
                    "market_cap": mcap,
                    "name": name,
                    "exchange": exch,
                    "is_common_stock": True,
                    "under_10": bool(price_f <= 10.0),
                    "sources": [sid],
                }
                yf_added.append(sym)

    # 3. Premarket Watchlist symbols
    pm_map = _load_premarket_watchlist_symbols()
    pm_added: List[str] = []
    for sym, pmeta in pm_map.items():
        if not is_common_stock(sym):
            continue
        if sym in by_sym:
            if "premarket_watchlist" not in by_sym[sym]["sources"]:
                by_sym[sym]["sources"].append("premarket_watchlist")
            if pmeta.get("prev_day_vol") and int(pmeta["prev_day_vol"]) > int(by_sym[sym].get("volume") or 0):
                by_sym[sym]["volume"] = int(pmeta["prev_day_vol"])
        else:
            px = float(pmeta.get("price") or 0.0)
            by_sym[sym] = {
                "symbol": sym,
                "price": round(px, 4),
                "change_pct": round(float(pmeta.get("change_pct") or 0.0), 2),
                "volume": int(pmeta.get("volume") or pmeta.get("prev_day_vol") or 0),
                "prev_close": round(float(pmeta["prev_close"]), 4) if pmeta.get("prev_close") else None,
                "bid": None,
                "ask": None,
                "spread": None,
                "spread_pct": None,
                "market_cap": None,
                "name": None,
                "exchange": None,
                "is_common_stock": True,
                "under_10": bool(0 < px <= 10.0),
                "sources": ["premarket_watchlist"],
            }
            pm_added.append(sym)

    # 4. Batch snapshot enrichment for YF / premarket symbols missing live Alpaca bid/ask
    need_snap = [s for s in (yf_added + pm_added) if s in by_sym]
    if need_snap:
        today_str = datetime.now(ET).strftime("%Y-%m-%d")
        for idx in range(0, len(need_snap), 100):
            chunk = need_snap[idx : idx + 100]
            try:
                snaps = alpaca_snapshots(chunk, feed="iex", timeout=10)
            except Exception:
                snaps = {}
            for sym, snap in (snaps or {}).items():
                if sym not in by_sym or not isinstance(snap, dict):
                    continue
                rec = by_sym[sym]
                q = snap.get("latestQuote") or {}
                t = snap.get("latestTrade") or {}
                mb = snap.get("minuteBar") or {}
                db = snap.get("dailyBar") or {}
                pdb = snap.get("prevDailyBar") or {}

                bid = float(q.get("bp") or 0.0)
                ask = float(q.get("ap") or 0.0)
                last_px = float(t.get("p") or mb.get("c") or db.get("c") or rec.get("price") or 0.0)
                if last_px > 0:
                    rec["price"] = round(last_px, 4)
                    rec["under_10"] = bool(last_px <= 10.0)
                if bid > 0:
                    rec["bid"] = round(bid, 4)
                if ask > 0:
                    rec["ask"] = round(ask, 4)
                if bid > 0 and ask >= bid:
                    rec["spread"] = round(ask - bid, 4)
                    mid = 0.5 * (bid + ask)
                    if mid > 0:
                        rec["spread_pct"] = round((ask - bid) / mid * 100.0, 4)

                db_date = str(db.get("t") or "")[:10]
                if not rec.get("prev_close"):
                    if db_date == today_str and pdb.get("c"):
                        rec["prev_close"] = round(float(pdb["c"]), 4)
                    elif db_date and db_date < today_str and db.get("c"):
                        rec["prev_close"] = round(float(db["c"]), 4)
                if rec.get("prev_close") and rec["prev_close"] > 0 and rec["price"] > 0:
                    new_chg = round((rec["price"] / float(rec["prev_close"]) - 1.0) * 100.0, 2)
                    if "premarket_watchlist" in rec["sources"] or abs(new_chg) > abs(float(rec.get("change_pct") or 0.0)):
                        rec["change_pct"] = new_chg
                db_vol = int(db.get("v") or 0)
                if db_vol > int(rec.get("volume") or 0):
                    rec["volume"] = db_vol

    # 5. Filter for liquid US common stocks between min_price and max_price
    filtered: List[Dict[str, Any]] = []
    for sym, rec in by_sym.items():
        px = float(rec.get("price") or 0.0)
        chg = float(rec.get("change_pct") or 0.0)
        vol = int(rec.get("volume") or 0)
        if not rec.get("is_common_stock", True):
            continue
        if not (min_price <= px <= max_price):
            continue
        is_pm_or_alp = any(
            s in ("alpaca_gainers", "alpaca_most_actives", "premarket_watchlist")
            for s in (rec.get("sources") or [])
        )
        # Keep symbols meeting min_chg & min_vol, or high-activity Alpaca / premarket watchlist movers
        if chg < min_chg and not (is_pm_or_alp and chg >= 0.5):
            continue
        if vol < min_vol and not (is_pm_or_alp and vol >= 15_000):
            continue
        rec["under_10"] = bool(px <= 10.0)
        filtered.append(rec)

    filtered.sort(
        key=lambda r: (
            -float(r.get("change_pct") or 0.0),
            -int(r.get("volume") or 0),
        )
    )
    return filtered


def refresh_fallback_movers(
    min_price: float = 0.50,
    max_price: float = 25.0,
    min_chg: float = 2.0,
    min_vol: int = 100_000,
    out_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Fetch combined movers and write fallback_movers_latest.json and fallback_movers_latest.csv."""
    target_dir = out_dir or ROOT
    rows = fetch_movers(
        min_price=min_price,
        max_price=max_price,
        min_chg=min_chg,
        min_vol=min_vol,
    )
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    payload: Dict[str, Any] = {
        "generated_at": ts,
        "filters": {
            "min_price": min_price,
            "max_price": max_price,
            "min_chg": min_chg,
            "min_vol": min_vol,
        },
        "count": len(rows),
        "under_10_count": sum(1 for r in rows if r.get("under_10")),
        "movers": rows,
    }
    json_path = target_dir / "fallback_movers_latest.json"
    csv_path = target_dir / "fallback_movers_latest.csv"
    json_path.write_text(json.dumps(payload, indent=2))
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "symbol",
                "price",
                "change_pct",
                "volume",
                "prev_close",
                "bid",
                "ask",
                "spread",
                "spread_pct",
                "under_10",
                "market_cap",
                "name",
                "sources",
            ],
        )
        w.writeheader()
        for r in rows:
            row_copy = {
                "symbol": r.get("symbol"),
                "price": r.get("price"),
                "change_pct": r.get("change_pct"),
                "volume": r.get("volume"),
                "prev_close": r.get("prev_close"),
                "bid": r.get("bid"),
                "ask": r.get("ask"),
                "spread": r.get("spread"),
                "spread_pct": r.get("spread_pct"),
                "under_10": r.get("under_10"),
                "market_cap": r.get("market_cap"),
                "name": r.get("name"),
                "sources": ",".join(r.get("sources") or []),
            }
            w.writerow(row_copy)
    return payload


def main() -> int:
    ap = argparse.ArgumentParser(description="Live Alpaca + Yahoo Finance + Premarket movers scanner.")
    ap.add_argument("--min-price", type=float, default=0.50)
    ap.add_argument("--max-price", type=float, default=25.0)
    ap.add_argument("--min-chg", type=float, default=2.0)
    ap.add_argument("--min-vol", type=int, default=100_000)
    ap.add_argument("--top", type=int, default=25)
    ap.add_argument("--out", default=str(ROOT))
    args = ap.parse_args()

    out_dir = Path(args.out)
    payload = refresh_fallback_movers(
        min_price=args.min_price,
        max_price=args.max_price,
        min_chg=args.min_chg,
        min_vol=args.min_vol,
        out_dir=out_dir,
    )
    rows = payload["movers"]
    ts = payload["generated_at"]
    json_path = out_dir / "fallback_movers_latest.json"

    print(
        f"=== Live Movers ({len(rows)} found, {payload['under_10_count']} under $10, @ {ts}) -> {json_path} ==="
    )
    print(f"{'SYM':<7} {'PRICE':>8} {'CHG%':>8} {'VOLUME':>12} {'SPRD':>7} {'<10':<5} {'SOURCES'}")
    for r in rows[: args.top]:
        sprd = f"{r['spread']:.3f}" if r.get("spread") is not None else "  -  "
        u10 = "YES" if r.get("under_10") else "NO"
        print(
            f"{r['symbol']:<7} {r['price']:>8.3f} {r['change_pct']:>+7.2f}% {r['volume']:>12,d} "
            f"{sprd:>7} {u10:<5} {','.join(r.get('sources') or [])}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
