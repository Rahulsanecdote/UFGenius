"""Multi-tier stock account sizing and PAPER execution engine ($100, $200, $500). 2026-11-09: no live books; MCP_30 sizing is informational only."""
from __future__ import annotations

import csv
import json
import math
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .bars import ET, last_session, normalize, rth
from . import market_calendar as _mcal  # 2026-12-01: NYSE holidays / half days
from .data import alpaca_bars, alpaca_headers, alpaca_quote, prior_session, yf_bars
from .features import ema as calc_ema, spread_est, vwap as calc_vwap

TRADING_DIR = "/workspace/trading"
SCAN_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TIER_BOOKS_JSON = os.path.join(TRADING_DIR, "tier_books.json")
TIER_TRADES_CSV = os.path.join(TRADING_DIR, "tier_trades.csv")
PAPER_TRADES_CSV = os.path.join(TRADING_DIR, "paper_trades.csv")
IDEAS_LOG_CSV = os.path.join(TRADING_DIR, "ideas_log.csv")

TIER_100: Dict[str, Any] = {
    "key": "TIER_100",
    "label": "$100",
    "tag": "100",
    "account": 100.0,
    "max_risk": 2.00,
    "daily_loss_cap": 4.00,
    "max_price": 100.0,
    "prefer_max_price": 50.0,
    "max_positions": 3,
}

TIER_200: Dict[str, Any] = {
    "key": "TIER_200",
    "label": "$200",
    "tag": "200",
    "account": 200.0,
    "max_risk": 4.00,
    "daily_loss_cap": 8.00,
    "max_price": 200.0,
    "prefer_max_price": 100.0,
    "max_positions": 3,
}

TIER_500: Dict[str, Any] = {
    "key": "TIER_500",
    "label": "$500",
    "tag": "500",
    "account": 500.0,
    "max_risk": 10.00,
    "max_risk_1pct": 5.00,
    "daily_loss_cap": 20.00,
    "max_price": 500.0,
    "prefer_max_price": 250.0,
    "max_positions": 3,
}

MCP_30: Dict[str, Any] = {
    "key": "MCP_30",
    "label": "$30",
    "tag": "30",
    "account": 30.0,
    "max_risk": 0.60,
    "daily_loss_cap": 1.20,
    "max_price": 10.0,
    "prefer_max_price": 10.0,
    "max_positions": 2,
}

TIERS: Dict[str, Dict[str, Any]] = {
    "TIER_100": TIER_100,
    "TIER_200": TIER_200,
    "TIER_500": TIER_500,
    "MCP_30": MCP_30,
}

ACTIVE_TIER_KEYS: Tuple[str, ...] = ("TIER_100", "TIER_200", "TIER_500")


def _single_tier_size(
    entry: Optional[float],
    stop: Optional[float],
    account: float,
    max_risk: float,
    max_price: float,
    prefer_max_price: Optional[float] = None,
) -> Dict[str, Any]:
    if (
        entry is None
        or stop is None
        or not math.isfinite(float(entry))
        or not math.isfinite(float(stop))
        or float(entry) <= 0
        or float(stop) <= 0
        or float(entry) <= float(stop)
    ):
        return {
            "shares": 0,
            "cost_usd": 0.0,
            "risk_usd": 0.0,
            "risk_per_share": 0.0,
            "qualifies": False,
            "prefer_two_plus": False,
        }
    e = float(entry)
    s = float(stop)
    rps = e - s
    if e > float(max_price) + 1e-9:
        return {
            "shares": 0,
            "cost_usd": 0.0,
            "risk_usd": 0.0,
            "risk_per_share": round(rps, 4),
            "qualifies": False,
            "prefer_two_plus": False,
        }
    by_risk = int(math.floor((float(max_risk) + 1e-9) / rps))
    by_cash = int(math.floor((float(account) + 1e-9) / e))
    sh = max(0, min(by_risk, by_cash))
    cost_usd = round(sh * e, 2)
    risk_usd = round(sh * rps, 2)
    qualifies = bool(sh >= 1 and cost_usd <= float(account) + 1e-6 and risk_usd <= float(max_risk) + 1e-6)
    pref_cap = float(prefer_max_price) if prefer_max_price is not None else float(max_price) * 0.5
    return {
        "shares": sh,
        "cost_usd": cost_usd,
        "risk_usd": risk_usd,
        "risk_per_share": round(rps, 4),
        "qualifies": qualifies,
        "prefer_two_plus": bool(sh >= 2 and e <= pref_cap + 1e-6),
    }


def compute_tier_sizing(entry: Optional[float], stop: Optional[float]) -> Dict[str, Dict[str, Any]]:
    """Compute exact whole-share sizing across $100, $200, $500, $30 (MCP), $500_1pct, and $100K_1pct."""
    return {
        "$100": _single_tier_size(
            entry, stop,
            account=TIER_100["account"],
            max_risk=TIER_100["max_risk"],
            max_price=TIER_100["max_price"],
            prefer_max_price=TIER_100["prefer_max_price"],
        ),
        "$200": _single_tier_size(
            entry, stop,
            account=TIER_200["account"],
            max_risk=TIER_200["max_risk"],
            max_price=TIER_200["max_price"],
            prefer_max_price=TIER_200["prefer_max_price"],
        ),
        "$500": _single_tier_size(
            entry, stop,
            account=TIER_500["account"],
            max_risk=TIER_500["max_risk"],
            max_price=TIER_500["max_price"],
            prefer_max_price=TIER_500["prefer_max_price"],
        ),
        "$30": _single_tier_size(
            entry, stop,
            account=MCP_30["account"],
            max_risk=MCP_30["max_risk"],
            max_price=MCP_30["max_price"],
            prefer_max_price=MCP_30["prefer_max_price"],
        ),
        "$500_1pct": _single_tier_size(
            entry, stop,
            account=TIER_500["account"],
            max_risk=TIER_500["max_risk_1pct"],
            max_price=TIER_500["max_price"],
            prefer_max_price=TIER_500["prefer_max_price"],
        ),
        "$100K_1pct": _single_tier_size(
            entry, stop,
            account=100000.0,
            max_risk=1000.0,
            max_price=100000.0,
            prefer_max_price=50000.0,
        ),
    }


def _default_tier_books(today_str: str) -> Dict[str, Any]:
    books: Dict[str, Any] = {}
    for k in ACTIVE_TIER_KEYS:
        cfg = TIERS[k]
        books[k] = {
            "key": k,
            "label": cfg["label"],
            "tag": cfg["tag"],
            "starting_equity": cfg["account"],
            "max_risk": cfg["max_risk"],
            "daily_loss_cap": cfg["daily_loss_cap"],
            "max_price": cfg["max_price"],
            "prefer_max_price": cfg["prefer_max_price"],
            "realized_pnl": 0.0,
            "daily_realized_pnl": 0.0,
            "daily_date": today_str,
            "open_positions": [],
            "closed_positions": [],
        }
    return {
        "updated_at": datetime.now(ET).isoformat(),
        "session_date": today_str,
        "tiers": books,
    }


def load_tier_books(path: str = TIER_BOOKS_JSON, today_str: Optional[str] = None) -> Dict[str, Any]:
    today_s = today_str or datetime.now(ET).strftime("%Y-%m-%d")
    if os.path.exists(path):
        try:
            with open(path, "r") as f:
                data = json.load(f)
            if isinstance(data, dict) and "tiers" in data:
                for k in ACTIVE_TIER_KEYS:
                    if k not in data["tiers"]:
                        data["tiers"][k] = _default_tier_books(today_s)["tiers"][k]
                    else:
                        tb = data["tiers"][k]
                        if tb.get("daily_date") != today_s:
                            tb["daily_date"] = today_s
                            tb["daily_realized_pnl"] = 0.0
                return data
        except Exception:
            pass
    return _default_tier_books(today_s)


def save_tier_books(state: Dict[str, Any], path: str = TIER_BOOKS_JSON) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    state["updated_at"] = datetime.now(ET).isoformat()
    tmp = f"{path}.tmp"
    with open(tmp, "w") as f:
        json.dump(state, f, indent=2, default=str)
    os.replace(tmp, path)


def append_tier_trade(
    row: Dict[str, Any],
    csv_path: str = TIER_TRADES_CSV,
) -> None:
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    fieldnames = [
        "time",
        "tier",
        "strategy",
        "symbol",
        "event",
        "side",
        "qty",
        "price",
        "stop",
        "r_multiple",
        "realized_pnl",
        "tier_realized_pnl",
        "reason",
    ]
    write_header = not os.path.exists(csv_path) or os.path.getsize(csv_path) == 0
    with open(csv_path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in fieldnames})


def mirror_paper_trade(
    time_str: str,
    strategy_label: str,
    symbol: str,
    side: str,
    qty: int,
    price: float,
    stop: float,
    r_val: Optional[float],
    reason: str,
    book_pnl: float,
    paper_csv: str = PAPER_TRADES_CSV,
) -> None:
    os.makedirs(os.path.dirname(paper_csv), exist_ok=True)
    fieldnames = ["time", "strategy", "symbol", "side", "qty", "price", "stop", "R", "reason", "book_pnl"]
    write_header = not os.path.exists(paper_csv) or os.path.getsize(paper_csv) == 0
    with open(paper_csv, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            w.writeheader()
        w.writerow({
            "time": time_str,
            "strategy": strategy_label,
            "symbol": symbol,
            "side": side,
            "qty": qty,
            "price": f"{price:.4f}" if price != round(price, 2) else f"{price:.2f}",
            "stop": f"{stop:.4f}" if stop != round(stop, 2) else f"{stop:.2f}",
            "R": f"{r_val:+.2f}" if r_val is not None else "",
            "reason": reason,
            "book_pnl": f"{book_pnl:+.2f}",
        })


def backfill_usar_odp(
    state: Optional[Dict[str, Any]] = None,
    books_path: str = TIER_BOOKS_JSON,
    trades_csv: str = TIER_TRADES_CSV,
    paper_csv: str = PAPER_TRADES_CSV,
) -> Dict[str, Any]:
    """Idempotently backfill today's 2026-10-27 USAR ODP winner into $100, $200, and $500 tier books."""
    st = state if state is not None else load_tier_books(books_path, today_str="2026-10-27")
    entry_px = 9.65
    stop_px = 9.3917
    exit_px = 10.02
    r_mult = 1.43
    backfilled: Dict[str, Any] = {}

    # Check existing paper_trades.csv rows so we don't duplicate
    existing_paper_keys = set()
    if os.path.exists(paper_csv):
        try:
            with open(paper_csv, "r") as f:
                for row in csv.DictReader(f):
                    existing_paper_keys.add((row.get("time", ""), row.get("strategy", ""), row.get("symbol", ""), row.get("side", "")))
        except Exception:
            pass

    for t_key in ACTIVE_TIER_KEYS:
        cfg = TIERS[t_key]
        tb = st["tiers"][t_key]
        tag = cfg["tag"]
        strat_lbl = f"ODP_{tag}"
        sz = _single_tier_size(entry_px, stop_px, cfg["account"], cfg["max_risk"], cfg["max_price"], cfg["prefer_max_price"])
        shares = int(sz["shares"])  # 7 for $100, 15 for $200, 38 for $500
        pnl = round(shares * (exit_px - entry_px), 2)  # +2.59, +5.55, +14.06

        already = any(
            c.get("symbol") == "USAR" and str(c.get("entry_time", "")).startswith("2026-10-27")
            for c in tb.get("closed_positions", [])
        )
        if not already:
            scale_qty = shares // 2
            rem_qty = shares - scale_qty
            pnl_part1 = round(scale_qty * (exit_px - entry_px), 2)
            pnl_part2 = round(pnl - pnl_part1, 2)
            tb["realized_pnl"] = round(float(tb.get("realized_pnl", 0.0)) + pnl, 2)
            tb["daily_realized_pnl"] = round(float(tb.get("daily_realized_pnl", 0.0)) + pnl, 2)
            closed_rec = {
                "id": f"2026-10-27_USAR_{strat_lbl}",
                "tier": t_key,
                "strategy": "ODP",
                "strategy_label": strat_lbl,
                "symbol": "USAR",
                "qty": shares,
                "entry": entry_px,
                "initial_stop": stop_px,
                "exit_price": exit_px,
                "entry_time": "2026-10-27 10:08",
                "exit_time": "2026-10-27 12:46",
                "r_multiple": r_mult,
                "realized_pnl": pnl,
                "exit_reason": "partial_1.43R_and_9EMA_trail_close",
            }
            tb.setdefault("closed_positions", []).append(closed_rec)

            append_tier_trade({
                "time": "2026-10-27 10:08",
                "tier": t_key,
                "strategy": strat_lbl,
                "symbol": "USAR",
                "event": "OPEN",
                "side": "buy",
                "qty": shares,
                "price": entry_px,
                "stop": round(stop_px, 4),
                "r_multiple": 0.0,
                "realized_pnl": 0.0,
                "tier_realized_pnl": round(tb["realized_pnl"] - pnl, 2),
                "reason": f"ODP trigger at $9.65 (stop $9.3917, risk ${sz['risk_usd']:.2f} on {cfg['label']} tier)",
            }, csv_path=trades_csv)

            append_tier_trade({
                "time": "2026-10-27 11:45",
                "tier": t_key,
                "strategy": strat_lbl,
                "symbol": "USAR",
                "event": "PARTIAL",
                "side": "sell",
                "qty": scale_qty,
                "price": exit_px,
                "stop": entry_px,
                "r_multiple": r_mult,
                "realized_pnl": pnl_part1,
                "tier_realized_pnl": round(tb["realized_pnl"] - pnl_part2, 2),
                "reason": "50% partial scale-out at $10.02 (+1.43R); stop raised to breakeven/9EMA",
            }, csv_path=trades_csv)

            append_tier_trade({
                "time": "2026-10-27 12:46",
                "tier": t_key,
                "strategy": strat_lbl,
                "symbol": "USAR",
                "event": "CLOSE",
                "side": "sell",
                "qty": rem_qty,
                "price": exit_px,
                "stop": exit_px,
                "r_multiple": r_mult,
                "realized_pnl": pnl_part2,
                "tier_realized_pnl": tb["realized_pnl"],
                "reason": f"Trailing 5m 9EMA close at $10.02 (+1.43R); total USAR PnL +${pnl:.2f}",
            }, csv_path=trades_csv)

        if ("2026-10-27 10:08", strat_lbl, "USAR", "buy") not in existing_paper_keys:
            scale_qty = shares // 2
            rem_qty = shares - scale_qty
            pnl_part1 = round(scale_qty * (exit_px - entry_px), 2)
            mirror_paper_trade(
                "2026-10-27 10:08", strat_lbl, "USAR", "buy", shares, entry_px, stop_px, None,
                f"ODP opening-drive pullback breakout above $9.645 ({cfg['label']} book: {shares} sh, risk ${sz['risk_usd']:.2f})",
                0.0, paper_csv=paper_csv,
            )
            mirror_paper_trade(
                "2026-10-27 11:45", strat_lbl, "USAR", "sell", scale_qty, exit_px, entry_px, r_mult,
                f"50% partial scale-out at $10.02 (+1.43R) on {cfg['label']} book",
                pnl_part1, paper_csv=paper_csv,
            )
            mirror_paper_trade(
                "2026-10-27 12:46", strat_lbl, "USAR", "sell", rem_qty, exit_px, exit_px, r_mult,
                f"Final 50% exit on 9EMA trail at $10.02 (+1.43R) on {cfg['label']} book",
                pnl, paper_csv=paper_csv,
            )

        backfilled[cfg["label"]] = {
            "tier": t_key,
            "strategy": strat_lbl,
            "symbol": "USAR",
            "shares": shares,
            "entry": entry_px,
            "stop": round(stop_px, 2),
            "exit": exit_px,
            "r_multiple": r_mult,
            "pnl_usd": pnl,
        }

    if state is None:
        save_tier_books(st, books_path)
    return backfilled


def _fetch_live_context(symbol: str, use_alpaca: bool = True, use_yf: bool = True) -> Dict[str, Any]:
    sym = symbol.strip().upper()
    bars = pd.DataFrame()
    bar_source = "none"
    if use_alpaca and alpaca_headers():
        try:
            bars = alpaca_bars(sym, period="5d", interval="5m", prepost=True, feed="auto")
            if bars is not None and not bars.empty:
                bar_source = "alpaca"
        except Exception:
            bars = pd.DataFrame()
    if (bars is None or bars.empty) and use_yf:
        try:
            bars = yf_bars(sym, period="5d", interval="5m", prepost=True, prefer_alpaca=use_alpaca)
            if bars is not None and not bars.empty:
                bar_source = "yfinance"
        except Exception:
            bars = pd.DataFrame()

    df = normalize(bars) if bars is not None and not bars.empty else normalize(None)
    sess = last_session(rth(df)) if not df.empty else df
    if sess.empty and not df.empty:
        sess = last_session(df)

    qt = alpaca_quote(sym) if (use_alpaca and alpaca_headers()) else None
    last_bar_close = float(sess["Close"].iloc[-1]) if not sess.empty else 0.0
    last_bar_high = float(sess["High"].iloc[-1]) if not sess.empty else 0.0
    last_bar_low = float(sess["Low"].iloc[-1]) if not sess.empty else 0.0
    sess_high = float(sess["High"].max()) if not sess.empty else 0.0
    sess_low = float(sess["Low"].min()) if not sess.empty else 0.0
    vwap_val = float(calc_vwap(sess)) if not sess.empty else 0.0
    ema9_val = float(calc_ema(sess["Close"], span=9).iloc[-1]) if not sess.empty else 0.0
    pc, _ = prior_session(df) if not df.empty else (None, None)

    # Guard against unrepresentative single-venue IEX stub quotes (>1.2% spread)
    bid_px = None
    ask_px = None
    last_px = last_bar_close
    if isinstance(qt, dict):
        q_last = float(qt.get("last") or 0.0)
        q_bid = float(qt.get("bid") or 0.0)
        q_ask = float(qt.get("ask") or 0.0)
        q_sp_pct = qt.get("spread_pct")
        if q_last > 0 and (last_bar_close <= 0 or abs(q_last - last_bar_close) / max(last_bar_close, 0.01) <= 0.05):
            last_px = q_last
        if q_bid > 0 and q_ask >= q_bid and q_sp_pct is not None and float(q_sp_pct) <= 1.2:
            if last_px <= 0 or abs(0.5 * (q_bid + q_ask) - last_px) / max(last_px, 0.01) <= 0.03:
                bid_px = q_bid
                ask_px = q_ask
        if pc is None and qt.get("prev_close"):
            pc = float(qt["prev_close"])

    sp = round(ask_px - bid_px, 4) if (bid_px and ask_px and ask_px >= bid_px) else round(spread_est(max(last_px, 1.0)), 4)
    eff_bid = round(bid_px if bid_px else max(0.01, last_px - 0.5 * sp), 4)
    eff_ask = round(ask_px if ask_px else last_px + 0.5 * sp, 4)

    return {
        "symbol": sym,
        "df": df,
        "sess": sess,
        "bar_source": bar_source,
        "quote": qt,
        "last": round(last_px, 4),
        "bid": eff_bid,
        "ask": eff_ask,
        "raw_bid": bid_px,
        "raw_ask": ask_px,
        "spread": sp,
        "bar_high": max(last_bar_high, last_px),
        "bar_low": min(last_bar_low, last_px) if last_bar_low > 0 else last_px,
        "sess_high": max(sess_high, last_px),
        "sess_low": min(sess_low, last_px) if sess_low > 0 else last_px,
        "vwap": round(vwap_val, 4),
        "ema9": round(ema9_val, 4),
        "prev_close": float(pc) if pc else (float(sess["Open"].iloc[0]) if not sess.empty else 0.0),
    }


def _manage_open_positions(
    state: Dict[str, Any],
    contexts: Dict[str, Dict[str, Any]],
    now_dt: datetime,
    use_alpaca: bool = True,
    use_yf: bool = True,
    trades_csv: str = TIER_TRADES_CSV,
    paper_csv: str = PAPER_TRADES_CSV,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    scaled_events: List[Dict[str, Any]] = []
    closed_events: List[Dict[str, Any]] = []
    now_str = now_dt.strftime("%Y-%m-%d %H:%M")
    mins_et = now_dt.hour * 60 + now_dt.minute
    # 2026-12-01: EOD flatten is 15:50 on normal days, 10 min before the 13:00 close (12:50) on NYSE half days.
    _flat_hm = _mcal.close_relative_hm("15:50", now_dt)
    _flat_m = int(_flat_hm[:2]) * 60 + int(_flat_hm[3:5])

    for t_key in ACTIVE_TIER_KEYS:
        tb = state["tiers"][t_key]
        still_open: List[Dict[str, Any]] = []
        for pos in tb.get("open_positions", []):
            sym = str(pos["symbol"]).upper()
            if sym not in contexts:
                contexts[sym] = _fetch_live_context(sym, use_alpaca=use_alpaca, use_yf=use_yf)
            ctx = contexts[sym]
            last_px = float(ctx["last"] or pos["entry"])
            bh = float(ctx["bar_high"] or last_px)
            bl = float(ctx["bar_low"] or last_px)
            sp = float(ctx["spread"] or 0.01)
            bid_px = float(ctx["bid"] or max(0.01, last_px - 0.5 * sp))
            ema9 = float(ctx["ema9"] or last_px)

            entry_px = float(pos["entry"])
            init_stop = float(pos["initial_stop"])
            cur_stop = float(pos["stop"])
            rps = max(entry_px - init_stop, 0.01)
            qty = int(pos["qty"])
            strat_lbl = str(pos.get("strategy_label") or f"{pos.get('strategy', 'BOOK')}_{TIERS[t_key]['tag']}")

            # Estimate how many 5m bars elapsed since entry_time
            bars_held = int(pos.get("bars_held", 0))
            sess = ctx["sess"]
            if not sess.empty and pos.get("entry_time"):
                try:
                    t_ent = pd.Timestamp(pos["entry_time"])
                    if t_ent.tzinfo is None:
                        t_ent = t_ent.tz_localize(ET)
                    after_bars = sess[sess.index > t_ent]
                    bars_held = len(after_bars)
                    # Entry inside the current (or a later) 5m bar: ignore pre-entry bar low/high
                    if after_bars.empty:  # no bar fully after entry (incl. delayed feeds)
                        bl = last_px
                        bh = last_px
                    if not after_bars.empty:
                        bh = max(bh, float(after_bars["High"].max()))
                        bl = min(bl, float(after_bars["Low"].min()))
                except Exception:
                    bars_held += 1
            pos["bars_held"] = bars_held

            highest_px = max(float(pos.get("highest_price", entry_px)), bh, last_px)
            pos["highest_price"] = round(highest_px, 4)
            mfe_r = (highest_px - entry_px) / rps
            pos["mfe_r"] = round(mfe_r, 3)
            pos["last_price"] = round(last_px, 4)
            pos["unrealized_pnl"] = round((last_px - entry_px) * qty, 2)

            # 2026-11-09 lab: stale carry guard (NVTS FPB held Nov 3 -> Nov 9 through the outage, stopped pre-open).
            # Intraday books never carry: hold untouched before 09:30, then flatten at the first regular-hours cycle.
            _stale = bool(pos.get("entry_time")) and str(pos.get("entry_time"))[:10] < now_dt.strftime("%Y-%m-%d")
            if _stale and mins_et < 9 * 60 + 30:
                still_open.append(pos)
                continue

            # 1. Check Stop Hit (close at stop minus 1 spread; if price is through the stop, fill at the worse of bid and stop-spread)
            if bl <= cur_stop or last_px <= cur_stop:
                exit_px = round(max(0.01, cur_stop - sp), 4)
                if last_px <= cur_stop:
                    exit_px = round(max(0.01, min(exit_px, bid_px)), 4)
                pnl = round((exit_px - entry_px) * qty, 2)
                r_real = round((exit_px - entry_px) / rps, 2)
                tb["realized_pnl"] = round(float(tb.get("realized_pnl", 0.0)) + pnl, 2)
                tb["daily_realized_pnl"] = round(float(tb.get("daily_realized_pnl", 0.0)) + pnl, 2)
                ev = {
                    "time": now_str,
                    "tier": t_key,
                    "strategy": strat_lbl,
                    "symbol": sym,
                    "event": "CLOSE",
                    "side": "sell",
                    "qty": qty,
                    "price": exit_px,
                    "stop": cur_stop,
                    "r_multiple": r_real,
                    "realized_pnl": pnl,
                    "tier_realized_pnl": tb["realized_pnl"],
                    "reason": f"stop_hit at ${cur_stop:.2f} (filled ${exit_px:.4f} w/ 1-spread slippage)",
                }
                append_tier_trade(ev, csv_path=trades_csv)
                mirror_paper_trade(now_str, strat_lbl, sym, "sell", qty, exit_px, cur_stop, r_real, ev["reason"], tb["realized_pnl"], paper_csv=paper_csv)
                closed_rec = dict(pos)
                closed_rec.update({"exit_price": exit_px, "exit_time": now_str, "r_multiple": r_real, "realized_pnl": pnl, "exit_reason": "stop_hit"})
                tb.setdefault("closed_positions", []).append(closed_rec)
                closed_events.append(ev)
                continue

            # 2. Check partial_target_r (+1.5R or +2.0R)
            partial_r = float(pos.get("partial_target_r", 1.5))
            be_r = float(pos.get("be_trigger_r", 1.0))
            if not pos.get("scaled_partial", False) and mfe_r >= partial_r:
                if qty >= 2:
                    scale_qty = qty // 2
                    rem_qty = qty - scale_qty
                    target_px = round(entry_px + partial_r * rps, 4)
                    fill_px = round(max(target_px - 0.5 * sp, bid_px), 4)
                    pnl_part = round((fill_px - entry_px) * scale_qty, 2)
                    r_part = round((fill_px - entry_px) / rps, 2)
                    tb["realized_pnl"] = round(float(tb.get("realized_pnl", 0.0)) + pnl_part, 2)
                    tb["daily_realized_pnl"] = round(float(tb.get("daily_realized_pnl", 0.0)) + pnl_part, 2)
                    pos["qty"] = rem_qty
                    pos["cost_usd"] = round(rem_qty * entry_px, 2)
                    pos["scaled_partial"] = True
                    pos["moved_to_be"] = True
                    new_stop = round(max(cur_stop, entry_px, min(ema9, last_px - sp)), 4)
                    pos["stop"] = new_stop
                    cur_stop = new_stop
                    qty = rem_qty
                    ev = {
                        "time": now_str,
                        "tier": t_key,
                        "strategy": strat_lbl,
                        "symbol": sym,
                        "event": "PARTIAL",
                        "side": "sell",
                        "qty": scale_qty,
                        "price": fill_px,
                        "stop": new_stop,
                        "r_multiple": r_part,
                        "realized_pnl": pnl_part,
                        "tier_realized_pnl": tb["realized_pnl"],
                        "reason": f"50% scale-out at +{partial_r:.1f}R (${fill_px:.2f}); stop trailed to ${new_stop:.2f}",
                    }
                    append_tier_trade(ev, csv_path=trades_csv)
                    mirror_paper_trade(now_str, strat_lbl, sym, "sell", scale_qty, fill_px, new_stop, r_part, ev["reason"], tb["realized_pnl"], paper_csv=paper_csv)
                    scaled_events.append(ev)
                else:
                    # qty == 1: raise stop to +0.80R and trail under 5m 9EMA
                    lock_stop = round(max(cur_stop, entry_px + 0.80 * rps, min(ema9, last_px - sp)), 4)
                    pos["scaled_partial"] = True
                    pos["moved_to_be"] = True
                    pos["stop"] = lock_stop
                    cur_stop = lock_stop
                    ev = {
                        "time": now_str,
                        "tier": t_key,
                        "strategy": strat_lbl,
                        "symbol": sym,
                        "event": "STOP_UPDATE",
                        "side": "hold",
                        "qty": qty,
                        "price": last_px,
                        "stop": lock_stop,
                        "r_multiple": round(mfe_r, 2),
                        "realized_pnl": 0.0,
                        "tier_realized_pnl": tb["realized_pnl"],
                        "reason": f"qty=1 reached +{partial_r:.1f}R; stop locked at +0.80R / 9EMA (${lock_stop:.2f})",
                    }
                    append_tier_trade(ev, csv_path=trades_csv)
                    scaled_events.append(ev)

            # Trail under 5m 9 EMA if partial already hit
            elif pos.get("scaled_partial", False):
                trail_cand = round(min(ema9, last_px - sp), 4)
                if trail_cand > cur_stop + 0.01:
                    pos["stop"] = trail_cand
                    cur_stop = trail_cand
                    append_tier_trade({
                        "time": now_str,
                        "tier": t_key,
                        "strategy": strat_lbl,
                        "symbol": sym,
                        "event": "STOP_UPDATE",
                        "side": "hold",
                        "qty": qty,
                        "price": last_px,
                        "stop": trail_cand,
                        "r_multiple": round((last_px - entry_px) / rps, 2),
                        "realized_pnl": 0.0,
                        "tier_realized_pnl": tb["realized_pnl"],
                        "reason": f"trail stop under 5m 9EMA to ${trail_cand:.2f}",
                    }, csv_path=trades_csv)

            # 3. Check be_trigger_r (+1.0R or +1.2R)
            elif not pos.get("moved_to_be", False) and mfe_r >= be_r:
                pos["moved_to_be"] = True
                if entry_px > cur_stop:
                    pos["stop"] = round(entry_px, 4)
                    cur_stop = pos["stop"]
                    ev = {
                        "time": now_str,
                        "tier": t_key,
                        "strategy": strat_lbl,
                        "symbol": sym,
                        "event": "STOP_UPDATE",
                        "side": "hold",
                        "qty": qty,
                        "price": last_px,
                        "stop": cur_stop,
                        "r_multiple": round(mfe_r, 2),
                        "realized_pnl": 0.0,
                        "tier_realized_pnl": tb["realized_pnl"],
                        "reason": f"reached +{be_r:.1f}R; stop moved to breakeven ${cur_stop:.2f}",
                    }
                    append_tier_trade(ev, csv_path=trades_csv)
                    scaled_events.append(ev)

            # 4a. Check 4-bar (20m) early stagnation scratch (SOFI/ELVN lesson: mfe_R < 0.30, Close < 9 EMA, fading <= -0.15R)
            # 2026-11-02 lab: 60d backtest showed this scratch cuts lab-book expectancy (all books +0.152R -> +0.120R; HTF OOS +0.47 -> -0.03R).
            # Exempt those books; still applies to MOM/alert trades, EMA9_SURF and the live ODP book.
            try:
                _stag_exempt = set(json.load(open("/workspace/trading/strategy_lab.json")).get("adaptive_rules", {}).get("stagnation_scratch_exempt_books", []))
            except Exception:
                _stag_exempt = set()
            try:
                _stag_enabled = bool(json.load(open("/workspace/trading/strategy_lab.json")).get("adaptive_rules", {}).get("stagnation_scratch_enabled", True))
            except Exception:
                _stag_enabled = False
            if (
                _stag_enabled  # 2026-11-09: disabled (research_2026-11-09: untested rule, -4.71R over 10 trades)
                and str(pos.get("strategy") or strat_lbl.rsplit("_", 1)[0]) not in _stag_exempt
                and bars_held >= 4
                and not pos.get("scaled_partial", False)
                and mfe_r < 0.30
                and last_px < ema9
                and (last_px - entry_px) / rps <= -0.15
            ):
                exit_px = bid_px
                pnl = round((exit_px - entry_px) * qty, 2)
                r_real = round((exit_px - entry_px) / rps, 2)
                tb["realized_pnl"] = round(float(tb.get("realized_pnl", 0.0)) + pnl, 2)
                tb["daily_realized_pnl"] = round(float(tb.get("daily_realized_pnl", 0.0)) + pnl, 2)
                ev = {
                    "time": now_str,
                    "tier": t_key,
                    "strategy": strat_lbl,
                    "symbol": sym,
                    "event": "CLOSE",
                    "side": "sell",
                    "qty": qty,
                    "price": exit_px,
                    "stop": cur_stop,
                    "r_multiple": r_real,
                    "realized_pnl": pnl,
                    "tier_realized_pnl": tb["realized_pnl"],
                    "reason": f"4-bar (20m) stagnation scratch (ELVN/SOFI fix): mfe_R={mfe_r:.2f}<0.30 and price ${last_px:.2f} < 9EMA ${ema9:.2f}",
                }
                append_tier_trade(ev, csv_path=trades_csv)
                mirror_paper_trade(now_str, strat_lbl, sym, "sell", qty, exit_px, cur_stop, r_real, ev["reason"], tb["realized_pnl"], paper_csv=paper_csv)
                closed_rec = dict(pos)
                closed_rec.update({"exit_price": exit_px, "exit_time": now_str, "r_multiple": r_real, "realized_pnl": pnl, "exit_reason": "time_stop_4bars_scratch"})
                tb.setdefault("closed_positions", []).append(closed_rec)
                closed_events.append(ev)
                continue

            # 4b. Check 8-bar (40m) time stop (mfe_R < 0.50 and Close < 9 EMA)
            if bars_held >= 8 and mfe_r < 0.50 and last_px < ema9:
                exit_px = bid_px
                pnl = round((exit_px - entry_px) * qty, 2)
                r_real = round((exit_px - entry_px) / rps, 2)
                tb["realized_pnl"] = round(float(tb.get("realized_pnl", 0.0)) + pnl, 2)
                tb["daily_realized_pnl"] = round(float(tb.get("daily_realized_pnl", 0.0)) + pnl, 2)
                ev = {
                    "time": now_str,
                    "tier": t_key,
                    "strategy": strat_lbl,
                    "symbol": sym,
                    "event": "CLOSE",
                    "side": "sell",
                    "qty": qty,
                    "price": exit_px,
                    "stop": cur_stop,
                    "r_multiple": r_real,
                    "realized_pnl": pnl,
                    "tier_realized_pnl": tb["realized_pnl"],
                    "reason": f"8-bar (40m) time stop: mfe_R={mfe_r:.2f}<0.50 and price ${last_px:.2f} < 9EMA ${ema9:.2f}",
                }
                append_tier_trade(ev, csv_path=trades_csv)
                mirror_paper_trade(now_str, strat_lbl, sym, "sell", qty, exit_px, cur_stop, r_real, ev["reason"], tb["realized_pnl"], paper_csv=paper_csv)
                closed_rec = dict(pos)
                closed_rec.update({"exit_price": exit_px, "exit_time": now_str, "r_multiple": r_real, "realized_pnl": pnl, "exit_reason": "time_stop_8bars"})
                tb.setdefault("closed_positions", []).append(closed_rec)
                closed_events.append(ev)
                continue

            # 5. EOD Exit at >= 15:50 ET (or stale overnight carry at first regular-hours cycle)
            if mins_et >= _flat_m or _stale:
                exit_px = bid_px
                pnl = round((exit_px - entry_px) * qty, 2)
                r_real = round((exit_px - entry_px) / rps, 2)
                tb["realized_pnl"] = round(float(tb.get("realized_pnl", 0.0)) + pnl, 2)
                tb["daily_realized_pnl"] = round(float(tb.get("daily_realized_pnl", 0.0)) + pnl, 2)
                ev = {
                    "time": now_str,
                    "tier": t_key,
                    "strategy": strat_lbl,
                    "symbol": sym,
                    "event": "CLOSE",
                    "side": "sell",
                    "qty": qty,
                    "price": exit_px,
                    "stop": cur_stop,
                    "r_multiple": r_real,
                    "realized_pnl": pnl,
                    "tier_realized_pnl": tb["realized_pnl"],
                    "reason": (f"stale overnight carry flattened at bid ${exit_px:.2f}" if _stale and mins_et < _flat_m else f"EOD >= {_flat_hm} ET exit at bid ${exit_px:.2f}" + (" (half day)" if _flat_hm != "15:50" else "")),
                }
                append_tier_trade(ev, csv_path=trades_csv)
                mirror_paper_trade(now_str, strat_lbl, sym, "sell", qty, exit_px, cur_stop, r_real, ev["reason"], tb["realized_pnl"], paper_csv=paper_csv)
                closed_rec = dict(pos)
                closed_rec.update({"exit_price": exit_px, "exit_time": now_str, "r_multiple": r_real, "realized_pnl": pnl, "exit_reason": "eod_1550_exit"})
                tb.setdefault("closed_positions", []).append(closed_rec)
                closed_events.append(ev)
                continue

            still_open.append(pos)
        tb["open_positions"] = still_open

    return scaled_events, closed_events


def _load_today_alerts_and_ideas(today_str: str) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    seen = set()

    # 1. Pre-market ideas from /workspace/trading/ideas_log.csv
    if os.path.exists(IDEAS_LOG_CSV):
        try:
            with open(IDEAS_LOG_CSV, "r") as f:
                for row in csv.DictReader(f):
                    if str(row.get("date", "")).strip() != today_str:
                        continue
                    if str(row.get("direction", "long")).strip().lower() != "long":
                        continue
                    sym = str(row.get("symbol") or row.get("ticker") or "").strip().upper()
                    if not sym or sym in seen:
                        continue
                    entry = float(row.get("entry") or 0.0)
                    stop = float(row.get("stop") or 0.0)
                    target = float(row.get("target") or 0.0)
                    if entry > stop > 0:
                        seen.add(sym)
                        items.append({
                            "symbol": sym,
                            "source": "ideas_log",
                            "book": "ORP",
                            "trigger": entry,
                            "entry": entry,
                            "stop": stop,
                            "target": target if target > entry else round(entry + 2.0 * (entry - stop), 2),
                            "partial_target_r": 1.5,
                            "be_trigger_r": 1.0,
                            "priority": 2,
                            "thesis": str(row.get("thesis") or row.get("notes") or "Pre-market idea triggered and holding VWAP"),
                        })
        except Exception:
            pass

    # 2. Early-momentum alerts from /workspace/scan/reported_<YYYY-MM-DD>.json
    rep_path = os.path.join(SCAN_DIR, f"reported_{today_str}.json")
    if os.path.exists(rep_path):
        try:
            with open(rep_path, "r") as f:
                rep = json.load(f)
            rep_map = rep.get("reported") or rep.get("symbols") or {}
            for sym, info in rep_map.items():
                sym_u = str(sym).strip().upper()
                if not sym_u or sym_u in seen or not isinstance(info, dict):
                    continue
                trig = float(info.get("trigger") or info.get("entry") or 0.0)
                entry = float(info.get("entry") or trig or 0.0)
                stop = float(info.get("stop") or 0.0)
                target = float(info.get("target") or 0.0)
                if entry > stop > 0:
                    seen.add(sym_u)
                    items.append({
                        "symbol": sym_u,
                        "source": "reported_alert",
                        "book": "MOM",
                        "trigger": trig,
                        "entry": entry,
                        "stop": stop,
                        "target": target if target > entry else round(entry + 2.0 * (entry - stop), 2),
                        "partial_target_r": 1.5,
                        "be_trigger_r": 1.0,
                        "priority": 3,
                        "thesis": f"Early-momentum alert triggered >${trig:.2f} and holding above stop & VWAP",
                    })
        except Exception:
            pass

    return items


def _scan_alert_and_idea_setups(
    alert_ideas: List[Dict[str, Any]],
    contexts: Dict[str, Dict[str, Any]],
    seen_candidate_syms: set,
    qualifying_candidates: List[Dict[str, Any]],
    scanned_summary: List[Dict[str, Any]],
    reg_info: Dict[str, Any],
) -> None:
    """Evaluate Today's Early-Momentum Alerts (MOM) & Pre-Market Ideas (ORP) with:
    1. Post-11:30 AM ET chop/stagnation filter on pre-market gappers (ideas_log / ORP, SOFI lesson):
       never enter after 11:30 AM ET if chopping for >2 hours without fresh 3-bar volume expansion (rvol_last_3_bars >= 1.3x)
       or if price is extended/stagnant.
    2. Real-time early-momentum alert execution (reported_YYYY-MM-DD.json / MOM):
       enter immediately on trigger bar or first 5m pullback hold above VWAP, scaling out 50% at +1.0R / +1.5R while trailing 9 EMA.
    """
    from . import dilution as dil_mod
    from . import jev_client

    for item in alert_ideas:
        sym = item["symbol"]
        if sym in seen_candidate_syms:
            continue
        ctx = contexts.get(sym)
        if not ctx or ctx["sess"].empty or ctx["last"] <= 0:
            continue
        sess = ctx["sess"]
        last_px = float(ctx["last"])
        sess_high = float(ctx["sess_high"])
        vwap_val = float(ctx["vwap"])
        ema9_val = float(ctx["ema9"])
        sp = float(ctx["spread"])
        pc = float(ctx["prev_close"])

        trig = float(item["trigger"])
        plan_entry = float(item["entry"])
        plan_stop = float(item["stop"])
        plan_target = float(item["target"])
        plan_rps = max(plan_entry - plan_stop, 0.01)

        # Compute recent 3-bar RVOL vs prior 12 bars
        vols = sess["Volume"].to_numpy(dtype=float) if "Volume" in sess.columns else np.ones(len(sess))
        if len(vols) >= 6:
            v_last3 = float(np.mean(vols[-3:]))
            v_prev12 = float(np.mean(vols[max(0, len(vols) - 15) : -3]))
            rvol_last_3_bars = v_last3 / max(v_prev12, 1.0)
        else:
            rvol_last_3_bars = 1.5

        last_ts = sess.index[-1]
        mins_et = int(last_ts.hour) * 60 + int(last_ts.minute)

        # 0. 2026-10-27 lab: late-day + chase gates for MOM alerts (AEYE/BTG/13:09 stale-entry lessons)
        if item.get("source") == "reported_alert" or item.get("book") == "MOM":
            try:
                import json as _json
                _ar = _json.load(open("/workspace/trading/strategy_lab.json")).get("adaptive_rules", {})
            except Exception:
                _ar = {}
            _cut = _mcal.close_relative_hm(str(_ar.get("mom_no_new_entries_after_et", "14:30")), last_ts)
            _cut_m = int(_cut[:2]) * 60 + int(_cut[3:5])
            _max_above = float(_ar.get("mom_max_entry_above_trigger_r", 0.35))
            _veto = None
            if mins_et > _cut_m:
                _veto = f"vetoed MOM late-day gate: {last_ts.strftime('%H:%M')} ET after {_cut} cutoff"
            elif last_px > trig + _max_above * plan_rps:
                _veto = (f"vetoed MOM chase gate: px ${last_px:.2f} is more than {_max_above:.2f}R above trigger ${trig:.2f}")
            if _veto:
                scanned_summary.append({"symbol": sym, "source": item["source"], "book": item["book"],
                                        "qualifies": False, "price": last_px, "reason": _veto})
                continue

        # 1. ORP Pre-Market Gapper Post-11:30 AM Chop/Stagnation Gate (SOFI lesson)
        if item.get("source") == "ideas_log" or item.get("book") == "ORP":
            chopping_over_2h = len(sess) >= 24
            if mins_et > 11 * 60 + 30 and chopping_over_2h:
                closes_recent = sess["Close"].to_numpy(dtype=float)
                recent_6_rng_pct = (
                    (float(np.max(closes_recent[-6:])) - float(np.min(closes_recent[-6:]))) / max(last_px, 0.01) * 100.0
                    if len(closes_recent) >= 6 else 1.0
                )
                is_stagnant_or_extended = (
                    recent_6_rng_pct < 0.45
                    or abs(last_px - plan_entry) / plan_rps > 0.60
                    or last_px < ema9_val
                )
                if rvol_last_3_bars < 1.30 or is_stagnant_or_extended:
                    scanned_summary.append({
                        "symbol": sym,
                        "source": item["source"],
                        "book": item["book"],
                        "qualifies": False,
                        "price": last_px,
                        "rvol_last_3_bars": round(rvol_last_3_bars, 2),
                        "reason": (
                            f"vetoed ORP post-11:30 AM chop/stagnation filter (SOFI lesson): "
                            f"{len(sess)} bars (>2h chop), rvol_last_3_bars={rvol_last_3_bars:.2f}x (req >=1.30x), "
                            f"stagnant_or_extended={is_stagnant_or_extended}"
                        ),
                    })
                    continue

        triggered = sess_high >= trig
        holding_stop = last_px > plan_stop
        holding_vwap = last_px >= vwap_val - 0.01
        within_target = last_px < plan_target

        # 2. MOM Early-Momentum Real-Time Alert Freshness & Pullback Gate (ELVN lesson)
        entry_mode = "standard"
        if item.get("source") == "reported_alert" or item.get("book") == "MOM":
            highs_arr = sess["High"].to_numpy(dtype=float)
            trig_idxs = np.where(highs_arr >= trig)[0]
            bars_since_trig = int(len(highs_arr) - 1 - trig_idxs[0]) if len(trig_idxs) > 0 else 999
            near_trigger = abs(last_px - trig) <= 0.50 * plan_rps and bars_since_trig <= 3
            first_pb_vwap_hold = (
                triggered
                and bars_since_trig <= 6
                and holding_vwap
                and last_px >= ema9_val
                and 0.10 * plan_rps <= (sess_high - last_px) <= 0.45 * plan_rps
                and rvol_last_3_bars >= 1.15
            )
            if near_trigger:
                entry_mode = "trigger_bar_immediate"
            elif first_pb_vwap_hold:
                entry_mode = "first_5m_vwap_pullback_hold"
            elif triggered:
                scanned_summary.append({
                    "symbol": sym,
                    "source": item["source"],
                    "book": item["book"],
                    "qualifies": False,
                    "price": last_px,
                    "bars_since_trig": bars_since_trig,
                    "rvol_last_3_bars": round(rvol_last_3_bars, 2),
                    "reason": (
                        f"vetoed stale/extended MOM alert (ELVN freshness fix): "
                        f"bars_since_trig={bars_since_trig} (req <=6), px=${last_px:.2f} vs trig=${trig:.2f} "
                        f"(hi=${sess_high:.2f}, ema9=${ema9_val:.2f}, rvol3={rvol_last_3_bars:.2f}x)"
                    ),
                })
                continue

        if not (triggered and holding_stop and holding_vwap and within_target):
            scanned_summary.append({
                "symbol": sym,
                "source": item["source"],
                "book": item["book"],
                "qualifies": False,
                "price": last_px,
                "trigger": trig,
                "stop": plan_stop,
                "target": plan_target,
                "vwap": vwap_val,
                "reason": (
                    f"skipped: triggered={triggered} (hi={sess_high:.2f} vs {trig:.2f}), "
                    f"above_stop={holding_stop} (px={last_px:.2f} vs {plan_stop:.2f}), "
                    f"above_vwap={holding_vwap} (vwap={vwap_val:.2f}), within_target={within_target} (tgt={plan_target:.2f})"
                ),
            })
            continue

        dil_info = dil_mod.check(sym)
        if str(dil_info.get("risk", "low")).lower() == "high":
            continue
        sec_sum, _ = jev_client.summarize_sec_filings(sym, dil_info)
        chg_pct = round((last_px / max(pc, 0.01) - 1.0) * 100.0, 2)
        jev_res = jev_client.evaluate_setup_gate(
            sym,
            item["book"],
            {"price": last_px, "change_pct": chg_pct, "rvol": max(2.0, round(rvol_last_3_bars, 2)), "spread_pct": round(sp / last_px * 100.0, 3), "regime": reg_info.get("regime", "neutral"), "qualifies": True},
            sec_filings_summary=sec_sum,
            auto_fetch_headlines=True,
        )
        if bool(jev_res.get("veto", False)):
            continue

        fill_entry = round(float(ctx["ask"] or last_px), 4)
        active_stop = plan_stop
        if fill_entry - plan_stop > 1.35 * plan_rps and vwap_val > plan_stop and fill_entry > vwap_val + 0.05:
            active_stop = round(max(plan_stop, min(plan_entry, vwap_val - 0.02)), 4)

        if fill_entry <= active_stop:
            continue

        ts = compute_tier_sizing(fill_entry, active_stop)
        if any(ts[k]["qualifies"] for k in ("$100", "$200", "$500")):
            dist_from_entry_r = abs(fill_entry - plan_entry) / plan_rps
            # Scale out 50% at +1.0R / +1.5R while trailing 9 EMA on MOM setups
            partial_r = 1.0 if (item.get("book") == "MOM" and dist_from_entry_r <= 0.35) else float(item.get("partial_target_r", 1.5))
            cand = {
                "symbol": sym,
                "source": item["source"],
                "book": item["book"],
                "entry_mode": entry_mode,
                "priority": item["priority"],
                "dist_r": round(dist_from_entry_r, 3),
                "entry": fill_entry,
                "plan_entry": plan_entry,
                "stop": active_stop,
                "target": round(max(plan_target, fill_entry + 1.5 * (fill_entry - active_stop)), 4),
                "partial_target_r": partial_r,
                "scale_out_levels_r": [1.0, 1.5],
                "partial_fraction": 0.5,
                "be_trigger_r": float(item.get("be_trigger_r", 0.85)),
                "trail": "5m_9ema",
                "rvol_last_3_bars": round(rvol_last_3_bars, 2),
                "vwap": vwap_val,
                "ema9": ema9_val,
                "jev_veto": False,
                "jev_p_take": jev_res.get("p_take"),
                "tier_sizing": ts,
                "reason": (
                    f"{item['book']} ({item['source']}, mode={entry_mode}): triggered ${trig:.2f} (hi ${sess_high:.2f}), "
                    f"holding above VWAP ${vwap_val:.2f} & stop ${active_stop:.2f} (50% scale at +1.0R/+1.5R, trail 9EMA); {item['thesis']}"
                ),
            }
            qualifying_candidates.append(cand)
            seen_candidate_syms.add(sym)
            scanned_summary.append(cand)


PAPER_LOG_ONLY_CSV = "/workspace/trading/lab_daily/paper_log_only_signals.csv"  # 2026-11-09 ODP log-only signals


def run_tiers(
    use_alpaca: bool = True,
    use_yf: bool = True,
    now: Optional[datetime] = None,
    max_movers: int = 20,
    books_path: str = TIER_BOOKS_JSON,
    trades_csv: str = TIER_TRADES_CSV,
    paper_csv: str = PAPER_TRADES_CSV,
) -> Dict[str, Any]:
    """Manage open tier positions, scan Strategy Lab movers + today's alerts/ideas up to $250, and open qualifying trades."""
    from . import dilution as dil_mod, jev_client, regime as reg_mod, strategy_lab as sl_mod

    now_dt = now if now is not None else datetime.now(ET)
    if now_dt.tzinfo is None:
        now_dt = now_dt.replace(tzinfo=ET)
    today_str = now_dt.strftime("%Y-%m-%d")
    now_str = now_dt.strftime("%Y-%m-%d %H:%M")

    # 2026-12-01: NYSE holiday / weekend guard - no fetches, no entries, no exits (market closed).
    if not _mcal.is_trading_day(now_dt):
        _why = _mcal.holiday_name(now_dt) if now_dt.weekday() < 5 else "weekend"
        return {"as_of": now_dt.isoformat(), "market_closed": True, "reason": f"NYSE closed ({_why})",
                "next_trading_day": _mcal.next_trading_day(now_dt).isoformat(),
                "opened": [], "scaled": [], "closed": [], "gap_books": {}, "gate_skips": [],
                "qualifying_candidates_count": 0, "qualifying_candidates": []}
    _half = _mcal.is_half_day(now_dt)

    state = load_tier_books(books_path, today_str=today_str)

    # Ensure today's earlier USAR ODP winner is backfilled into $100, $200, and $500 books
    backfilled_usar = {}
    if today_str == "2026-10-27":
        backfilled_usar = backfill_usar_odp(state=state, books_path=books_path, trades_csv=trades_csv, paper_csv=paper_csv)

    contexts: Dict[str, Dict[str, Any]] = {}

    # Step A: Check and manage open positions across TIER_100, TIER_200, TIER_500
    scaled_events, closed_events = _manage_open_positions(
        state, contexts, now_dt, use_alpaca=use_alpaca, use_yf=use_yf, trades_csv=trades_csv, paper_csv=paper_csv
    )

    # Pre-fetch market regime
    try:
        import contextlib, sys
        with contextlib.redirect_stdout(sys.stderr):
            reg_info = reg_mod.get()
    except Exception:
        reg_info = {"regime": "neutral"}

    # Step B: Gather candidate symbols from (1) live movers up to $250 and (2) today's alerts & ideas
    alert_ideas = _load_today_alerts_and_ideas(today_str)
    mover_syms: List[str] = []
    fm_path = os.path.join(SCAN_DIR, "fallback_movers_latest.json")
    try:
        import fallback_movers as fm_mod
        alp_m = fm_mod.fetch_alpaca_movers(min_price=0.50, max_price=250.0) if use_alpaca else []
        for m in alp_m:
            s = str(m.get("symbol") or "").upper()
            if s and s not in mover_syms:
                mover_syms.append(s)
    except Exception:
        pass
    if os.path.exists(fm_path):
        try:
            with open(fm_path, "r") as f:
                fm_data = json.load(f)
            for m in (fm_data.get("movers") or []):
                px = float(m.get("price") or 0.0)
                s = str(m.get("symbol") or "").upper()
                if s and 0.50 <= px <= 250.0 and s not in mover_syms:
                    mover_syms.append(s)
        except Exception:
            pass
    mover_syms = mover_syms[:max_movers]

    all_syms_to_fetch = list(dict.fromkeys([it["symbol"] for it in alert_ideas] + mover_syms))
    missing_syms = [s for s in all_syms_to_fetch if s not in contexts]
    if missing_syms:
        with ThreadPoolExecutor(max_workers=min(8, len(missing_syms))) as pool:
            fmap = {pool.submit(_fetch_live_context, s, use_alpaca, use_yf): s for s in missing_syms}
            for fut in as_completed(fmap):
                s = fmap[fut]
                try:
                    contexts[s] = fut.result()
                except Exception:
                    pass

    qualifying_candidates: List[Dict[str, Any]] = []
    scanned_summary: List[Dict[str, Any]] = []
    seen_candidate_syms = set()

    # B1. Evaluate Strategy Lab books across live movers + alert symbols
    for sym in all_syms_to_fetch:
        ctx = contexts.get(sym)
        if not ctx or ctx["sess"].empty or ctx["last"] <= 0:
            continue
        df = ctx["df"]
        sess = ctx["sess"]
        last_px = float(ctx["last"])
        vwap_val = float(ctx["vwap"])
        ema9_val = float(ctx["ema9"])
        sp = float(ctx["spread"])
        pc = float(ctx["prev_close"])

        # Evaluate Strategy Lab on latest bar + recent session bars (last 6 bars)
        chk = sl_mod.check_symbol(
            sym,
            df,
            prev_close=pc,
            cash=500.0,
            max_risk=10.0,
            include_extras=False,
            bid=ctx["raw_bid"],
            ask=ctx["raw_ask"],
            run_jev=False,
        )
        # If latest bar didn't fire, check if any bar in the last 8 bars fired and setup is still active near entry
        if not chk.get("qualifies_any_tier", chk.get("qualifies")) and len(sess) >= 5:
            for back_i in range(2, min(10, len(sess) - 2)):
                sub_df = df[df.index <= sess.index[-back_i]]
                sub_chk = sl_mod.check_symbol(
                    sym,
                    sub_df,
                    prev_close=pc,
                    cash=500.0,
                    max_risk=10.0,
                    include_extras=False,
                    bid=ctx["raw_bid"],
                    ask=ctx["raw_ask"],
                    run_jev=False,
                )
                if sub_chk.get("qualifies_any_tier", sub_chk.get("qualifies")):
                    ent_lim = float(sub_chk.get("entry_limit") or 0.0)
                    stp = float(sub_chk.get("stop") or 0.0)
                    rps_sub = max(ent_lim - stp, 0.01)
                    if last_px > stp and last_px >= vwap_val and abs(last_px - ent_lim) <= 0.75 * rps_sub:
                        chk = sub_chk
                        break

        if chk.get("qualifies_any_tier", chk.get("qualifies")):
            # Verify JEV & Dilution
            dil_info = dil_mod.check(sym)
            if str(dil_info.get("risk", "low")).lower() == "high":
                continue
            sec_sum, _ = jev_client.summarize_sec_filings(sym, dil_info)
            chg_pct = round((last_px / max(pc, 0.01) - 1.0) * 100.0, 2)
            jev_res = jev_client.evaluate_setup_gate(
                sym,
                str(chk.get("book") or "FPB"),
                {"price": last_px, "change_pct": chg_pct, "rvol": 2.0, "spread_pct": round(sp / last_px * 100.0, 3), "regime": reg_info.get("regime", "neutral"), "qualifies": True},
                sec_filings_summary=sec_sum,
                auto_fetch_headlines=True,
            )
            if bool(jev_res.get("veto", False)):
                continue

            fill_entry = round(float(ctx["ask"] or last_px), 4)
            stop_px = round(float(chk["stop"]), 4)
            if fill_entry <= stop_px:
                continue
            # 2026-11-02 lab gates: entry-time cutoffs, BGF morning-only window, and chase cap vs the breakout trigger.
            try:
                _lar = json.load(open("/workspace/trading/strategy_lab.json")).get("adaptive_rules", {})
            except Exception:
                _lar = {}
            _bk = str(chk.get("book") or "")
            _hm = now_dt.strftime("%H:%M")
            _late_books = set(_lar.get("afternoon_only_books", ["POWER_HOUR_HOD", "AFT_2ND_LEG"]))
            _cut = str(_lar.get("no_new_entries_after_et", "15:15")) if _bk in _late_books else str(_lar.get("tier_no_new_entries_after_et", "14:45"))
            _cut = _mcal.close_relative_hm(_cut, now_dt)  # 2026-12-01: half day -> 12:15 / 11:45
            if _hm > _cut:
                continue
            if _bk == "BIG_GAINER_FLAG" and _hm > str(_lar.get("big_gainer_flag_window_end_et", "14:00")):
                continue
            if _bk in set(_lar.get("lab_chase_cap_books", [])):
                import re as _re
                _m = _re.search(r"(?:broke|ORH|above) (?:HOD )?\$?([\d.]+)", str(chk.get("reason") or ""))
                if _m:
                    _trig = float(_m.group(1))
                    if (fill_entry - _trig) / max(fill_entry - stop_px, 0.01) > float(_lar.get("lab_max_entry_above_trigger_r", 0.35)):
                        continue
            ts = compute_tier_sizing(fill_entry, stop_px)
            if any(ts[k]["qualifies"] for k in ("$100", "$200", "$500")):
                b_code = str(chk["book"])
                b_cfg = sl_mod.DEFAULT_BOOKS.get(b_code, {})
                cand = {
                    "symbol": sym,
                    "source": "strategy_lab",
                    "book": b_code,
                    "priority": int(b_cfg.get("priority", 2)),
                    "entry": fill_entry,
                    "stop": stop_px,
                    "target": round(fill_entry + float(b_cfg.get("partial_target_r", 2.0)) * (fill_entry - stop_px), 4),
                    "partial_target_r": float(b_cfg.get("partial_target_r", 2.0)),
                    "be_trigger_r": float(b_cfg.get("be_trigger_r", 1.2)),
                    "vwap": vwap_val,
                    "ema9": ema9_val,
                    "jev_veto": False,
                    "jev_p_take": jev_res.get("p_take"),
                    "tier_sizing": ts,
                    "reason": str(chk.get("reason") or f"{b_code} setup active"),
                }
                qualifying_candidates.append(cand)
                seen_candidate_syms.add(sym)
                scanned_summary.append(cand)

    # B2. Evaluate Today's Early-Momentum Alerts & Pre-Market Ideas
    _scan_alert_and_idea_setups(
        alert_ideas=alert_ideas,
        contexts=contexts,
        seen_candidate_syms=seen_candidate_syms,
        qualifying_candidates=qualifying_candidates,
        scanned_summary=scanned_summary,
        reg_info=reg_info,
    )

    # Sort candidates by priority then smallest extension from planned entry
    qualifying_candidates.sort(key=lambda c: (int(c.get("priority", 9)), float(c.get("dist_r", 0.0))))

    # 2026-11-09 research gates (research_2026-11-09.md, Rahul approved): paused books, ODP log-only,
    # watch-only risk multiplier, chase cap 0.15R past trigger, min stop 2% of price, no new longs after 12:00 ET.
    gate_skips: List[Dict[str, Any]] = []
    paper_log_only_signals: List[Dict[str, Any]] = []
    try:
        _r9 = json.load(open("/workspace/trading/strategy_lab.json")).get("adaptive_rules", {})
    except Exception:
        _r9 = {}
    _paused = set(_r9.get("paused_books", ["BIG_GAINER_FLAG", "FPB", "ORB_TRL", "VWAP_SPRING", "EMA9_SURF", "AFT_2ND_LEG", "MOM"]))
    _log_only = set(_r9.get("paper_log_only_books", ["ODP"]))
    _watch = dict(_r9.get("watch_only_books", {"HOD_COIL": 0.5, "HTF": 0.5, "POWER_HOUR_HOD": 0.5}))
    _chase_r = float(_r9.get("max_entry_above_trigger_r_all", 0.15))
    _min_stop_pct = float(_r9.get("min_stop_pct_of_price", 2.0)) / 100.0
    _long_cut = str(_r9.get("no_new_longs_after_et", "12:00"))
    _long_cut_exempt = set(_r9.get("no_new_longs_after_exempt_books", ["POWER_HOUR_HOD"]))
    _hm9 = now_dt.strftime("%H:%M")
    _gated: List[Dict[str, Any]] = []
    import re as _re9
    for c in qualifying_candidates:
        bk = str(c.get("book") or "")
        if bk in _paused:
            gate_skips.append({"symbol": c["symbol"], "book": bk, "why": "paused_book"})
            continue
        if bk in _log_only:
            paper_log_only_signals.append(c)
            continue
        if _half and _hm9 > _mcal.close_relative_hm("15:15", now_dt):
            gate_skips.append({"symbol": c["symbol"], "book": bk, "why": f"half day: no new entries after {_mcal.close_relative_hm('15:15', now_dt)} ET (13:00 close)"})
            continue
        if _hm9 > _long_cut and bk not in _long_cut_exempt:
            gate_skips.append({"symbol": c["symbol"], "book": bk, "why": f"no new longs after {_long_cut} ET"})
            continue
        ent = float(c["entry"]); stp = float(c["stop"])
        trig = c.get("trigger")
        if trig is None:
            _m9 = _re9.search(r"(?:broke|reclaimed|ORH|above|triggered) (?:HOD )?\$?([\d.]+\d)", str(c.get("reason") or ""))
            trig = float(_m9.group(1)) if _m9 else None
        if trig is not None and ent > stp:
            ext_r = (ent - float(trig)) / max(ent - stp, 0.01)
            c["entry_above_trigger_r"] = round(ext_r, 3)
            if ext_r > _chase_r:
                gate_skips.append({"symbol": c["symbol"], "book": bk, "why": f"entry {ext_r:.2f}R past trigger {float(trig):.2f} > {_chase_r}R"})
                continue
            # 2026-11-17 lab: UNFI HTF filled 0.38R BELOW its 52.78 trigger (failed break) and lost; skip entries that are back under the trigger.
            _below_r = float(_r9.get("max_entry_below_trigger_r", 0.10))
            if ext_r < -_below_r:
                gate_skips.append({"symbol": c["symbol"], "book": bk, "why": f"entry {ext_r:.2f}R below trigger {float(trig):.2f} (failed break)"})
                continue
        if ent > 0 and (ent - stp) / ent < _min_stop_pct:
            stp = round(ent * (1.0 - _min_stop_pct), 4)
            c["stop"] = stp
            c["target"] = round(ent + float(c.get("partial_target_r", 1.5)) * (ent - stp), 4)
            c["tier_sizing"] = compute_tier_sizing(ent, stp)
            c["reason"] = f"{c.get('reason', '')} [stop widened to 2% min: ${stp:.2f}]"
        c["risk_mult"] = float(_watch.get(bk, 1.0))
        if bk in _watch:
            c["reason"] = f"{c.get('reason', '')} [watch-only, {c['risk_mult']:.0%} size]"
        _gated.append(c)
    qualifying_candidates = _gated
    if paper_log_only_signals:
        try:
            _lp = PAPER_LOG_ONLY_CSV
            _new = not os.path.exists(_lp)
            with open(_lp, "a", newline="") as _f:
                _w = csv.writer(_f)
                if _new:
                    _w.writerow(["time", "book", "symbol", "entry", "stop", "target", "reason"])
                for c in paper_log_only_signals:
                    _w.writerow([now_str, c["book"], c["symbol"], c["entry"], c["stop"], c["target"], str(c.get("reason", ""))[:300]])
        except Exception:
            pass

    # Step C: Open qualifying trades in TIER_100, TIER_200, TIER_500
    opened_events: List[Dict[str, Any]] = []
    num_cands = len(qualifying_candidates)

    # 2026-11-02 fix: hard gate - no new tier entries after 14:45 ET (REPL opened at 15:52 bug)
    _hard_cut = _mcal.close_relative_hm("14:45", now_dt)  # 2026-12-01: 11:45 on half days
    if now_dt.strftime("%H:%M") > _hard_cut:
        qualifying_candidates = []

    for t_key in ACTIVE_TIER_KEYS:
        cfg = TIERS[t_key]
        tb = state["tiers"][t_key]
        tag = cfg["tag"]
        max_pos = int(cfg.get("max_positions", 3))

        # Check daily loss cap
        if float(tb.get("daily_realized_pnl", 0.0)) <= -float(cfg["daily_loss_cap"]) + 1e-6:
            continue

        open_list: List[Dict[str, Any]] = tb.setdefault("open_positions", [])
        open_syms = {str(p["symbol"]).upper() for p in open_list}
        closed_today_syms = {
            str(p["symbol"]).upper()
            for p in tb.get("closed_positions", [])
            if str(p.get("entry_time", "")).startswith(today_str)
        }

        for cand in qualifying_candidates:
            if len(open_list) >= max_pos:
                break
            sym = cand["symbol"]
            if sym in open_syms or sym in closed_today_syms:
                continue

            entry_px = float(cand["entry"])
            stop_px = float(cand["stop"])
            if entry_px > float(cfg["max_price"]):
                continue

            used_cash = sum(float(p.get("cost_usd", 0.0)) for p in open_list)
            total_equity = float(cfg["account"]) + float(tb.get("realized_pnl", 0.0))
            avail_cash = max(0.0, total_equity - used_cash)

            # Allocate up to 40% of tier account per slot so no single position hogs cash needed for subsequent slots (or 1 whole share if >40%)
            slot_cap = min(avail_cash, max(entry_px, round(float(cfg["account"]) * 0.40, 2)))

            sz = _single_tier_size(
                entry_px,
                stop_px,
                account=slot_cap,
                max_risk=float(cfg["max_risk"]) * float(cand.get("risk_mult", 1.0)),
                max_price=float(cfg["max_price"]),
                prefer_max_price=float(cfg["prefer_max_price"]),
            )
            sh = int(sz["shares"])
            if not sz["qualifies"] or sh < 1:
                continue

            strat_lbl = f"{cand['book']}_{tag}"
            pos_rec = {
                "id": f"{today_str}_{sym}_{strat_lbl}",
                "tier": t_key,
                "tier_label": cfg["label"],
                "strategy": cand["book"],
                "strategy_label": strat_lbl,
                "source": cand["source"],
                "symbol": sym,
                "qty": sh,
                "initial_qty": sh,
                "entry": entry_px,
                "initial_stop": stop_px,
                "stop": stop_px,
                "target": float(cand["target"]),
                "partial_target_r": float(cand["partial_target_r"]),
                "be_trigger_r": float(cand["be_trigger_r"]),
                "cost_usd": float(sz["cost_usd"]),
                "risk_usd": float(sz["risk_usd"]),
                "risk_per_share": float(sz["risk_per_share"]),
                "entry_time": now_str,
                "highest_price": entry_px,
                "last_price": entry_px,
                "mfe_r": 0.0,
                "unrealized_pnl": 0.0,
                "bars_held": 0,
                "moved_to_be": False,
                "scaled_partial": False,
                "reason": cand["reason"],
            }
            open_list.append(pos_rec)
            open_syms.add(sym)

            ev = {
                "time": now_str,
                "tier": t_key,
                "tier_label": cfg["label"],
                "strategy": strat_lbl,
                "symbol": sym,
                "event": "OPEN",
                "side": "buy",
                "qty": sh,
                "price": entry_px,
                "stop": stop_px,
                "target": float(cand["target"]),
                "cost_usd": float(sz["cost_usd"]),
                "risk_usd": float(sz["risk_usd"]),
                "r_multiple": 0.0,
                "realized_pnl": 0.0,
                "tier_realized_pnl": float(tb.get("realized_pnl", 0.0)),
                "reason": f"{cand['reason']} ({cfg['label']} tier: {sh} sh @ ${entry_px:.2f}, cost ${sz['cost_usd']:.2f}, risk ${sz['risk_usd']:.2f})",
            }
            append_tier_trade(ev, csv_path=trades_csv)
            mirror_paper_trade(
                now_str, strat_lbl, sym, "buy", sh, entry_px, stop_px, None,
                ev["reason"], float(tb.get("realized_pnl", 0.0)), paper_csv=paper_csv,
            )
            opened_events.append(ev)

    save_tier_books(state, books_path)

    # 2026-11-09: new paper-only gap books (GAP_FADE_SHORT, EARNINGS_GAP_LONG) at 1% risk; never breaks run_tiers.
    gap_books_result: Dict[str, Any] = {}
    try:
        from . import gap_books as _gb
        gap_books_result = _gb.run_gap_books(now_dt=now_dt, use_alpaca=use_alpaca, trades_csv=trades_csv)
    except Exception as _e:
        gap_books_result = {"error": f"{type(_e).__name__}: {_e}"}

    tier_pnl_summary: Dict[str, Any] = {}
    open_positions_by_tier: Dict[str, List[Dict[str, Any]]] = {}
    for t_key in ACTIVE_TIER_KEYS:
        cfg = TIERS[t_key]
        tb = state["tiers"][t_key]
        lbl = cfg["label"]
        open_pos = tb.get("open_positions", [])
        unreal = round(sum(float(p.get("unrealized_pnl", 0.0)) for p in open_pos), 2)
        real_pnl = round(float(tb.get("realized_pnl", 0.0)), 2)
        used_cash = round(sum(float(p.get("cost_usd", 0.0)) for p in open_pos), 2)
        open_risk = round(sum(max(0.0, (float(p["entry"]) - float(p["stop"])) * int(p["qty"])) for p in open_pos), 2)
        equity = round(float(cfg["account"]) + real_pnl + unreal, 2)
        open_positions_by_tier[lbl] = open_pos
        tier_pnl_summary[lbl] = {
            "tier": t_key,
            "starting_equity": cfg["account"],
            "current_equity": equity,
            "realized_pnl": real_pnl,
            "daily_realized_pnl": round(float(tb.get("daily_realized_pnl", 0.0)), 2),
            "unrealized_pnl": unreal,
            "total_pnl": round(real_pnl + unreal, 2),
            "open_count": len(open_pos),
            "closed_count": len(tb.get("closed_positions", [])),
            "deployed_cash": used_cash,
            "available_cash": round(float(cfg["account"]) + real_pnl - used_cash, 2),
            "open_risk_usd": open_risk,
            "max_risk_per_trade": cfg["max_risk"],
            "daily_loss_cap": cfg["daily_loss_cap"],
        }

    return {
        "as_of": now_dt.isoformat(),
        "regime": reg_info.get("regime", "neutral"),
        "backfilled_usar_odp": backfilled_usar,
        "opened": opened_events,
        "scaled": scaled_events,
        "closed": closed_events,
        "open_positions": open_positions_by_tier,
        "tier_pnl": tier_pnl_summary,
        "gap_books": gap_books_result,
        "gate_skips": gate_skips,
        "paper_log_only_signals": [{"symbol": c["symbol"], "book": c["book"], "entry": c["entry"], "stop": c["stop"]} for c in paper_log_only_signals],
        "qualifying_candidates_count": len(qualifying_candidates),
        "qualifying_candidates": [
            {
                "symbol": c["symbol"],
                "book": c["book"],
                "source": c["source"],
                "entry": c["entry"],
                "stop": c["stop"],
                "target": c["target"],
                "vwap": c["vwap"],
                "tier_sizing": c["tier_sizing"],
                "reason": c["reason"],
            }
            for c in qualifying_candidates
        ],
    }
