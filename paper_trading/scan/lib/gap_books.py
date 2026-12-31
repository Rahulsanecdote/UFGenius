"""PAPER-ONLY gap books (added 2026-11-09 per /workspace/trading/research_2026-11-09.md, Rahul approved).

GAP_FADE_SHORT    : universe = today's gap-ups >=4% (open vs prior close), price $4.50-600, 20d avg $vol >= $5M;
                    top 5 by first-15-min volume / 20d ADV. Sell-stop at 15-min OR low - $0.01 (valid 09:45-12:00),
                    stop OR high + $0.01, exit 2R target or 15:50. Risk 0.4-10% of price; round-trip cost <= 0.35R.
EARNINGS_GAP_LONG : same gap universe + overnight earnings headline (Alpaca news, prior 15:00 ET -> 09:30 ET);
                    top N by first-15-min dollar volume (egc_top_n, default 8; 2026-11-09 lab).
                    Buy-stop at 15-min OR high + $0.01 (valid 09:45-11:00), stop OR low - $0.01, exit 2R or 15:50.
Both: 1% risk per tier ($1/$2/$5), whole shares, max 1 trade per symbol per book per day, skip if price is
>0.15R past the trigger, fills use 1-spread slippage. Never sends orders anywhere; logs to tier_trades.csv.
"""
from __future__ import annotations

import json
import math
import os
import re
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

import requests

from .bars import ET
from . import market_calendar as _mcal  # 2026-12-01: NYSE holidays / half days
from .data import alpaca_headers

TRADING_DIR = "/workspace/trading"
STATE_JSON = os.path.join(TRADING_DIR, "gap_books.json")
TIER_TRADES_CSV = os.path.join(TRADING_DIR, "tier_trades.csv")
DATA = "https://data.alpaca.markets"
EARN_RE = re.compile(r"earnings|results|quarter|\bQ[1-4]\b|EPS|revenue|guidance|reports|beats|misses|outlook", re.I)

TIERS = {"TIER_100": (100.0, "100", 4.00), "TIER_200": (200.0, "200", 8.00), "TIER_500": (500.0, "500", 20.00)}
RISK_PCT = 0.01
PARAMS = {
    "min_gap_pct": 4.0, "min_price": 4.5, "max_price": 600.0, "min_avg_dollar_vol": 5e6,
    "fade_top_n_rvol": 5, "fade_window": ("09:45", "12:00"), "egc_window": ("09:45", "11:00"),
    # 2026-11-09 lab: cap EARNINGS_GAP_LONG to top N by first-15-min dollar volume.
    # Backtest Jul6-Nov6 gappers (rank universe then breakout, costs): uncapped n=173 +0.027R PF1.10
    # (TR +0.028 / OOS +0.025); N=8 early_dollar n=137 +0.040R PF1.15 (TR +0.037 / OOS +0.046);
    # N=3/5 early_dollar and all rvol15 caps lost the edge. Max simultaneous open risk: 8R vs 9R uncapped.
    "egc_top_n": 8, "egc_rank": "early_dollar",
    "target_r": 2.0, "eod_exit": "15:50", "max_chase_r": 0.15, "min_risk_pct": 0.4, "max_risk_pct": 10.0,
    "max_cost_r": 0.35,
}


def _per_side(px: float) -> float:
    px = abs(px)
    return max(0.005, px * 0.0015) + px * 0.0005


def _get(url: str, params: Dict[str, Any], timeout: int = 20) -> Dict[str, Any]:
    h = alpaca_headers()
    if not h:
        return {}
    for _ in range(3):
        try:
            r = requests.get(url, headers=h, params=params, timeout=timeout)
            if r.status_code == 200:
                return r.json() or {}
        except Exception:
            pass
    return {}


def _multi_bars(syms: List[str], tf: str, start_iso: str, end_iso: Optional[str] = None) -> Dict[str, List[Dict[str, Any]]]:
    out: Dict[str, List[Dict[str, Any]]] = {}
    for k in range(0, len(syms), 100):
        tok = None
        while True:
            p = {"symbols": ",".join(syms[k:k + 100]), "timeframe": tf, "start": start_iso, "limit": 10000, "feed": "sip"}
            if end_iso:
                p["end"] = end_iso
            if tok:
                p["page_token"] = tok
            j = _get(f"{DATA}/v2/stocks/bars", p)
            for s, b in (j.get("bars") or {}).items():
                out.setdefault(s, []).extend(b)
            tok = j.get("next_page_token")
            if not tok:
                break
    return out


def _et(ts: str) -> datetime:
    return datetime.fromisoformat(ts.replace("Z", "+00:00")).astimezone(ET)


def _load_state(today: str) -> Dict[str, Any]:
    st: Dict[str, Any] = {}
    if os.path.exists(STATE_JSON):
        try:
            st = json.load(open(STATE_JSON))
        except Exception:
            st = {}
    st.setdefault("books", {})
    for b in ("GAP_FADE_SHORT", "EARNINGS_GAP_LONG"):
        bk = st["books"].setdefault(b, {})
        for t in TIERS:
            tb = bk.setdefault(t, {"realized_pnl": 0.0, "daily_realized_pnl": 0.0, "open": [], "closed": []})
            if st.get("date") != today:
                tb["daily_realized_pnl"] = 0.0
    if st.get("date") != today:
        st["traded_today"] = {}
        st["date"] = today
    st.setdefault("traded_today", {})
    return st


def _save_state(st: Dict[str, Any]) -> None:
    tmp = STATE_JSON + ".tmp"
    json.dump(st, open(tmp, "w"), indent=2)
    os.replace(tmp, STATE_JSON)


def _append(row: Dict[str, Any], trades_csv: str) -> None:
    from .tiers import append_tier_trade
    append_tier_trade(row, csv_path=trades_csv)


def _universe(now_dt: datetime, use_alpaca: bool) -> List[Dict[str, Any]]:
    syms: List[str] = []
    if use_alpaca:
        try:
            from .alpaca_data import fetch_alpaca_movers, is_common_stock
            for m in fetch_alpaca_movers(top=50):
                s = str(m.get("symbol") or "").upper()
                if s and is_common_stock(s) and s not in syms:
                    syms.append(s)
        except Exception:
            pass
    try:
        fm = json.load(open("/workspace/scan/fallback_movers_latest.json"))
        for m in fm.get("movers") or []:
            s = str(m.get("symbol") or "").upper()
            if s and s not in syms:
                syms.append(s)
    except Exception:
        pass
    if not syms:
        return []
    today = now_dt.strftime("%Y-%m-%d")
    start_d = (now_dt - timedelta(days=45)).astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    daily = _multi_bars(syms, "1Day", start_d)
    sess_start = now_dt.replace(hour=9, minute=30, second=0, microsecond=0).astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    intr = _multi_bars(syms, "5Min", sess_start)
    out = []
    for s in syms:
        d = [b for b in daily.get(s, []) if _et(b["t"]).strftime("%Y-%m-%d") < today]
        bars = [b for b in intr.get(s, []) if 570 <= _et(b["t"]).hour * 60 + _et(b["t"]).minute < 960]
        if len(d) < 20 or len(bars) < 3:
            continue
        pc = float(d[-1]["c"])
        o = float(bars[0]["o"])
        gap = (o / pc - 1.0) * 100.0 if pc > 0 else 0.0
        adv = sum(float(x["v"]) for x in d[-20:]) / 20.0
        adollar = sum(float(x["v"]) * float(x["c"]) for x in d[-20:]) / 20.0
        if gap < PARAMS["min_gap_pct"] or not (PARAMS["min_price"] <= o <= PARAMS["max_price"]) or adollar < PARAMS["min_avg_dollar_vol"]:
            continue
        rvol15 = sum(float(x["v"]) for x in bars[:3]) / max(adv, 1.0)
        early_d = sum(float(x["v"]) * (float(x["h"]) + float(x["l"]) + float(x["c"])) / 3.0 for x in bars[:3])
        out.append({"symbol": s, "pc": pc, "open": o, "gap": round(gap, 2), "adv": adv, "adollar": adollar,
                    "rvol15": round(rvol15, 3), "early_dollar": round(early_d, 2), "bars": bars})
    return out


def _earnings_syms(cands: List[Dict[str, Any]], now_dt: datetime) -> set:
    if not cands:
        return set()
    # 2026-12-01: previous NYSE session (skips holidays, e.g. Fri after Thanksgiving -> Wed).
    _pd = _mcal.previous_trading_day(now_dt)
    prev = now_dt.replace(year=_pd.year, month=_pd.month, day=_pd.day)
    start = prev.replace(hour=15, minute=0, second=0, microsecond=0).astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    end = now_dt.replace(hour=9, minute=30, second=0, microsecond=0).astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    syms = [c["symbol"] for c in cands]
    hits = set()
    tok = None
    for _ in range(5):
        p = {"symbols": ",".join(syms), "start": start, "end": end, "limit": 50, "include_content": "false"}
        if tok:
            p["page_token"] = tok
        j = _get(f"{DATA}/v1beta1/news", p)
        for n in j.get("news") or []:
            if EARN_RE.search(str(n.get("headline") or "")):
                for s in n.get("symbols") or []:
                    if s in syms:
                        hits.add(s)
        tok = j.get("next_page_token")
        if not tok:
            break
    return hits


def _manage(st: Dict[str, Any], now_dt: datetime, trades_csv: str, bars_by_sym: Dict[str, List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
    events = []
    now_str = now_dt.strftime("%Y-%m-%d %H:%M")
    hm = now_dt.strftime("%H:%M")
    _eod = _mcal.close_relative_hm(PARAMS["eod_exit"], now_dt)  # 15:50 -> 12:50 on half days
    need = sorted({p["symbol"] for b in st["books"].values() for tb in b.values() for p in tb["open"] if p["symbol"] not in bars_by_sym})
    if need:
        start = now_dt.replace(hour=9, minute=30, second=0, microsecond=0).astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        bars_by_sym.update(_multi_bars(need, "5Min", start))
    for book, tiers in st["books"].items():
        for t_key, tb in tiers.items():
            keep = []
            for p in tb["open"]:
                bars = [b for b in bars_by_sym.get(p["symbol"], []) if _et(b["t"]) > datetime.fromisoformat(p["entry_time_iso"])]
                side = p["side"]
                entry, stop, tgt, qty = p["entry"], p["stop"], p["target"], p["qty"]
                rps = abs(entry - stop)
                exit_px = None
                why = ""
                for b in bars:
                    hi, lo = float(b["h"]), float(b["l"])
                    if side == "long":
                        if lo <= stop:
                            exit_px, why = stop - _per_side(stop), f"stop_hit at ${stop:.2f}"
                            break
                        if hi >= tgt:
                            exit_px, why = tgt - _per_side(tgt), f"2R target ${tgt:.2f}"
                            break
                    else:
                        if hi >= stop:
                            exit_px, why = stop + _per_side(stop), f"stop_hit at ${stop:.2f}"
                            break
                        if lo <= tgt:
                            exit_px, why = tgt + _per_side(tgt), f"2R target ${tgt:.2f}"
                            break
                if exit_px is None and hm >= _eod and bars:
                    lc = float(bars[-1]["c"])
                    exit_px = lc - _per_side(lc) if side == "long" else lc + _per_side(lc)
                    why = f"EOD >= {_eod} ET exit" + (" (half day)" if _eod != PARAMS["eod_exit"] else "")
                if exit_px is None:
                    keep.append(p)
                    continue
                pnl = round(((exit_px - entry) if side == "long" else (entry - exit_px)) * qty, 2)
                r = round(((exit_px - entry) if side == "long" else (entry - exit_px)) / rps, 2)
                tb["realized_pnl"] = round(tb["realized_pnl"] + pnl, 2)
                tb["daily_realized_pnl"] = round(tb["daily_realized_pnl"] + pnl, 2)
                ev = {"time": now_str, "tier": t_key, "strategy": p["strategy_label"], "symbol": p["symbol"], "event": "CLOSE",
                      "side": "sell" if side == "long" else "buy_to_cover", "qty": qty, "price": round(exit_px, 4), "stop": stop,
                      "r_multiple": r, "realized_pnl": pnl, "tier_realized_pnl": tb["realized_pnl"],
                      "reason": f"PAPER-ONLY {book}: {why} (filled ${exit_px:.4f} w/ 1-spread slippage)"}
                _append(ev, trades_csv)
                p.update(exit_price=round(exit_px, 4), exit_time=now_str, r_multiple=r, realized_pnl=pnl)
                tb["closed"].append(p)
                events.append(ev)
            tb["open"] = keep
    return events


def _open(st, book, side, c, trig, stop, fill_bar_t, last_px, now_dt, trades_csv, opened):
    now_str = now_dt.strftime("%Y-%m-%d %H:%M")
    rps = abs(trig - stop)
    if rps <= 0 or not (PARAMS["min_risk_pct"] <= rps / trig * 100 <= PARAMS["max_risk_pct"]):
        return
    if 2 * _per_side(trig) > PARAMS["max_cost_r"] * rps:
        return
    # chase cap: current price must still be within 0.15R of the trigger (in the trade direction) and not past the stop
    ext = (last_px - trig) / rps if side == "long" else (trig - last_px) / rps
    if ext > PARAMS["max_chase_r"]:
        return
    if (side == "long" and last_px <= stop) or (side == "short" and last_px >= stop):
        return
    # resting stop-order fill at trigger, or the worse current price, plus 1 spread-side slippage
    entry = (max(trig, last_px) + _per_side(trig)) if side == "long" else (min(trig, last_px) - _per_side(trig))
    rps = abs(entry - stop)
    target = entry + PARAMS["target_r"] * rps if side == "long" else entry - PARAMS["target_r"] * rps
    for t_key, (acct, tag, cap) in TIERS.items():
        tb = st["books"][book][t_key]
        if tb["daily_realized_pnl"] <= -cap * 0.5:
            continue
        risk_d = (acct + tb["realized_pnl"]) * RISK_PCT
        qty = int(math.floor(risk_d / rps))
        qty = min(qty, int((acct * 0.40) // entry))
        if qty < 1:
            continue
        lbl = f"{book}_{tag}"
        pos = {"symbol": c["symbol"], "side": side, "qty": qty, "entry": round(entry, 4), "stop": round(stop, 4),
               "target": round(target, 4), "strategy_label": lbl, "entry_time": now_str,
               "entry_time_iso": max(now_dt, _et(fill_bar_t)).isoformat(), "gap": c["gap"], "rvol15": c["rvol15"]}
        tb["open"].append(pos)
        ev = {"time": now_str, "tier": t_key, "strategy": lbl, "symbol": c["symbol"], "event": "OPEN",
              "side": "buy" if side == "long" else "sell_short", "qty": qty, "price": round(entry, 4), "stop": round(stop, 4),
              "r_multiple": 0.0, "realized_pnl": 0.0, "tier_realized_pnl": tb["realized_pnl"],
              "reason": (f"PAPER-ONLY {book} (1% risk): gap +{c['gap']:.1f}%, rvol15 {c['rvol15']:.2f}, "
                         f"{'buy-stop ORH' if side == 'long' else 'sell-stop ORL'} {trig:.2f}, stop {stop:.2f}, 2R target {target:.2f} "
                         f"({qty} sh, risk ${qty * rps:.2f})")}
        _append(ev, trades_csv)
        opened.append(ev)
    st["traded_today"].setdefault(book, []).append(c["symbol"])


def run_gap_books(now_dt: Optional[datetime] = None, use_alpaca: bool = True, trades_csv: str = TIER_TRADES_CSV, dry_run: bool = False) -> Dict[str, Any]:
    now_dt = now_dt or datetime.now(ET)
    if now_dt.tzinfo is None:
        now_dt = now_dt.replace(tzinfo=ET)
    today = now_dt.strftime("%Y-%m-%d")
    hm = now_dt.strftime("%H:%M")
    st = _load_state(today)
    res: Dict[str, Any] = {"as_of": now_dt.isoformat(), "opened": [], "closed": [], "universe": [], "earnings_syms": []}
    if not _mcal.is_trading_day(now_dt):
        res["note"] = "market closed (%s)" % (_mcal.holiday_name(now_dt) or "weekend")
        return res
    _close_hm = _mcal.close_hm(now_dt) or "16:00"
    if hm < "09:30" or hm > _mcal.close_relative_hm("16:05", now_dt):
        res["note"] = "outside RTH"
        return res
    # 2026-12-01: entry windows end no later than 30 min before the close (half day: 12:30).
    _fade_end = _mcal.cap_hm(PARAMS["fade_window"][1], now_dt, 30)
    _egc_end = _mcal.cap_hm(PARAMS["egc_window"][1], now_dt, 30)
    if _close_hm != "16:00":
        res["half_day"] = True
    cands: List[Dict[str, Any]] = []
    bars_by_sym: Dict[str, List[Dict[str, Any]]] = {}
    if hm >= "09:45" and hm <= _fade_end:
        cands = _universe(now_dt, use_alpaca)
        bars_by_sym = {c["symbol"]: c["bars"] for c in cands}
    res["closed"] = _manage(st, now_dt, trades_csv if not dry_run else os.devnull, bars_by_sym)
    res["universe"] = [{k: c[k] for k in ("symbol", "gap", "rvol15")} for c in cands]
    if cands:
        traded = st["traded_today"]
        # GAP_FADE_SHORT: top 5 by rvol15
        if PARAMS["fade_window"][0] <= hm <= _fade_end:
            for c in sorted(cands, key=lambda x: -x["rvol15"])[: PARAMS["fade_top_n_rvol"]]:
                if c["symbol"] in traded.get("GAP_FADE_SHORT", []):
                    continue
                b = c["bars"]
                orh = max(float(x["h"]) for x in b[:3]); orl = min(float(x["l"]) for x in b[:3])
                trig = round(orl - 0.01, 4); stop = round(orh + 0.01, 4)
                brk = next((x for x in b[3:] if float(x["l"]) <= trig), None)
                if brk:
                    _open(st, "GAP_FADE_SHORT", "short", c, trig, stop, brk["t"], float(b[-1]["c"]), now_dt, trades_csv if not dry_run else os.devnull, res["opened"])
        # EARNINGS_GAP_LONG: rank earn names by first-15-min dollar volume, take top egc_top_n
        if PARAMS["egc_window"][0] <= hm <= _egc_end:
            earn = _earnings_syms(cands, now_dt)
            res["earnings_syms"] = sorted(earn)
            earn_cands = [c for c in cands if c["symbol"] in earn]
            rank_key = PARAMS.get("egc_rank", "early_dollar")
            earn_cands = sorted(earn_cands, key=lambda x: -float(x.get(rank_key) or x.get("rvol15") or 0.0))
            top_n = int(PARAMS.get("egc_top_n") or 0)
            if top_n > 0:
                earn_cands = earn_cands[:top_n]
            res["egc_watch"] = [c["symbol"] for c in earn_cands]
            for c in earn_cands:
                if c["symbol"] in traded.get("EARNINGS_GAP_LONG", []):
                    continue
                b = c["bars"]
                orh = max(float(x["h"]) for x in b[:3]); orl = min(float(x["l"]) for x in b[:3])
                trig = round(orh + 0.01, 4); stop = round(orl - 0.01, 4)
                brk = next((x for x in b[3:] if float(x["h"]) >= trig), None)
                if brk:
                    _open(st, "EARNINGS_GAP_LONG", "long", c, trig, stop, brk["t"], float(b[-1]["c"]), now_dt, trades_csv if not dry_run else os.devnull, res["opened"])
    if not dry_run:
        _save_state(st)
    res["open_positions"] = {b: {t: tb["open"] for t, tb in v.items()} for b, v in st["books"].items()}
    return res


if __name__ == "__main__":
    import sys
    print(json.dumps(run_gap_books(dry_run="--dry-run" in sys.argv), indent=1, default=str)[:4000])
