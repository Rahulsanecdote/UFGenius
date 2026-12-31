"""2026-12-01 outside-review plan for the PAPER penny runner (Rahul: "Yes, apply the whole plan").

PAPER ONLY. LIVE_TRADING_ENABLED stays False; nothing here places orders. Pure helpers used by penny_runner.py:
  * size_shares      - risk-based sizing: floor(0.5% equity / (entry - stop)), never > 1% risk, <= 25% of equity,
                       <= 1% of the stock's last-5-minute $ volume; skip when whole shares can't fit.
  * universe_check   - exchange-listed, prior close $1-$10, gap >= 15%, premarket $ volume >= $1M.
  * get_quote / premarket - live bid/ask/size (Alpaca if keys exist, else nasdaq.com real-time quote, sanity-checked)
                       and premarket share volume (nasdaq.com extended-trading). Unavailable -> fail closed.
  * vetoes           - hard vetoes (halt feed, SEC tender/deal, S-1/F-1/424B in 30d, S-3/F-3 shelf on file,
                       ATM, warrants, reverse split 90d) + 'unchecked' list + flag-only notes.
  * pessimistic fills (ask + size cost, limit exits only on trade-through, stops at bid minus half spread,
                       sale fees) with a price-band spread PROXY when no quote exists.
  * loss limits      - weekly -3R stop, program stop at 15% drawdown from the book's peak.
  * log_signal       - CSV of every penny book signal with bid/ask/size and signal-to-fill time.
"""
from __future__ import annotations
import csv, json, math, os, re, time
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")
LIVE_TRADING_ENABLED = False
ADOPTED = "2026-12-01"

CFG: Dict[str, Any] = dict(
    # sizing
    risk_pct=0.005, max_risk_pct=0.01, max_pos_pct=0.25, max_dv5_pct=0.01,
    # universe
    pc_min=1.0, pc_max=10.0, gap_min=0.15, pm_dollar_min=1_000_000, max_spread_pct=0.01,
    # loss limits
    weekly_stop_r=-3.0, program_dd=0.15,
    # vetoes
    offering_days=30, shelf_days=3 * 365, atm_days=365, rsplit_days=90,
    # fills / costs
    size_cost_bps=5.0,                       # flat "cost for size" added to the ask (orders are tiny vs 5-min $ volume)
    sec_fee_per_dollar=27.80 / 1_000_000,     # Section 31 fee on sales - conservative assumption, verify current rate
    taf_per_share=0.000166, taf_max=8.30,     # FINRA TAF on sales - conservative assumption, verify current rate
    late_frac=1 / 6,                          # "entries 10 s late" proxy on 1-min bars: +1/6 of (bar high - entry ref)
    quote_max_age_sec=120,
)
SIGNAL_LOG = "/workspace/trading/penny_signal_log.csv"
CACHE_DIR = "/workspace/trading/penny_review_cache"
SIGNAL_FIELDS = ["logged_at", "symbol", "setup", "signal_bar", "signal_px", "stop", "last_px", "prior_close", "open_gap_pct",
                 "quote_source", "bid", "ask", "bid_size", "ask_size", "spread_pct", "quote_ok", "quote_note",
                 "pm_volume", "pm_dollar_est", "dv5", "halt_feed_ok", "halt_reason", "universe_ok", "vetoes", "unchecked",
                 "flags", "decision", "tiers", "qty_by_tier", "fill_px", "signal_to_fill_sec", "source"]


# ---------------------------------------------------------------- ticks / rounding
def tick(px: float) -> float:
    return 0.01 if px >= 1.0 else 0.0001


def round_up_tick(px: float) -> float:
    t = tick(px)
    return round(math.ceil(round(px / t, 6)) * t, 4)


def round_down_tick(px: float) -> float:
    t = tick(px)
    return round(math.floor(round(px / t, 6)) * t, 4)


def cents(x: float) -> float:
    return round(float(x) + 0.0, 2)


# ---------------------------------------------------------------- spreads / fills
def spread_proxy_pct(px: float) -> float:
    """Quoted-spread PROXY when no quote exists (fraction of price). From the review's SEC figures: stocks under $100M
    market cap had median quoted spreads 1.75%-2.64%; names trading <= 50K sh/day 2.34%. Labelled 'proxy' everywhere."""
    if px < 1.0:
        return 0.0264
    if px < 3.0:
        return 0.0234
    if px < 10.0:
        return 0.0175
    return 0.0100


def half_spread(px: float, spread_pct: Optional[float] = None, mult: float = 1.0) -> float:
    sp = spread_pct if (spread_pct is not None and spread_pct > 0) else spread_proxy_pct(px)
    return sp / 2.0 * mult


def entry_from_ref(ref: float, hs: float, size_cost_bps: Optional[float] = None) -> float:
    """Buy at the ask (ref + half spread) plus a size cost, rounded UP to the tick. Never capped at the bar high."""
    sc = CFG["size_cost_bps"] if size_cost_bps is None else size_cost_bps
    return round_up_tick(ref * (1 + hs) * (1 + sc / 1e4))


def entry_from_quote(ask: float, size_cost_bps: Optional[float] = None) -> float:
    sc = CFG["size_cost_bps"] if size_cost_bps is None else size_cost_bps
    return round_up_tick(ask * (1 + sc / 1e4))


def stop_fill(stop: float, o: float, hs: float) -> float:
    """Stop hit: next trade (the stop, or the open if the bar/reopen gapped through it) at the bid = minus half spread.
    Not floored at the bar low (the bid can sit under the printed low). LULD reopen = the open of the bar after the gap."""
    return round_down_tick(min(float(stop), float(o)) * (1 - hs))


def market_sell(px: float, hs: float) -> float:
    return round_down_tick(float(px) * (1 - hs))


def limit_price(entry: float, lvl: float) -> float:
    return round_up_tick(entry * (1 + lvl))


def limit_filled(limit_px: float, bar_high: float, bar_vol: Optional[float] = None) -> bool:
    """Resting sell limit fills only if the bar trades THROUGH it by one tick with volume (1-min bar proxy)."""
    if bar_vol is not None and not bar_vol > 0:
        return False
    return float(bar_high) >= limit_px + tick(limit_px) - 1e-12


def sale_fees(proceeds: float, shares: int) -> float:
    f = proceeds * CFG["sec_fee_per_dollar"] + min(shares * CFG["taf_per_share"], CFG["taf_max"])
    return math.ceil(f * 100 - 1e-9) / 100.0 if f > 0 else 0.0


# ---------------------------------------------------------------- sizing
def size_shares(equity: float, entry: float, stop: float, dv5: Optional[float] = None,
                risk_pct: Optional[float] = None) -> Tuple[int, str, Dict[str, Any]]:
    """-> (shares, reason, info). reason '' when shares >= 1. 0.5% risk rounded down; if that is 0 shares, ONE share is
    allowed only if it risks <= 1%; capped at 25% of equity and 1% of the last-5-min $ volume."""
    rp = CFG["risk_pct"] if risk_pct is None else risk_pct
    rps = float(entry) - float(stop)
    info: Dict[str, Any] = {"equity": round(equity, 2), "risk_target": round(rp * equity, 4), "rps": round(rps, 4)}
    if rps <= 0 or equity <= 0 or entry <= 0:
        return 0, "skip: entry not above stop", info
    q = int(math.floor(rp * equity / rps + 1e-9))
    if q < 1:
        if rps <= CFG["max_risk_pct"] * equity:
            q = 1
        else:
            return 0, f"skip: 1 share risks {rps / equity:.2%} of equity (> {CFG['max_risk_pct']:.0%})", info
    cap_pos = int(math.floor(CFG["max_pos_pct"] * equity / entry + 1e-9))
    q2 = min(q, cap_pos)
    why = ""
    if dv5 is not None:
        cap_dv = int(math.floor(CFG["max_dv5_pct"] * float(dv5) / entry + 1e-9))
        info["cap_dv5"] = cap_dv
        q2 = min(q2, cap_dv)
    else:
        info["dv5"] = "unknown"
    info.update(cap_pos=cap_pos, qty=q2)
    if q2 < 1:
        why = ("skip: 25% position cap allows 0 shares" if cap_pos < 1 else "skip: 1% of 5-min $ volume allows 0 shares")
        return 0, why, info
    info["risk_dollars"] = round(q2 * rps, 4); info["risk_pct"] = round(q2 * rps / equity, 5)
    info["pos_pct"] = round(q2 * entry / equity, 4)
    return q2, "", info


# ---------------------------------------------------------------- universe
def universe_check(pc: Optional[float], open_gap: Optional[float], pm_dollar: Optional[float],
                   listed: Optional[bool] = True) -> Tuple[bool, List[str], List[str]]:
    """-> (ok, fails, unchecked). Unchecked items fail closed for entries."""
    fails, unk = [], []
    if listed is False:
        fails.append("not exchange-listed")
    elif listed is None:
        unk.append("listing")
    if pc is None:
        unk.append("prior close")
    elif not (CFG["pc_min"] <= pc <= CFG["pc_max"]):
        fails.append(f"prior close ${pc:.2f} outside ${CFG['pc_min']:.0f}-${CFG['pc_max']:.0f}")
    if open_gap is None:
        unk.append("gap")
    elif open_gap < CFG["gap_min"]:
        fails.append(f"gap {open_gap:+.0%} < +{CFG['gap_min']:.0%}")
    if pm_dollar is None:
        unk.append("premarket $ volume")
    elif pm_dollar < CFG["pm_dollar_min"]:
        fails.append(f"premarket $ volume ~${pm_dollar:,.0f} < ${CFG['pm_dollar_min']:,.0f}")
    return (not fails and not unk), fails, unk


# ---------------------------------------------------------------- live data (best effort, never raises)
_HDR = {"User-Agent": "Mozilla/5.0", "Accept": "application/json"}


def _num(s) -> Optional[float]:
    try:
        v = float(str(s).replace("$", "").replace(",", "").strip())
        return v if v == v else None
    except Exception:
        return None


def _sane(q: Dict[str, Any]) -> Tuple[bool, str]:
    b, a, l = q.get("bid"), q.get("ask"), q.get("last")
    if not b or not a or b <= 0 or a <= 0:
        return False, "no bid/ask"
    if a <= b:
        return False, f"crossed/locked quote {b}/{a}"
    if l and not (b * 0.97 <= l <= a * 1.03):
        return False, f"last {l} outside quote {b}/{a}"
    return True, ""


def get_quote(sym: str, timeout: float = 6.0, fetch=None) -> Dict[str, Any]:
    """Live quote for the spread gate + log. Order: Alpaca (if keys configured; IEX feed) -> nasdaq.com real-time quote.
    Every quote is sanity-checked; 'quote_ok' False -> entries fail closed. fetch(sym) is injectable for tests."""
    t0 = datetime.now(ET)
    if fetch is not None:
        q = dict(fetch(sym) or {})
    else:
        q = {}
        try:
            import sys
            sd = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            if sd not in sys.path:
                sys.path.insert(0, sd)
            from lib.data import alpaca_headers, alpaca_quote
            if alpaca_headers():
                aq = alpaca_quote(sym, feed="iex", timeout=int(timeout)) or {}
                if aq.get("bid") and aq.get("ask"):
                    q = {"source": "alpaca_iex", "bid": aq["bid"], "ask": aq["ask"], "bid_size": aq.get("bid_size"),
                         "ask_size": aq.get("ask_size"), "last": aq.get("last")}
        except Exception:
            q = {}
        if not q:
            try:
                import requests
                j = requests.get(f"https://api.nasdaq.com/api/quote/{sym}/info?assetclass=stocks", headers=_HDR,
                                 timeout=timeout).json()
                pd_ = ((j or {}).get("data") or {}).get("primaryData") or {}
                q = {"source": "nasdaq.com" + ("" if pd_.get("isRealTime") else " (delayed)"),
                     "bid": _num(pd_.get("bidPrice")), "ask": _num(pd_.get("askPrice")),
                     "bid_size": _num(pd_.get("bidSize")), "ask_size": _num(pd_.get("askSize")),
                     "last": _num(pd_.get("lastSalePrice")), "quote_time": pd_.get("lastTradeTimestamp"),
                     "realtime": bool(pd_.get("isRealTime"))}
            except Exception as e:
                q = {"source": "none", "error": type(e).__name__}
    q.setdefault("source", "none")
    ok, why = _sane(q)
    if ok and q.get("realtime") is False:
        ok, why = False, "quote not real-time"
    q["quote_ok"] = ok; q["quote_note"] = why
    if ok:
        mid = (q["bid"] + q["ask"]) / 2
        q["spread_pct"] = round((q["ask"] - q["bid"]) / mid, 5)
    else:
        q["spread_pct"] = None
    q["fetched_at"] = t0.isoformat(timespec="seconds")
    return q


def premarket(sym: str, day: str, timeout: float = 6.0, fetch=None) -> Dict[str, Any]:
    """Premarket share volume / high / low from nasdaq.com extended trading (final after 09:30; cached per day).
    pm_dollar_est = volume x premarket LOW (a conservative lower bound; no premarket VWAP available)."""
    os.makedirs(CACHE_DIR, exist_ok=True)
    cp = os.path.join(CACHE_DIR, f"pm_{day}.json")
    try:
        cache = json.load(open(cp))
    except Exception:
        cache = {}
    if sym in cache and cache[sym].get("pm_volume") is not None:
        return cache[sym]
    out: Dict[str, Any] = {"source": "nasdaq.com extended-trading", "pm_volume": None, "pm_dollar_est": None}
    try:
        if fetch is not None:
            row = fetch(sym)
        else:
            import requests
            j = requests.get(f"https://api.nasdaq.com/api/quote/{sym}/extended-trading?markettype=pre&assetclass=stocks&time=0",
                             headers=_HDR, timeout=timeout).json()
            data = (j or {}).get("data") or {}
            upd = " ".join(data.get("lastUpdateInfo") or [])
            rows = ((data.get("infoTable") or {}).get("rows")) or []
            row = rows[0] if rows else {}
            row = {"volume": row.get("volume"), "high": row.get("highPrice"), "low": row.get("lowPrice"), "upd": upd}
        vol = _num(row.get("volume")); hi = _num(str(row.get("high") or "").split("(")[0]); lo = _num(str(row.get("low") or "").split("(")[0])
        upd = str(row.get("upd") or "")
        m = re.search(r"updated (\w+ \d+, \d{4})", upd)
        if m:
            try:
                if datetime.strptime(m.group(1), "%b %d, %Y").strftime("%Y-%m-%d") != day:
                    vol = None; out["note"] = f"stale premarket data ({m.group(1)})"
            except Exception:
                pass
        out.update(pm_volume=vol, pm_high=hi, pm_low=lo)
        if vol is not None and lo:
            out["pm_dollar_est"] = round(vol * lo)
    except Exception as e:
        out["error"] = type(e).__name__
    if out.get("pm_volume") is not None and datetime.now(ET).strftime("%H:%M") >= "09:30":
        cache[sym] = out
        try:
            tmp = cp + ".tmp"; json.dump(cache, open(tmp, "w"), indent=1); os.replace(tmp, cp)
        except Exception:
            pass
    return out


# ---------------------------------------------------------------- vetoes
OFFERING_RE = re.compile(r"^(S-1|F-1)(/A|MEF)?$|^424B", re.I)
SHELF_RE = re.compile(r"^(S-3|F-3)(ASR|/A|MEF)?$", re.I)


def sec_filing_vetoes(sym: str, asof: datetime, submissions=None) -> Dict[str, Any]:
    """Scan EDGAR 'recent' filings (the same submissions JSON the SEC filter already fetches; no look-ahead) for
    S-1/F-1/424B* in 30 days, S-3/F-3 shelf on file (3 years, not withdrawn), 424B5/424B3 in 12 months (ATM/takedown
    supplement). -> {"vetoes": [...], "error": str|None}"""
    out: Dict[str, Any] = {"vetoes": [], "error": None}
    try:
        if submissions is None:
            import sys
            sd = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            pdir = os.path.join(sd, "penny")
            for p_ in (sd, pdir):
                if p_ not in sys.path:
                    sys.path.insert(0, p_)
            import sec_filter
            from lib import dilution as _dil
            cik, _name = _dil.cik_for(sym)
            if cik is None:
                out["error"] = "not in EDGAR ticker map"; return out
            submissions = sec_filter._submissions(cik, 900)
        r = (submissions.get("filings") or {}).get("recent") or {}
        forms = r.get("form") or []
        acc = r.get("acceptanceDateTime") or [""] * len(forms)
        fdate = r.get("filingDate") or [""] * len(forms)
        rows = []
        for i, f in enumerate(forms):
            try:
                dt = datetime.strptime(acc[i][:19], "%Y-%m-%dT%H:%M:%S").replace(tzinfo=ZoneInfo("UTC")).astimezone(ET)
            except Exception:
                try:
                    dt = datetime.strptime(fdate[i], "%Y-%m-%d").replace(tzinfo=ET)
                except Exception:
                    continue
            if dt <= asof:
                rows.append(((f or "").upper().strip(), dt))
        rows.sort(key=lambda x: x[1])
        withdrawn = [d for f, d in rows if f in ("RW", "AW")]
        for f, d in rows:
            age = (asof - d).days
            if OFFERING_RE.match(f) and age <= CFG["offering_days"]:
                out["vetoes"].append(f"{f} filed {d:%Y-%m-%d} (offering prospectus within {CFG['offering_days']} days)")
            if SHELF_RE.match(f) and age <= CFG["shelf_days"] and not any(w > d for w in withdrawn):
                eff = "ASR" in f or any(ff == "EFFECT" and dd > d for ff, dd in rows)
                out["vetoes"].append(f"{f} shelf filed {d:%Y-%m-%d} ({'effective' if eff else 'effectiveness not confirmed'})")
            if f in ("424B5", "424B3") and age <= CFG["atm_days"]:
                out["vetoes"].append(f"{f} supplement {d:%Y-%m-%d} (ATM / shelf takedown within 12 months)")
        out["vetoes"] = list(dict.fromkeys(out["vetoes"]))
    except Exception as e:
        out["error"] = f"{type(e).__name__}: {str(e)[:80]}"
    return out


def _split_days(recent_split: Optional[str], today) -> Optional[Tuple[int, float]]:
    """notes['recent_split'] 'YYYY-MM-DD ratio R' -> (days ago, ratio)."""
    if not recent_split:
        return None
    try:
        d = datetime.strptime(recent_split[:10], "%Y-%m-%d").date()
        ratio = float(recent_split.split("ratio")[-1])
        return (today - d).days, ratio
    except Exception:
        return None


def vetoes(sym: str, asof: datetime, sec_res: Optional[Dict[str, Any]], notes: Optional[Dict[str, Any]],
           halt: Optional[Dict[str, Any]], news: Optional[Dict[str, Any]] = None,
           filing_vetoes: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Hard vetoes (any -> no paper entry), unchecked checks, and flag-only notes."""
    v: List[str] = []; unk: List[str] = []; flags: List[str] = []
    notes = notes or {}
    # halt feed: FAIL CLOSED
    if not halt:
        v.append("halt feed status unknown, no entry")
    elif not halt.get("feed_ok", False):
        v.append("halt feed down, no entry")
    elif halt.get("halted") or halt.get("recently_resumed"):
        v.append(f"halt: {halt.get('reason')}")
    if halt and str(halt.get("reason", "")).upper().find("SEC SUSPENSION") >= 0:
        v.append("SEC trading suspension")
    # SEC filter (tender / fixed-price deal) + dilution text
    if sec_res is None or sec_res.get("error"):
        v.append("SEC filings unchecked (lookup failed), no entry")
    else:
        if sec_res.get("skip"):
            v.append(f"tender offer / deal price: {sec_res.get('reason')}")
        reasons = " ".join(sec_res.get("dilution_reasons") or []).lower()
        tags = " ".join(" ".join(f.get("tags") or []) for f in sec_res.get("filings") or [])
        if "DIL_ATM" in tags or " atm " in f" {reasons} ":
            v.append("active ATM / sales agreement in a recent 8-K/6-K")
        if "DIL_warrants" in tags:
            v.append("warrant inducement / exercise / pre-funded warrants in a recent 8-K/6-K (exercisable below price)")
        if "DIL_reverse_split" in tags:
            v.append("reverse split announced/effective in a recent 8-K/6-K")
        if sec_res.get("note") == "not in EDGAR ticker map":
            v.append("SEC filings unchecked (not in EDGAR ticker map), no entry")
    fv = filing_vetoes
    if fv is None:
        unk.append("S-1/424B/S-3 shelf scan not run")
    elif fv.get("error"):
        v.append(f"S-1/424B/S-3 scan failed ({fv['error']}), no entry")
    else:
        v.extend(fv.get("vetoes") or [])
    sd = _split_days(notes.get("recent_split"), asof.date())
    if sd is not None and sd[0] <= CFG["rsplit_days"] and sd[1] < 1:
        v.append(f"reverse split {notes['recent_split']} (within {CFG['rsplit_days']} days)")
    unk.append("warrant/convertible exercise prices vs current price (not parsed; only recent 8-K keyword proxy)")
    unk.append("past SEC trading suspensions (no per-issuer history source; only an active H10 halt is seen)")
    unk.append("reverse splits 90-180 days old are seen via Yahoo splits; older 8-K text not scanned")
    # flags only
    if news is not None and news.get("news_checked") and not news.get("news"):
        flags.append("no-news move (tends to reverse)")
    elif news is None or not news.get("news_checked"):
        flags.append("news not checked")
    flags.append("social-promo check: no data source (unchecked)")
    return {"vetoes": list(dict.fromkeys(v)), "unchecked": unk, "flags": flags}


# ---------------------------------------------------------------- loss limits
def iso_week(d) -> str:
    y, w, _ = d.isocalendar()
    return f"{y}-W{w:02d}"


def ensure_tier_state(tb: Dict[str, Any], now: datetime) -> Dict[str, Any]:
    """Initialise / roll the review-plan state on a tier dict (in place)."""
    eq = cents(tb.get("cash", 0.0) + sum(p.get("qty", 0) * p.get("entry", 0.0) for p in tb.get("open", [])))
    rv = tb.setdefault("review", {"adopted": ADOPTED, "peak_equity": eq, "week": iso_week(now.date()), "week_R": 0.0,
                                  "program_stopped": False, "program_reason": None})
    if rv.get("week") != iso_week(now.date()):
        rv["week"] = iso_week(now.date()); rv["week_R"] = 0.0
    rv["peak_equity"] = max(float(rv.get("peak_equity") or 0.0), eq) if not tb.get("open") else float(rv.get("peak_equity") or eq)
    return rv


def record_close(tb: Dict[str, Any], pos: Dict[str, Any], now: datetime) -> Dict[str, Any]:
    """After a closed paper position: add its R to the week, update peak / drawdown, set lockouts."""
    rv = ensure_tier_state(tb, now)
    rps = float(pos.get("entry", 0)) - float(pos.get("init_stop", 0))
    r = float(pos.get("realized", 0.0)) / (pos.get("init_qty", 0) * rps) if rps > 0 and pos.get("init_qty") else 0.0
    rv["week_R"] = round(float(rv.get("week_R", 0.0)) + r, 3)
    eq = cents(tb.get("cash", 0.0) + sum(p.get("qty", 0) * p.get("entry", 0.0) for p in tb.get("open", [])))
    rv["peak_equity"] = max(float(rv.get("peak_equity") or eq), eq)
    dd = 1 - eq / rv["peak_equity"] if rv["peak_equity"] > 0 else 0.0
    rv["drawdown"] = round(dd, 4)
    if dd >= CFG["program_dd"] and not rv.get("program_stopped"):
        rv["program_stopped"] = True
        rv["program_reason"] = f"{dd:.1%} drawdown from peak ${rv['peak_equity']:.2f} on {now:%Y-%m-%d} - stop for review"
    return rv


def entry_block(tb: Dict[str, Any], now: datetime) -> Optional[str]:
    """Why this tier may not open a new paper position (None = allowed)."""
    rv = ensure_tier_state(tb, now)
    if rv.get("program_stopped"):
        return f"program stop ({rv.get('program_reason')})"
    if float(rv.get("week_R", 0.0)) <= CFG["weekly_stop_r"]:
        return f"weekly stop ({rv['week_R']:+.2f}R <= {CFG['weekly_stop_r']}R)"
    if tb.get("stopped_out_today"):
        return "daily lockout (1 loss)"
    if tb.get("open"):
        return "one open position per tier"
    return None


# ---------------------------------------------------------------- signal log
def log_signal(row: Dict[str, Any], path: Optional[str] = None) -> None:
    p = path or SIGNAL_LOG
    try:
        new = not os.path.exists(p)
        with open(p, "a", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=SIGNAL_FIELDS, extrasaction="ignore")
            if new:
                w.writeheader()
            w.writerow({k: (json.dumps(v) if isinstance(v, (list, dict)) else v) for k, v in row.items() if k in SIGNAL_FIELDS})
    except Exception:
        pass
