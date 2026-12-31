"""PENNY_RUNNER: sub-$2 momentum-runner alerts + one PAPER book ($100/$200/$500 = FULL buying power per trade).

Rahul (2026-11-16): catch sub-$1/$2 runners like GDHG; $100/$200/$500 are buying power; think like a penny day trader.
Setups (SETUPS): HOD_5X, HOD_3X (new day high on 5-min volume burst, up >= 20%), SURGE_EARLY (first 1-min 10x volume bar,
up 10-60%), HALT_RESUME (>=5-min bar gap at HOD, resume higher), DIP_RIP (first higher-low break after a +30% spike),
PMH_BREAK (gap >= 15%, first close above premarket high 09:30-10:30). Exits in EXITS.
Live setups/exits come from penny/live_config.json, written by `research` (re-run daily to keep evolving).
Book: one position per tier at a time, all tier cash in, max 2 entries/stock/day, no new entries that day after a losing trade.
Costs: half of a 3% (<$1) / 2% spread per side + 0.5% slippage, +1% on stop fills. LIVE_TRADING_ENABLED = False.
2026-11-17 adapt: live_config "rules" -> P. Applied: PMH_BREAK initial stop triggers only on a 1-min CLOSE below it (sell next
bar open), hard intrabar stop 25% below entry. Tested/rejected (penny/adapt_*_2026-11-17.csv): chase caps, close stop on
HOD_3X, shakeout re-entry, late-day cutoffs, lockout 0/2, after-loss runner exception, rotation. HALT_RESUME gap bug fixed
(index unit [us]); research _pick now also requires profit without the single best trade.

2026-11-18 GAPPER_10: news-driven big gappers (prior close $0.50-$10, gap >= +50% flagged, premarket from 04:00 ET). GAP_FLAG (alert-only)
flags every such name once/day (key "SYM|GAP_FLAG" in reported_*.json penny_runner / undelivered_alerts); GAP_RUN (+30% over the open) is
alert-only; GAP_PMH (open gap >= +100%, close over the premarket high, 09:30-10:30) is PAPER-traded with exit C (provisional). Research:
gapper/RESULTS.md, gapper/backtest.py, gapper/final.py. live() scans the whole >=$50K-ADV universe every run before 09:45, then only flagged names.

CLI (cd /workspace/scan):
  .venv/bin/python penny_runner.py live [--dry-run]           # every 5 min: scan + PAPER book + write alerts
  .venv/bin/python penny_runner.py fast --loop [--until 11:00]  # 2026-12-01: 1-min PAPER entry loop (PMH_BREAK), 09:30-11:00 ET
2026-12-01 fills: fill_mode "bar" (default) keeps every paper/sim fill inside the real 1-min bar +/- fill_slip (0.5%);
  "legacy" = old spread+slippage model. chase_cap_r (R units) tested, not wired. Results: penny/fills/RESULTS_2026-12-01.md.
2026-12-01 jemfix (Rahul approved): `fast` also alerts GAP_PMH / GAP_RUN on the day's flagged gappers every minute (alert only,
  key SYM|SETUP shared with `live`); the paper book holds ONE open position per tier (leftover cash no longer opens a 2nd).
2026-12-01 REVIEW PLAN (Rahul: "Yes, apply the whole plan"; lib/penny_review.py, penny/REVIEW_PLAN_2026-12-01.md): PAPER sizing =
  0.5% risk/trade (never > 1%, <= 25% of equity, <= 1% of 5-min $ volume; skip if whole shares don't fit) instead of full
  buying power; fill_mode "pess" (ask + size cost, limit exits only on a 1-tick trade-through with volume, stops at the bid
  minus half spread incl. LULD reopen, sale fees, tick-rounded prices, cash to the cent); entries FAIL CLOSED on halt-feed
  down, missing/wide quote (> 1%), universe ($1-$10 prior close, gap >= 15%, premarket $ vol >= $1M) and hard SEC/split
  vetoes; weekly -3R stop and 15% program drawdown stop; every book signal logged to /workspace/trading/penny_signal_log.csv;
  PMH_BREAK FROZEN (penny/FROZEN_RULES_PMH_BREAK_2026-12-01.md) -> `research` logs results but never rewrites live_config.
  .venv/bin/python penny_runner.py research [--days 20] [--refresh] [--no-apply]   # setup x exit comparison, updates live config
  .venv/bin/python penny_runner.py replay [--days 20]         # older 5m exit-variant replay (HOD_5X)
Outputs: /workspace/trading/penny_runner_trades.csv, /workspace/trading/penny_runner_book.json,
  /workspace/scan/reported_YYYY-MM-DD.json keys "penny_runner", "penny_trade_events", "penny_delivered_to_rahul";
  penny/research_YYYY-MM-DD.csv, penny/research_trades_YYYY-MM-DD.csv, penny/live_config.json.
"""
from __future__ import annotations
import argparse, csv, json, math, os, sys, tempfile, warnings
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional
warnings.filterwarnings("ignore")
import pandas as pd
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")
SCAN_DIR = os.path.dirname(os.path.abspath(__file__))
TRADING = "/workspace/trading"
BOOK_JSON = os.path.join(TRADING, "penny_runner_book.json")
TRADES_CSV = os.path.join(TRADING, "penny_runner_trades.csv")
UNIVERSE_CSV = os.path.join(SCAN_DIR, "penny", "data", "universe_symbols.csv")
LIVE_TRADING_ENABLED = False  # never place real orders from this module

# 2026-12-01: NYSE holiday / half-day calendar (stdlib only, shared with the Strategy Lab).
try:
    if SCAN_DIR not in sys.path:
        sys.path.insert(0, SCAN_DIR)
    from lib import market_calendar as MCAL
except Exception:  # never let the calendar break the scanner
    MCAL = None
try:  # 2026-12-01 review plan helpers (sizing, vetoes, quotes, pessimistic fills, loss limits, signal log)
    from lib import penny_review as PRV
except Exception:  # pragma: no cover
    PRV = None

P = dict(min_pc=0.10, max_pc=2.00, max_px=5.00, min_up=0.20, vol_mult=5.0, min_cum_dollar=200_000,
         stop_lookback=10, min_stop=0.05, max_stop=0.25, t1=0.50, t2=1.00, trail_lookback=10,
         start="09:30", last_entry="15:45", eod="15:55", fresh_min=10, max_entries_per_sym=2,
         risk_pct=0.02, daily_cap_pct=0.04,
         # 2026-11-17 "adapt to mistakes" knobs (defaults = old behaviour; live values come from live_config "rules")
         chase_cap=None,          # skip entry if the price we'd buy at is > cap above the signal close (e.g. 0.02)
         stop_mode="intrabar",    # "close": initial stop only on a 1-min CLOSE below it (exit next bar open)
         disaster_pct=0.25,       # with stop_mode="close": hard intrabar stop this far below entry
         reentry=False,           # one same-day re-entry after a stop-out if price reclaims the signal price on volume
         max_losses_day=1, chase_mode="skip",
         close_stop_setups=None,  # list -> close-based stop only for these setups (overrides stop_mode)
         after_loss_min_up=None,  # when locked out, still allow alerts already up >= this (e.g. 0.5 = +50%)
         entry_delay=0,
         sec_skip=True,           # 2026-12-01: skip tender-offer / fixed-price-deal gaps (penny/sec_filter.py); dilution = caution only
         rotate_min_up=None,
         # 2026-12-01 honest fills (Rahul): "bar" = fills stay inside the real 1-min bar +/- slippage:
         #   entry = min(max(trigger, bar open), bar high) + slip; stop = max(min(stop, bar open), bar low) - slip;
         #   +50%/+100% scales = resting limit at the level; EOD / market sells = price - slip (floored at low - slip).
         #   "legacy" = old model (half spread + 0.5% per side, +1% on stop fills; could fill outside the bar).
         fill_mode="bar", fill_slip=0.005, fill_slip_ticks=0,
         chase_cap_r=None,        # skip entry if it would fill > this many R (signal close - stop) above the signal close
         poll_min=1, poll_lag=0, entry_at="open",
         # 2026-12-01 review plan: sizing "review" (0.5% risk) | "full" (old full buying power); fill_mode "pess";
         # spread_mult / late10s = cost stress for the gate check; review_gates = entry fail-closed gates in the live book
         sizing="full", spread_mult=1.0, late10s=False, review_gates=False)  # entry_at "mid" (research): fill at the entry bar's (open+close)/2  # research: entry checks every poll_min minutes (5 = old live routine), +poll_lag bars of latency      # book: if busy in a RED position with no partials and a new alert is up >= this, swap           # replay only: fill this many bars after the signal (models 5-min live polling)        # daily lockout after N losing trades (0 = no lockout)
TIERS = {"TIER_100": 100.0, "TIER_200": 200.0, "TIER_500": 500.0}
CSV_FIELDS = ["time", "tier", "strategy", "symbol", "event", "side", "qty", "price", "stop", "r_multiple",
              "realized_pnl", "tier_cash", "reason"]


def cost_side(px: float) -> float:
    """Half spread + slippage per side as a fraction: <$1 3% spread, $1-5 2%; +0.5% slippage."""
    spread = 0.03 if px < 1 else 0.02
    return spread / 2 + 0.005


def _slip(px: float) -> float:
    """Absolute slippage at price px: fill_slip fraction, at least fill_slip_ticks ticks ($0.01 >= $1, $0.0001 below)."""
    tick = 0.01 if px >= 1 else 0.0001
    return max(px * float(P.get("fill_slip") or 0.0), float(P.get("fill_slip_ticks") or 0) * tick)


def entry_fill(trigger: float, o: float, h: float, mode: Optional[str] = None) -> float:
    """Buy fill on a bar (o, h). 'bar': min(max(trigger, o), h) + slip -> never above bar high + slip.
    'legacy': o + half spread + 0.5% (the pre-2026-12-01 model)."""
    m = mode or P.get("fill_mode", "bar")
    if m == "legacy":
        return o * (1 + cost_side(o))
    if m == "pess" and PRV is not None:  # 2026-12-01 review: ask (+half spread) + size cost, NOT capped at the bar high
        ref = max(float(trigger), float(o))
        if P.get("late10s"):
            ref = ref + PRV.CFG["late_frac"] * max(0.0, float(h) - ref)
        return PRV.entry_from_ref(ref, PRV.half_spread(ref, None, float(P.get("spread_mult") or 1.0)))
    base = min(max(float(trigger), float(o)), float(h))
    return base + _slip(base)


def exit_fill(px: float, o: float, l: float, kind: str = "stop", mode: Optional[str] = None,
              spread_pct: Optional[float] = None) -> float:
    """Sell fill. kind 'stop' (px = stop/hard level): max(min(px, o), l) - slip; 'market' (px = open/close): px - slip;
    'limit' (px = target level): px. 'bar' fills never go below bar low - slip.
    'legacy': px - half spread - 0.5% (and -1% more on stop/market-after-stop fills)."""
    m = mode or P.get("fill_mode", "bar")
    if m == "legacy":
        return px * (1 - cost_side(px) - (0.01 if kind in ("stop", "stop_mkt") else 0))
    if m == "pess" and PRV is not None:  # 2026-12-01 review: sell at the bid (half spread under), tick-rounded down
        if kind == "limit":
            return float(px)
        hs = PRV.half_spread(float(px), spread_pct, float(P.get("spread_mult") or 1.0))
        return PRV.stop_fill(px, o, hs) if kind == "stop" else PRV.market_sell(px, hs)
    if kind == "limit":
        return float(px)
    base = max(min(float(px), float(o)), float(l)) if kind == "stop" else max(float(px), float(l))
    return max(base - _slip(base), float(l) - _slip(float(l)))


def chase_ok_r(trigger: float, stop: float, px: float) -> bool:
    """chase_cap_r gate: False if px is more than chase_cap_r * (trigger - stop) above the trigger (None = no cap)."""
    cr = P.get("chase_cap_r")
    if cr is None:
        return True
    r = float(trigger) - float(stop)
    return r > 0 and px <= float(trigger) + float(cr) * r


# ---------------------------------------------------------------- data
def _listed() -> set:
    try:
        return set(pd.read_csv(UNIVERSE_CSV).sym)
    except Exception:
        return set()


def candidates() -> List[Dict[str, Any]]:
    """Yahoo custom screener (+ Nasdaq movers) -> listed US commons, prior close <= $2, up >= 20%."""
    import yfinance as yf
    from yfinance import EquityQuery as Q
    out: Dict[str, Dict[str, Any]] = {}
    listed = _listed()
    try:
        q = Q("and", [Q("gt", ["percentchange", 8]), Q("lt", ["intradayprice", P["max_px"]]),
                      Q("eq", ["region", "us"]), Q("gt", ["dayvolume", 100000])])
        r = yf.screen(q, sortField="percentchange", sortAsc=False, size=250)
        for x in r.get("quotes", []):
            s = x.get("symbol", "")
            if listed and s not in listed:
                continue
            if not listed and x.get("exchange") not in ("NMS", "NCM", "NGM", "NYQ", "ASE", "PCX"):
                continue
            px = x.get("regularMarketPrice"); pc = x.get("regularMarketPreviousClose")
            if not px or not pc:
                continue
            out[s] = {"symbol": s, "price": px, "prev_close": pc, "chg": px / pc - 1, "volume": x.get("regularMarketVolume"),
                      "mcap": x.get("marketCap"), "name": x.get("shortName"), "src": "yahoo"}
    except Exception as e:
        print(f"yahoo screen failed: {e}", file=sys.stderr)
    try:
        import requests
        j = requests.get("https://api.nasdaq.com/api/marketmovers?assetclass=stocks",
                         headers={"User-Agent": "Mozilla/5.0", "Accept": "application/json"}, timeout=10).json()
        rows = (((j.get("data") or {}).get("STOCKS") or {}).get("MostAdvanced") or {}).get("table", {}).get("rows") or []
        for x in rows:
            s = x.get("symbol", "")
            if s in out or (listed and s not in listed):
                continue
            px = float(str(x.get("lastSalePrice", "0")).replace("$", "").replace(",", "") or 0)
            pct = float(str(x.get("change", "0")).replace("%", "").replace("+", "").replace(",", "") or 0) / 100
            if px > 0 and pct > -0.99:
                out[s] = {"symbol": s, "price": px, "prev_close": px / (1 + pct), "chg": pct, "src": "nasdaq"}
    except Exception:
        pass
    return [c for c in out.values()
            if P["min_pc"] <= c["prev_close"] <= P["max_pc"] and c["price"] <= P["max_px"] and c["chg"] >= 0.08]


def bars_1m(syms: List[str], period: str = "1d") -> Dict[str, pd.DataFrame]:
    import yfinance as yf
    if not syms:
        return {}
    d = yf.download(syms, period=period, interval="1m", prepost=True, group_by="ticker", progress=False,
                    auto_adjust=False, threads=True)
    out = {}
    for s in syms:
        try:
            df = d[s] if isinstance(d.columns, pd.MultiIndex) else d
            df = df[["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Close"])
            df.index = df.index.tz_convert(ET)
            out[s] = df
        except Exception:
            pass
    return out


def adv20(syms: List[str]) -> Dict[str, float]:
    import yfinance as yf
    out = {}
    try:
        d = yf.download(syms, period="1mo", interval="1d", group_by="ticker", progress=False, auto_adjust=False)
        for s in syms:
            try:
                v = (d[s] if isinstance(d.columns, pd.MultiIndex) else d)["Volume"].dropna()
                out[s] = float(v.iloc[:-1].tail(20).mean())
            except Exception:
                pass
    except Exception:
        pass
    return out


# ---------------------------------------------------------------- signal
def _legacy_signals(df: pd.DataFrame, pc: float, adv: float = 0.0, bar_min: int = 1) -> List[Dict[str, Any]]:
    """All PENNY_RUNNER signal bars in one day's bars (index tz ET). Each = new day high on a volume spike, up >= 20%."""
    if df is None or df.empty or not pc or pc < P["min_pc"] or pc > P["max_pc"]:
        return []
    hm = df.index.strftime("%H:%M")
    H, L, C, V, O = (df[k].to_numpy(float) for k in ("High", "Low", "Close", "Volume", "Open"))
    rth_start = int((hm >= P["start"]).argmax()) if (hm >= P["start"]).any() else len(df)
    n5 = max(1, 5 // bar_min)
    lb = max(2, P["stop_lookback"] // bar_min)
    base_adv5 = adv / (390 / bar_min) * n5 if adv else 0.0
    out, prior_high, cum_d = [], -1.0, 0.0
    for i in range(len(df)):
        if i > 0:
            prior_high = max(prior_high, H[i - 1])
        if i >= rth_start:
            cum_d += C[i] * V[i]
        if i < rth_start or hm[i] > P["last_entry"] or prior_high <= 0:
            continue
        up = C[i] / pc - 1
        if up < P["min_up"] or C[i] > P["max_px"] or C[i] <= prior_high or cum_d < P["min_cum_dollar"]:
            continue
        v5 = V[max(rth_start, i - n5 + 1): i + 1].sum()
        hist = V[rth_start: max(rth_start, i - n5 + 1)]
        base = (hist.sum() / len(hist) * n5) if len(hist) >= 2 * n5 else 0.0
        base = max(base, base_adv5) if base_adv5 else base
        if base <= 0 or v5 < P["vol_mult"] * base:
            continue
        entry = float(C[i])
        stop = float(L[max(0, i - lb): i + 1].min())
        stop = min(stop, entry * (1 - P["min_stop"]))
        stop = max(stop, entry * (1 - P["max_stop"]))
        out.append({"i": i, "time": df.index[i], "price": round(entry, 4), "chg_pct": round(up * 100, 1),
                    "stop": round(stop, 4), "t1": round(entry * (1 + P["t1"]), 4), "t2": round(entry * (1 + P["t2"]), 4),
                    "rvol5": round(v5 / base, 1), "cum_dollar": round(cum_d), "prior_high": round(prior_high, 4)})
    return out


# ---------------------------------------------------------------- trade management (shared live/replay)
# Exit variants. scales = [(gain_vs_entry, fraction_of_initial_qty)], be_at = move stop to entry after this gain,
# trail_after = start trailing after this gain, trail_min = trail under the lowest low of the last N minutes,
# trail_vwap = trail under VWAP instead. All exit at 15:55 ET.
EXITS: Dict[str, Dict[str, Any]] = {
    "C_thirds50_100_trail10": dict(scales=[(0.5, 1 / 3), (1.0, 1 / 3)], be_at=0.5, trail_after=0.5, trail_min=10),
    "A_q100_trail20": dict(scales=[(1.0, 0.25)], be_at=0.5, trail_after=0.5, trail_min=20),
    "A_q100_trail5": dict(scales=[(1.0, 0.25)], be_at=0.5, trail_after=0.5, trail_min=5),
    "B_trail15": dict(scales=[], be_at=0.5, trail_after=0.5, trail_min=15),
    "B_trail30": dict(scales=[], be_at=0.5, trail_after=0.5, trail_min=30),
    "B_trail_vwap": dict(scales=[], be_at=0.5, trail_after=0.5, trail_vwap=True),
    "D_be_hold_eod": dict(scales=[], be_at=0.5, trail_after=None),
    # 2026-11-18 gapper variants (wider trails for $5-30 news runners)
    "G1_thirds100_200_trail15": dict(scales=[(1.0, 1 / 3), (2.0, 1 / 3)], be_at=0.5, trail_after=0.5, trail_min=15),
    "G2_q50_trail20": dict(scales=[(0.5, 1 / 4)], be_at=0.5, trail_after=0.5, trail_min=20),
    "G3_thirds30_60_trail10": dict(scales=[(0.3, 1 / 3), (0.6, 1 / 3)], be_at=0.3, trail_after=0.3, trail_min=10),
}
PLAN_TEXT = {
    "C_thirds50_100_trail10": "PAPER: buy at the ask sized to risk 0.5% of the tier (review plan 2026-12-01; skipped if the spread is over 1%, the halt feed is down or a dilution veto hits); stop under latest pullback low; sell 1/3 at +50%, 1/3 at +100%, trail rest under 10-min low",
    "A_q100_trail20": "PAPER: buy near entry with full tier cash; stop under latest pullback low; after +50% stop to breakeven and trail under the 20-min low; sell 1/4 at +100%",
    "A_q100_trail5": "PAPER: buy near entry with full tier cash; stop under latest pullback low; after +50% stop to breakeven and trail under the 5-min low; sell 1/4 at +100%",
    "B_trail15": "PAPER: buy near entry with full tier cash; stop under latest pullback low; no partials; after +50% stop to breakeven, then trail under the 15-min low",
    "B_trail30": "PAPER: buy near entry with full tier cash; stop under latest pullback low; no partials; after +50% stop to breakeven, then trail under the 30-min low",
    "B_trail_vwap": "PAPER: buy near entry with full tier cash; stop under latest pullback low; no partials; after +50% stop to breakeven, then trail under VWAP",
    "D_be_hold_eod": "PAPER: buy near entry with full tier cash; stop under latest pullback low; after +50% stop to breakeven; hold to 3:55 PM",
}
DEFAULT_EXIT = "C_thirds50_100_trail10"  # best total in the 2026-11-16 1m research (penny/research_2026-11-16.csv)


def new_pos(sym, sig, qty, fill_px, tier, t, exit_name=None, bar_min=1) -> Dict[str, Any]:
    return {"symbol": sym, "tier": tier, "qty": qty, "init_qty": qty, "entry": fill_px, "ref": sig["price"],
            "stop": sig["stop"], "init_stop": sig["stop"], "t1": sig["t1"], "t2": sig["t2"], "stage": 0,
            "exit": exit_name or DEFAULT_EXIT, "bar_min": bar_min, "max_gain": 0.0, "scaled": 0,
            "entry_time": str(t), "realized": 0.0, "last_bar": str(t),
            "stop_mode": _stop_mode_for(sig.get("setup")), "disaster_pct": P.get("disaster_pct", 0.25),
            "fill_mode": P.get("fill_mode", "bar")}


def _stop_mode_for(setup) -> str:
    cs = P.get("close_stop_setups")
    if cs is not None:
        return "close" if str(setup or "").replace("_RE", "") in cs else "intrabar"
    return P.get("stop_mode", "intrabar")


def step(pos: Dict[str, Any], t, o, h, l, c, lows_hist: List[float], events: List[Dict[str, Any]], eod=False, vwap=None,
         v=None):
    """Advance one bar. lows_hist = lows of bars since entry before this bar. Appends SCALE/CLOSE. True if closed."""
    X = EXITS.get(pos.get("exit") or DEFAULT_EXIT, EXITS[DEFAULT_EXIT])

    fm = pos.get("fill_mode") or P.get("fill_mode", "bar")

    def sell(q, px, ev, reason, kind="market"):
        fpx = exit_fill(px, o, l, kind, fm, pos.get("spread_pct"))
        rps = pos["entry"] - pos["init_stop"]
        if fm == "pess" and PRV is not None:  # 2026-12-01: cents ledger - proceeds - sale fees - cost basis share
            proceeds = PRV.cents(q * fpx); fees = PRV.sale_fees(proceeds, q)
            cl = pos.setdefault("cost_left", PRV.cents(pos["qty"] * pos["entry"]))
            cost = cl if q >= pos["qty"] else PRV.cents(cl * q / pos["qty"])
            pos["cost_left"] = PRV.cents(cl - cost)
            pnl = PRV.cents(proceeds - fees - cost)
            pos["qty"] -= q; pos["realized"] = PRV.cents(pos["realized"] + pnl)
            events.append({"time": str(t), "event": ev, "qty": q, "price": round(fpx, 4), "pnl": pnl, "fees": fees,
                           "cash_in": PRV.cents(proceeds - fees),
                           "r": round((fpx - pos["entry"]) / rps, 2) if rps > 0 else 0, "reason": reason})
            return
        pnl = q * (fpx - pos["entry"])
        pos["qty"] -= q; pos["realized"] += pnl
        events.append({"time": str(t), "event": ev, "qty": q, "price": round(fpx, 4), "pnl": round(pnl, 2),
                       "r": round((fpx - pos["entry"]) / rps, 2) if rps > 0 else 0, "reason": reason})
    if pos.get("pending_exit"):  # close-based stop triggered on the previous bar's close -> sell at this bar's open
        sell(pos["qty"], o, "CLOSE", "stop (1-min close below)", "stop_mkt")
        return True
    close_mode = pos.get("stop_mode", "intrabar") == "close" and pos["stop"] <= pos["init_stop"]
    if close_mode:
        hard = pos["entry"] * (1 - pos.get("disaster_pct", P["disaster_pct"]))
        if l <= hard:
            sell(pos["qty"], min(o, hard), "CLOSE", "hard stop", "stop")
            return True
        if c <= pos["stop"] and not eod:
            pos["pending_exit"] = True; return False
    elif l <= pos["stop"]:
        sell(pos["qty"], min(o, pos["stop"]), "CLOSE", "stop" if pos["stop"] <= pos["init_stop"] else "trail/BE stop", "stop")
        return True
    gain = h / pos["entry"] - 1
    pos["max_gain"] = max(pos.get("max_gain", 0.0), gain)
    for k, (lvl, frac) in enumerate(X["scales"]):
        if fm == "pess" and PRV is not None:  # resting limit fills only on a 1-tick trade-through with volume
            if k >= pos.get("scaled", 0) and PRV.limit_filled(PRV.limit_price(pos["entry"], lvl), h, v):
                q = int(pos["init_qty"] * frac)
                if q >= 1 and q < pos["qty"]:
                    sell(q, PRV.limit_price(pos["entry"], lvl), "SCALE", f"+{int(lvl * 100)}% partial", "limit")
                pos["scaled"] = k + 1
            continue
        if k >= pos.get("scaled", 0) and pos["max_gain"] >= lvl:
            q = int(pos["init_qty"] * frac)
            if q >= 1 and q < pos["qty"]:
                sell(q, pos["entry"] * (1 + lvl), "SCALE", f"+{int(lvl * 100)}% partial", "limit")
            pos["scaled"] = k + 1
    if X.get("be_at") is not None and pos["max_gain"] >= X["be_at"]:
        pos["stop"] = max(pos["stop"], pos["entry"]); pos["stage"] = max(pos["stage"], 1)
    if X.get("trail_after") is not None and pos["max_gain"] >= X["trail_after"]:
        if X.get("trail_vwap") and vwap:
            pos["stop"] = max(pos["stop"], float(vwap))
        elif X.get("trail_min"):
            n = max(1, int(X["trail_min"]) // int(pos.get("bar_min", 1)))
            if len(lows_hist) >= n:
                pos["stop"] = max(pos["stop"], min(lows_hist[-n:]))
    if eod:
        sell(pos["qty"], c, "CLOSE", "EOD 15:55", "market")
        return True
    return False


def _vwap(df: pd.DataFrame):
    hm = df.index.strftime("%H:%M")
    rth = hm >= "09:30"
    tp = (df["High"] + df["Low"] + df["Close"]) / 3
    pv = (tp * df["Volume"]).where(rth, 0).cumsum(); vv = df["Volume"].where(rth, 0).cumsum()
    return (pv / vv.replace(0, float("nan"))).to_numpy(float)


def _day_times(day) -> Dict[str, str]:
    """2026-12-01: last_entry / eod for a session date - shifted 3h earlier on NYSE 13:00 half days
    (15:45 -> 12:45, 15:55 -> 12:55); unchanged on normal days or if the calendar is unavailable."""
    if MCAL is None:
        return {}
    try:
        if not MCAL.is_half_day(day):
            return {}
        return {"last_entry": MCAL.close_relative_hm(P["last_entry"], day), "eod": MCAL.close_relative_hm(P["eod"], day)}
    except Exception:
        return {}


def _close_hm_for(day, hm: str) -> str:
    """Shift a 16:00-anchored time for half days (e.g. 16:05 -> 13:05); unchanged if the calendar is unavailable."""
    try:
        return MCAL.close_relative_hm(hm, day) if MCAL is not None else hm
    except Exception:
        return hm


class _SessionP:
    """Temporarily apply _day_times(day) to P (P is a module global used by signals/_ok_time/step callers)."""
    def __init__(self, day):
        self.day = day; self.saved = {}
    def __enter__(self):
        for k, v in _day_times(self.day).items():
            self.saved[k] = P[k]; P[k] = v
        return self
    def __exit__(self, *a):
        P.update(self.saved)
        return False


def run_day(sym, df, pc, adv, account, bar_min=1, exit_name=None, risk_pct=None, full_cash=True, upto_i=None, setups=None):
    """Half-day aware wrapper (2026-12-01) around _run_day_impl."""
    if df is None or len(df) == 0:
        return _run_day_impl(sym, df, pc, adv, account, bar_min, exit_name, risk_pct, full_cash, upto_i, setups)
    with _SessionP(df.index[0]):
        return _run_day_impl(sym, df, pc, adv, account, bar_min, exit_name, risk_pct, full_cash, upto_i, setups)


def _run_day_impl(sym, df, pc, adv, account, bar_min=1, exit_name=None, risk_pct=None, full_cash=True, upto_i=None, setups=None):
    """Replay one symbol-day for one account (default: full buying power per trade, max 2 entries/day,
    no new entry after a stop-out loss unless P['reentry'] allows one shakeout re-entry). Returns trades list.
    P['chase_cap']: skip (chase_mode 'skip') or limit-fill at the cap (chase_mode 'limit') when the next-bar open is
    more than the cap above the signal close."""
    sigs = signals(df, pc, adv, bar_min, setups)
    trades = []
    if not sigs:
        return trades
    hm = df.index.strftime("%H:%M")
    O, H, L, C, V = (df[k].to_numpy(float) for k in ("Open", "High", "Low", "Close", "Volume"))
    VW = _vwap(df)
    x = _ctx(df, pc, adv, bar_min) if P.get("reentry") else None
    cap = P.get("chase_cap")
    queue = list(sigs)
    next_ok, lost, reentered = 0, False, False
    while queue:
        sg = queue.pop(0)
        is_re = bool(sg.get("reentry"))
        if len(trades) >= P["max_entries_per_sym"] or sg["i"] < next_ok or (lost and not is_re):
            continue
        i = _entry_index(df, sg["i"])  # fill at next bar open (alert seen after the bar closes); poll_min/poll_lag model polling
        if i >= len(df) or hm[i] >= P["eod"]:
            break
        bar_mode = P.get("fill_mode", "bar") != "legacy"
        o_eff = O[i] if P.get("entry_at", "open") == "open" else (O[i] + C[i]) / 2  # research: "mid" = fill mid-bar (latency)
        raw = max(float(sg["price"]), o_eff) if bar_mode else o_eff
        if cap is not None and raw > sg["price"] * (1 + cap):
            if P.get("chase_mode", "skip") == "limit" and L[i] <= sg["price"] * (1 + cap):
                raw = sg["price"] * (1 + cap)
            else:
                continue
        if not chase_ok_r(sg["price"], sg["stop"], min(raw, H[i]) if bar_mode else raw):
            continue  # 2026-12-01 chase cap in R (skip)
        fill = entry_fill(raw, raw, H[i]) if bar_mode else raw * (1 + cost_side(raw))
        if P.get("entry_delay") or i > sg["i"] + 1:  # late fill: keep the structure stop but never more than max_stop below the fill
            sg = {**sg, "stop": round(max(sg["stop"], fill * (1 - P["max_stop"])), 4)}
        if fill <= sg["stop"]:
            continue
        rps = fill - sg["stop"]
        if P.get("sizing") == "review" and PRV is not None:  # 2026-12-01: 0.5% risk, caps, skip if whole shares don't fit
            dv5 = float((C[max(0, i - 5): i] * V[max(0, i - 5): i]).sum())
            qty, why, _inf = PRV.size_shares(account, fill, sg["stop"], dv5)
            if qty < 1:
                SIZING_SKIPS.append({"symbol": sym, "date": df.index[0].strftime("%Y-%m-%d"), "alert": sg["time"].strftime("%H:%M"),
                                     "fill": round(fill, 4), "stop": sg["stop"], "account": account, "reason": why})
                continue
        else:
            qty = int(account // fill) if full_cash else int(min((risk_pct or P["risk_pct"]) * account / rps, account / fill))
        if qty < 1:
            continue
        pos = new_pos(sym, sg, qty, fill, "", df.index[i], exit_name, bar_min)
        ev = []
        for j in range(i, len(df)):
            done = step(pos, df.index[j], O[j], H[j], L[j], C[j], list(L[i:j]), ev,
                        eod=hm[j] >= P["eod"] or j == len(df) - 1, vwap=VW[j - 1] if j > 0 else None, v=V[j])
            if done:
                break
        total = sum(e["pnl"] for e in ev)
        lost = total < 0
        trades.append({"setup": sg.get("setup"), "symbol": sym, "date": df.index[0].strftime("%Y-%m-%d"), "alert": sg["time"].strftime("%H:%M"),
                       "entry_ts": df.index[i], "exit_ts": pd.Timestamp(ev[-1]["time"]) if ev else df.index[-1],
                       "alert_px": sg["price"], "chg_at_alert": sg["chg_pct"], "fill": round(fill, 4), "stop": sg["stop"],
                       "qty": qty, "cost": round(qty * fill, 2), "exit_time": ev[-1]["time"][11:16] if ev else "",
                       "exit_px": ev[-1]["price"] if ev else None, "reentry": is_re, "_df": df,
                       "pnl": round(total, 2), "R": round(total / (qty * rps), 2), "events": ev})
        next_ok = j + 1
        if lost and x is not None and not reentered and not is_re:
            rs = _reentry_signal(df, x, pc, j + 1, sg, bar_min)
            if rs is not None:
                reentered = True; queue = [rs]
    return trades


SIZING_SKIPS: List[Dict[str, Any]] = []  # research/re-run: signals skipped by review sizing (reason logged)


def _entry_index(df, i_sig: int) -> int:
    """Bar index the paper entry fills on for a signal on bar i_sig (signal known when that bar closes).
    poll_min=1: next bar (+ entry_delay + poll_lag). poll_min=5: the first bar starting on a 5-minute boundary after the
    signal bar closed (the old */5 routine), + poll_lag bars of run latency (SEER 2026-11-30: 10:04 signal, 10:06 fill)."""
    j = i_sig + 1 + int(P.get("entry_delay", 0) or 0)
    pm = int(P.get("poll_min", 1) or 1)
    if pm > 1:
        while j < len(df) and df.index[j].minute % pm != 0:
            j += 1
    return j + int(P.get("poll_lag", 0) or 0)


def _reentry_signal(df, x, pc, start, sg, bar_min=1):
    """Shakeout re-entry: after a stop-out at bar start-1, the first bar that CLOSES back above the original signal
    price on >= 2x normal volume. Stop = shakeout low since the stop-out (clamped 5-25%)."""
    for k in range(start, x["n"]):
        if not _ok_time(x, k):
            if x["hm"][k] > P["last_entry"]:
                return None
            continue
        if x["C"][k] > sg["price"] and x["V"][k] >= 2 * max(x["base"][k], 1.0):
            low = float(x["L"][max(0, start - 1): k + 1].min())
            return _mk(df, x, k, pc, low, f"{sg.get('setup')}_RE", reentry=True, parent=str(sg["time"]))
    return None


# ---------------------------------------------------------------- setups (research 2026-11-16)
def _ctx(df: pd.DataFrame, pc: float, adv: float, bar_min: int) -> Dict[str, Any]:
    hm = df.index.strftime("%H:%M")
    O, H, L, C, V = (df[k].to_numpy(float) for k in ("Open", "High", "Low", "Close", "Volume"))
    rth = hm >= P["start"]
    rs = int(rth.argmax()) if rth.any() else len(df)
    prior_high = pd.Series(H).cummax().shift(1).to_numpy(float)
    dollars = (C * V) * rth
    cum_d = dollars.cumsum()
    per_bar_adv = adv / (390 / bar_min) if adv else 0.0
    vs = pd.Series(V * rth)
    n_rth = pd.Series(rth.astype(int)).cumsum().shift(1).fillna(0).to_numpy()
    avg_prev = (vs.cumsum().shift(1).fillna(0).to_numpy() / pd.Series(n_rth).clip(lower=1).to_numpy())
    base = pd.Series(avg_prev).where(n_rth >= 5, 0).to_numpy()
    base = pd.Series(base).combine(pd.Series([per_bar_adv] * len(df)), max).to_numpy()
    pm = df[~rth]
    pmh = float(pm["High"].max()) if len(pm) else float("nan")
    ts = ((df.index - df.index[0]).total_seconds().to_numpy() // 60).astype("int64")  # unit-safe (index may be [us])
    gap_min = pd.Series(ts).diff().fillna(bar_min).to_numpy()
    return dict(hm=hm, O=O, H=H, L=L, C=C, V=V, rth=rth, rs=rs, prior_high=prior_high, cum_d=cum_d, base=base,
                pmh=pmh, gap_min=gap_min, vwap=_vwap(df), n=len(df))


def _mk(df, x, i, pc, stop, setup, **kw):
    entry = float(x["C"][i])
    stop = min(stop, entry * (1 - P["min_stop"])); stop = max(stop, entry * (1 - P["max_stop"]))
    return {"i": i, "time": df.index[i], "setup": setup, "price": round(entry, 4), "chg_pct": round((entry / pc - 1) * 100, 1),
            "stop": round(stop, 4), "t1": round(entry * 1.5, 4), "t2": round(entry * 2, 4),
            "cum_dollar": round(float(x["cum_d"][i])), "prior_high": round(float(x["prior_high"][i]), 4), **kw}


def _ok_time(x, i):
    return i >= x["rs"] and x["hm"][i] <= P["last_entry"] and x["C"][i] <= P["max_px"]


def sig_hod(df, x, pc, bar_min, vol_mult=5.0, min_up=0.20, min_d=200_000, name="HOD_5X"):
    """New day high (premarket incl.) on a 5-min volume burst >= vol_mult x, up >= min_up."""
    out, n5 = [], max(1, 5 // bar_min)
    lb = max(2, P["stop_lookback"] // bar_min)
    for i in range(1, x["n"]):
        if not _ok_time(x, i) or x["C"][i] / pc - 1 < min_up or x["C"][i] <= x["prior_high"][i] or x["cum_d"][i] < min_d:
            continue
        v5 = x["V"][max(x["rs"], i - n5 + 1): i + 1].sum(); b = x["base"][i] * n5
        if b <= 0 or v5 < vol_mult * b:
            continue
        out.append(_mk(df, x, i, pc, float(x["L"][max(0, i - lb): i + 1].min()), name, rvol5=round(v5 / b, 1)))
    return out


def sig_surge(df, x, pc, bar_min, name="SURGE_EARLY"):
    """FIRST single-bar surge: up 10-60%, new day high, that bar's volume >= 10x the per-bar norm, $50K traded. Once/day."""
    for i in range(1, x["n"]):
        if not _ok_time(x, i):
            continue
        up = x["C"][i] / pc - 1
        if not (0.10 <= up <= 0.60) or x["C"][i] <= x["prior_high"][i] or x["cum_d"][i] < 50_000:
            continue
        b = x["base"][i]
        if b > 0 and x["V"][i] >= 10 * b and x["C"][i] > x["O"][i]:
            return [_mk(df, x, i, pc, float(min(x["L"][i], x["L"][i - 1])), name, rvol1=round(x["V"][i] / b, 1))]
    return []


def sig_halt_resume(df, x, pc, bar_min, name="HALT_RESUME"):
    """Gap >= 5 min between RTH bars (LULD-halt proxy) right after a bar at the day high, up >= 20%;
    enter if the resume bar closes at/above the pre-halt close. Stop = resume bar low."""
    out = []
    for i in range(x["rs"] + 1, x["n"]):
        if not _ok_time(x, i) or x["gap_min"][i] < 4 + bar_min or x["hm"][i] < "09:35":
            continue
        pre = i - 1
        if x["C"][pre] / pc - 1 < 0.20 or x["H"][pre] < 0.97 * max(x["prior_high"][pre], x["H"][pre]) or x["cum_d"][pre] < 100_000:
            continue
        if x["C"][i] >= x["C"][pre]:
            out.append(_mk(df, x, i, pc, float(x["L"][i]), name, halt_min=int(x["gap_min"][i])))
    return out


def sig_dip_rip(df, x, pc, bar_min, name="DIP_RIP"):
    """First pullback after the first spike: day high >= +30% with $200K traded, pullback 12-45% off the high that
    holds above prior close +10%, then a bar closes above the high of every bar since the pullback low (>= 2 bars later).
    Stop = pullback low. Once/day."""
    hod_i, pl_i = None, None
    for i in range(x["rs"], x["n"]):
        h = x["H"][i]
        if hod_i is None or h > x["H"][hod_i]:
            if hod_i is not None and pl_i is not None:
                pass
            hod_i, pl_i = i, None
            continue
        if x["H"][hod_i] / pc - 1 < 0.30 or x["cum_d"][i] < 200_000:
            continue
        if pl_i is None or x["L"][i] < x["L"][pl_i]:
            pl_i = i
            continue
        depth = 1 - x["L"][pl_i] / x["H"][hod_i]
        if not (0.12 <= depth <= 0.45) or x["L"][pl_i] < pc * 1.10 or i - pl_i < 2 or not _ok_time(x, i):
            continue
        if x["C"][i] > x["H"][pl_i:i].max():
            return [_mk(df, x, i, pc, float(x["L"][pl_i]) * 0.995, name, pullback_pct=round(depth * 100, 1))]
    return []


def sig_pmh(df, x, pc, bar_min, name="PMH_BREAK"):
    """Premarket gapper: opens >= +15% over prior close; first RTH bar 09:30-10:30 that closes above the premarket high
    and every RTH high so far. Stop = RTH low so far (opening range low)."""
    if x["rs"] >= x["n"] or not math.isfinite(x["pmh"]) or x["O"][x["rs"]] / pc - 1 < 0.15:
        return []
    for i in range(x["rs"], x["n"]):
        if x["hm"][i] > "10:30" or not _ok_time(x, i):
            break
        if x["C"][i] > x["pmh"] and x["C"][i] > x["prior_high"][i] and x["cum_d"][i] >= 50_000:
            return [_mk(df, x, i, pc, float(x["L"][x["rs"]: i + 1].min()), name, pm_high=round(x["pmh"], 4))]
    return []


# ---------------------------------------------------------------- GAPPER_10 (2026-11-18): news-driven big gappers, prior close $0.50-$10
# Rahul 2026-11-18: flag runners like SLS ($7.47 -> $34.19 on 2026-11-17) that the sub-$2 scanner can't see.
# Universe: prior close G.pc_min..G.pc_max, opening print >= G.gap_min over prior close, RTH $ volume >= G.min_cum_d (Yahoo has no
# premarket volume, so dollar volume is measured from the 09:30 print on). Setups: GAP_PMH (close over premarket high), GAP_ORB1/5
# (close over the first 1/5-minute opening-range high), GAP_DIPRIP (first pullback that holds, then break). Params tuned in
# gapper/backtest.py; live values from live_config "gapper".
G = dict(gap_min=0.40, pc_min=0.50, pc_max=10.0, px_max=60.0, min_cum_d=300_000, min_rvol=0.0, win_end="10:30",
         pb_min=0.08, pb_max=0.35, hold_frac=0.5, diprip_end="11:00", pm_gap_min=0.30,
         run_up=0.20, run_end="10:30", require_pmh=False, vol_x=0.0, stop_lb=10, pmh_gap_min=1.0)


def _gap_gate(x, pc, adv, gap_min=None):
    """True when the stock qualifies as a big gapper at the open (known at 09:30:xx): prior close band + gap."""
    if not (G["pc_min"] <= pc <= G["pc_max"]) or x["rs"] >= x["n"]:
        return False
    return x["O"][x["rs"]] / pc - 1 >= (G["gap_min"] if gap_min is None else gap_min)


def _gap_vol_ok(x, i, adv):
    if x["cum_d"][i] < G["min_cum_d"]:
        return False
    if G.get("min_rvol") and adv:
        return float((x["V"][x["rs"]: i + 1]).sum()) >= G["min_rvol"] * adv
    return True


def _gap_time_ok(x, i, end):
    return i >= x["rs"] and x["hm"][i] <= end and x["C"][i] <= G["px_max"]


def sig_gap_pmh(df, x, pc, bar_min, adv=0.0, name="GAP_PMH"):
    """Gapper: first RTH 1-min CLOSE above the premarket high (and every RTH high so far) before win_end. Stop = RTH low so far."""
    if not _gap_gate(x, pc, adv, G["pmh_gap_min"]) or not math.isfinite(x["pmh"]):
        return []
    for i in range(x["rs"], x["n"]):
        if x["hm"][i] > G["win_end"]:
            break
        if not _gap_time_ok(x, i, G["win_end"]) or not _gap_vol_ok(x, i, adv):
            continue
        if x["C"][i] > x["pmh"] and x["C"][i] > x["prior_high"][i]:
            return [_mk(df, x, i, pc, float(x["L"][x["rs"]: i + 1].min()), name, pm_high=round(x["pmh"], 4))]
    return []


def _sig_gap_orb(df, x, pc, bar_min, n, name, adv=0.0):
    """Gapper: first 1-min close above the first-n-minute opening-range high (after the range completes) before win_end."""
    if not _gap_gate(x, pc, adv) or x["rs"] + n >= x["n"]:
        return []
    orh = float(x["H"][x["rs"]: x["rs"] + n].max()); orl = float(x["L"][x["rs"]: x["rs"] + n].min())
    for i in range(x["rs"] + n, x["n"]):
        if x["hm"][i] > G["win_end"]:
            break
        if not _gap_time_ok(x, i, G["win_end"]) or not _gap_vol_ok(x, i, adv):
            continue
        if x["C"][i] > orh:
            return [_mk(df, x, i, pc, orl, name, or_high=round(orh, 4))]
    return []


def sig_gap_diprip(df, x, pc, bar_min, adv=0.0, name="GAP_DIPRIP"):
    """Gapper dip-and-rip: RTH high, then a pullback of pb_min..pb_max off it whose low holds above pc + hold_frac * the gap,
    then a 1-min close above the high of every bar since the pullback low (>= 2 bars later). Stop = pullback low. Once/day."""
    if not _gap_gate(x, pc, adv):
        return []
    hold = pc + G["hold_frac"] * (x["O"][x["rs"]] - pc)
    hod_i, pl_i = None, None
    for i in range(x["rs"], x["n"]):
        if x["hm"][i] > G["diprip_end"]:
            break
        h = x["H"][i]
        if hod_i is None or h > x["H"][hod_i]:
            hod_i, pl_i = i, None
            continue
        if pl_i is None or x["L"][i] < x["L"][pl_i]:
            pl_i = i
            continue
        depth = 1 - x["L"][pl_i] / x["H"][hod_i]
        if not (G["pb_min"] <= depth <= G["pb_max"]) or x["L"][pl_i] < hold or i - pl_i < 2:
            continue
        if not _gap_time_ok(x, i, G["diprip_end"]) or not _gap_vol_ok(x, i, adv):
            continue
        if x["C"][i] > x["H"][pl_i:i].max():
            return [_mk(df, x, i, pc, float(x["L"][pl_i]) * 0.995, name, pullback_pct=round(depth * 100, 1))]
    return []


def sig_gap_run(df, x, pc, bar_min, adv=0.0, name="GAP_RUN"):
    """Gapper continuation: after the gap, the first 1-min CLOSE that is run_up (e.g. +20%) above the 09:30 opening print AND a new
    day high (premarket included when require_pmh) on >= vol_x times the average bar volume so far, before run_end.
    Stop = lowest low of the last stop_lb bars (clamped 5-25% by _mk). Once/day."""
    if not _gap_gate(x, pc, adv):
        return []
    o = float(x["O"][x["rs"]])
    for i in range(x["rs"] + 1, x["n"]):
        if x["hm"][i] > G["run_end"]:
            break
        if not _gap_time_ok(x, i, G["run_end"]) or not _gap_vol_ok(x, i, adv):
            continue
        if x["C"][i] < o * (1 + G["run_up"]) or x["C"][i] <= x["prior_high"][i]:
            continue
        if G["require_pmh"] and math.isfinite(x["pmh"]) and x["C"][i] <= x["pmh"]:
            continue
        n_b = max(1, i - x["rs"])
        if G["vol_x"] and x["V"][i] < G["vol_x"] * (float(x["V"][x["rs"]: i].sum()) / n_b):
            continue
        return [_mk(df, x, i, pc, float(x["L"][max(x["rs"], i - G["stop_lb"]): i + 1].min()), name, run_from_open=round(x["C"][i] / o - 1, 3))]
    return []


GAP_SETUPS = ("GAP_PMH", "GAP_ORB1", "GAP_ORB5", "GAP_DIPRIP", "GAP_RUN")


SETUPS = {
    "HOD_5X": lambda df, x, pc, bm: sig_hod(df, x, pc, bm, 5.0, name="HOD_5X"),
    "HOD_3X": lambda df, x, pc, bm: sig_hod(df, x, pc, bm, 3.0, name="HOD_3X"),
    "SURGE_EARLY": sig_surge,
    "HALT_RESUME": sig_halt_resume,
    "DIP_RIP": sig_dip_rip,
    "PMH_BREAK": sig_pmh,
    "GAP_PMH": sig_gap_pmh,
    "GAP_ORB1": lambda df, x, pc, bm, adv=0.0: _sig_gap_orb(df, x, pc, bm, 1, "GAP_ORB1", adv),
    "GAP_ORB5": lambda df, x, pc, bm, adv=0.0: _sig_gap_orb(df, x, pc, bm, 5, "GAP_ORB5", adv),
    "GAP_DIPRIP": sig_gap_diprip,
    "GAP_RUN": sig_gap_run,
}
LIVE_SETUPS: List[str] = ["PMH_BREAK", "HOD_3X"]  # overridden by penny/live_config.json (written by `research`)
LIVE_EXIT: Optional[str] = None              # None -> DEFAULT_EXIT
LIVE_CONFIG_JSON = os.path.join(SCAN_DIR, "penny", "live_config.json")


def signals(df: pd.DataFrame, pc: float, adv: float = 0.0, bar_min: int = 1, setups=None) -> List[Dict[str, Any]]:
    """Signals for one symbol-day from the given setups (default: live setups), merged in time order."""
    if df is None or df.empty or not pc:
        return []
    setups = setups or LIVE_SETUPS
    if isinstance(setups, str):
        setups = [setups]
    gap_ok = G["pc_min"] <= pc <= G["pc_max"]
    pen_ok = P["min_pc"] <= pc <= P["max_pc"]
    x = _ctx(df, pc, adv, bar_min)
    out, seen = [], set()
    for s in setups:
        if s in GAP_SETUPS:
            if not gap_ok:
                continue
            gs = SETUPS[s](df, x, pc, bar_min, adv)
        else:
            if not pen_ok:
                continue
            gs = SETUPS[s](df, x, pc, bar_min)
        for g in gs:
            if g["i"] not in seen:
                seen.add(g["i"]); out.append(g)
    return sorted(out, key=lambda g: g["i"])


# ---------------------------------------------------------------- GAPPER_10 live scan (2026-11-18)
GAPPER_CFG: Dict[str, Any] = {"enabled": True, "flag_gap": 0.50, "mega_gap": 1.00, "min_pm_bars": 3, "min_adv_dollar": 50_000,
                              "alert_setups": ["GAP_PMH", "GAP_RUN"], "scan_until": "09:45", "screen_min_chg": 40.0}
GAPPER_DIR = os.path.join(SCAN_DIR, "gapper")


def _gap_universe(today: Optional[str] = None) -> List[str]:
    """Listed US names whose last daily close is $0.35-$12 and 20-day avg $ volume >= min_adv_dollar (prefilter only)."""
    path = os.path.join(SCAN_DIR, "penny", "data", "daily.pkl")
    d = pd.read_pickle(path).sort_values(["sym", "Date"])
    if today:  # only sessions before the scan day (replays / a daily file that already holds today's bar)
        d = d[pd.to_datetime(d.Date).dt.strftime("%Y-%m-%d") < today]
    t = d.groupby("sym").tail(20)
    a = t.groupby("sym").agg(pc=("Close", "last"), v=("Volume", "mean"))
    a["dv"] = a.v * a.pc
    return list(a[(a.pc.between(0.35, 12.0)) & (a.dv >= GAPPER_CFG["min_adv_dollar"])].index)


def _gap_bars(syms: List[str], now) -> Dict[str, pd.DataFrame]:
    """1-minute bars incl. pre/post for the previous + current session (explicit window when replaying a past day)."""
    import yfinance as yf
    out: Dict[str, pd.DataFrame] = {}
    real_today = datetime.now(ET).date()
    kw = dict(period="2d") if now.date() == real_today else dict(
        start=(now.date() - timedelta(days=5)).strftime("%Y-%m-%d"), end=(now.date() + timedelta(days=1)).strftime("%Y-%m-%d"))
    for i in range(0, len(syms), 300):
        ch = syms[i:i + 300]
        try:
            d = yf.download(ch, interval="1m", prepost=True, group_by="ticker", progress=False, auto_adjust=False,
                            threads=True, **kw)
        except Exception as e:
            print(f"gapper bars chunk failed: {e}", file=sys.stderr); continue
        for sy in ch:
            try:
                df = (d[sy] if isinstance(d.columns, pd.MultiIndex) else d)[["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Close"])
                if df.empty:
                    continue
                df.index = (df.index.tz_localize("UTC") if df.index.tz is None else df.index).tz_convert(ET)
                out[sy] = df[df.index <= pd.Timestamp(now)]
            except Exception:
                pass
    return out


def _split_session(df: pd.DataFrame, today: str):
    """-> (prior regular close, today's bars) from a multi-session 1m frame; None when there is no prior session."""
    day = df.index.strftime("%Y-%m-%d")
    prev = df[(day < today) & (df.index.strftime("%H:%M") < "16:00") & (df.index.strftime("%H:%M") >= "09:30")]
    if prev.empty:
        return None, df[day == today]
    return float(prev["Close"].iloc[-1]), df[day == today]


def gapper_scan(now, today: str, hm: str, persist: bool = True) -> Dict[str, Any]:
    """Find big gappers (prior close $0.50-$10, price >= +flag_gap over it) and return {sym: (pc, df_today, flag_info)}.
    Heavy universe download only before scan_until (premarket + open); later only the day's flagged set + the Yahoo screener."""
    cfg = GAPPER_CFG
    flagged_path = os.path.join(GAPPER_DIR, f"flagged_{today}.json")
    try:
        flagged = json.load(open(flagged_path))
    except Exception:
        flagged = {}
    syms: List[str] = []
    if hm <= cfg["scan_until"] or not flagged:
        if hm <= "11:30":
            syms = _gap_universe(today)
    else:
        try:  # RTH: add fresh screener hits to the day's set
            import yfinance as yf
            from yfinance import EquityQuery as Q
            q = Q("and", [Q("gt", ["percentchange", cfg["screen_min_chg"]]), Q("lt", ["intradayprice", 20]),
                          Q("eq", ["region", "us"]), Q("gt", ["dayvolume", 100000])])
            r = yf.screen(q, sortField="percentchange", sortAsc=False, size=100)
            listed = _listed()
            syms += [x["symbol"] for x in r.get("quotes", []) if x.get("symbol") in listed]
        except Exception:
            pass
    syms = sorted(set(syms) | set(flagged))
    bars = _gap_bars(syms, now) if syms else {}
    out: Dict[str, Any] = {}
    changed = False
    for sy, df in bars.items():
        pc, tdf = _split_session(df, today)
        if not pc or tdf.empty or not (G["pc_min"] <= pc <= G["pc_max"]):
            continue
        last = float(tdf["Close"].iloc[-1]); gap = last / pc - 1
        hh = tdf.index.strftime("%H:%M")
        pm = tdf[hh < "09:30"]; rth = tdf[hh >= "09:30"]
        rth_d = float((rth["Close"] * rth["Volume"]).sum()) if len(rth) else 0.0
        open_gap = float(rth["Open"].iloc[0]) / pc - 1 if len(rth) else None
        hit = max(gap, open_gap or 0.0) >= cfg["flag_gap"] and gap >= 0.6 * cfg["flag_gap"]  # still gapped now
        if sy not in flagged and hit:
            if len(pm) < cfg["min_pm_bars"] and not len(rth):
                continue  # premarket: need some trade activity (Yahoo has no premarket volume)
            if len(rth) and rth_d < G["min_cum_d"] * 0.5 and len(pm) < cfg["min_pm_bars"]:
                continue
            flagged[sy] = {"first_flag": now.strftime("%H:%M"), "first_price": round(last, 4), "pc": round(pc, 4)}; changed = True
        if sy in flagged:
            out[sy] = (pc, tdf, {"gap": gap, "pm_bars": len(pm), "pm_high": float(pm["High"].max()) if len(pm) else None,
                                 "rth_dollar": rth_d, "last": last, "hi": float(tdf["High"].max()), **flagged[sy]})
    if changed and persist:
        os.makedirs(GAPPER_DIR, exist_ok=True)
        _atomic(flagged_path, flagged)
    return out


def _gap_news(sym: str) -> Dict[str, Any]:
    """Best-effort Yahoo headlines (endpoint has been down; failure just sets news_checked False)."""
    try:
        import yfinance as yf
        n = yf.Ticker(sym).news or []
        heads = [((x.get("content") or x).get("title") or "")[:110] for x in n[:3]]
        return {"news_checked": True, "news": [h for h in heads if h]}
    except Exception:
        return {"news_checked": False, "news": []}


# ---------------------------------------------------------------- live
def _atomic(path, obj):
    d = os.path.dirname(path); fd, tmp = tempfile.mkstemp(dir=d, suffix=".tmp")
    with os.fdopen(fd, "w") as fh:
        json.dump(obj, fh, indent=2, default=str)
    os.replace(tmp, path)


def _load_book(today):
    try:
        b = json.load(open(BOOK_JSON))
    except Exception:
        b = {"tiers": {k: {"cash": v, "realized": 0.0, "open": [], "closed": []} for k, v in TIERS.items()}}
    if b.get("date") != today:
        b["date"] = today; b["entries_today"] = {}; b["signals_taken"] = []
        for t in b["tiers"].values():
            t["daily_pnl"] = 0.0; t["stopped_out_today"] = False; t["losses_today"] = 0
    return b


def _csv(row):
    new = not os.path.exists(TRADES_CSV)
    with open(TRADES_CSV, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in CSV_FIELDS})


def _notes(sym) -> Dict[str, Any]:
    n = {}
    try:
        sys.path.insert(0, SCAN_DIR)
        from lib import dilution
        d = dilution.check(sym, days=30); n["dilution"] = d.get("risk")
        if d.get("filings"):
            n["filings"] = [f.get("form") for f in d["filings"]][:4]
    except Exception:
        n["dilution"] = "unknown"
    try:
        import yfinance as yf
        sp = yf.Ticker(sym).splits
        sp = sp[sp.index > pd.Timestamp.now(tz=ET) - pd.Timedelta(days=180)]
        if len(sp):
            n["recent_split"] = f"{sp.index[-1].date()} ratio {sp.iloc[-1]}"
    except Exception:
        pass
    return n


_SEC_MEMO: Dict[tuple, Any] = {}


def _sec_check(sym, day, asof) -> Optional[Dict[str, Any]]:
    """2026-12-01 SEC filing filter (penny/sec_filter.py), filings accepted <= asof only. Fail-open (None)."""
    try:
        k = (sym, str(day), str(asof))
        if k not in _SEC_MEMO:
            pdir = os.path.join(SCAN_DIR, "penny")
            if pdir not in sys.path:
                sys.path.insert(0, pdir)
            import sec_filter
            a = pd.Timestamp(asof)
            a = (a.tz_localize(ET) if a.tzinfo is None else a.tz_convert(ET)).to_pydatetime()
            _SEC_MEMO[k] = sec_filter.check(sym, str(day)[:10], a)
        return _SEC_MEMO[k]
    except Exception:
        return None


def _sec_notes(r) -> Dict[str, Any]:
    n: Dict[str, Any] = {}
    if not r:
        return n
    if r.get("skip"):
        n["corporate_action"] = r.get("reason")
    if r.get("dilution_flag"):
        n["sec_caution"] = "dilution caution: " + "; ".join((r.get("dilution_reasons") or [])[:3])
    return n


def live(dry_run=False, now=None) -> Dict[str, Any]:
    """2026-12-01 wrapper: NYSE holiday guard + half-day last_entry/eod (restored afterwards)."""
    now = now or datetime.now(ET)
    if MCAL is not None:
        try:
            if not MCAL.is_trading_day(now):
                hm = now.strftime("%H:%M")
                why = MCAL.holiday_name(now) if now.weekday() < 5 else "weekend"
                return {"as_of": now.isoformat(timespec="seconds"), "mode": "PAPER", "alerts": [], "watching": [],
                        "opened": [], "events": [], "market_closed": True,
                        "note": "outside session" if now.weekday() >= 5 else f"market closed ({why})"}
        except Exception:
            pass
    saved = {k: P[k] for k in ("last_entry", "eod")}
    try:
        with _book_lock(timeout=240 if not dry_run else 0):  # 2026-12-01: shared with the 1-min `fast` entry loop
            return _live_impl(dry_run=dry_run, now=now)
    finally:
        P.update(saved)


class _book_lock:
    """fcntl lock on penny_runner_book.lock so `live` (every 5 min) and `fast` (every 60 s) never interleave
    read-modify-write of the paper book / reported_*.json. timeout=0 -> don't lock (dry runs, tests).
    Raises TimeoutError if not acquired in time."""
    PATH = os.path.join(TRADING, "penny_runner_book.lock")

    def __init__(self, timeout: float = 60.0):
        self.timeout = timeout; self.fh = None

    def __enter__(self):
        if not self.timeout:
            return self
        import fcntl, time as _t
        self.fh = open(self.PATH, "a+")
        end = _t.monotonic() + self.timeout
        while True:
            try:
                fcntl.flock(self.fh, fcntl.LOCK_EX | fcntl.LOCK_NB); return self
            except BlockingIOError:
                if _t.monotonic() >= end:
                    self.fh.close(); self.fh = None
                    raise TimeoutError("penny book busy")
                _t.sleep(0.5)

    def __exit__(self, *a):
        if self.fh is not None:
            import fcntl
            fcntl.flock(self.fh, fcntl.LOCK_UN); self.fh.close(); self.fh = None
        return False


def _live_impl(dry_run=False, now=None) -> Dict[str, Any]:
    now = now or datetime.now(ET)
    today = now.strftime("%Y-%m-%d"); hm = now.strftime("%H:%M")
    res = {"as_of": now.isoformat(timespec="seconds"), "mode": "PAPER", "alerts": [], "watching": [], "opened": [], "events": []}
    _end = MCAL.close_relative_hm("16:05", now) if MCAL is not None else "16:05"
    if now.weekday() >= 5 or hm < "04:00" or hm > _end:
        res["note"] = "outside session"; return res
    _load_live_config()
    _dt = _day_times(now)  # half day: last_entry 12:45, eod 12:55 (after live_config rules are applied)
    if _dt:
        P.update(_dt); res["half_day"] = {"close_et": MCAL.close_hm(now), **_dt}
    ex_name = LIVE_EXIT or DEFAULT_EXIT
    res["live_setups"] = LIVE_SETUPS; res["live_exit"] = ex_name
    cands = candidates()
    syms = [c["symbol"] for c in cands]
    book = _load_book(today)
    open_syms = sorted({p["symbol"] for t in book["tiers"].values() for p in t["open"]})
    allsyms = sorted(set(syms) | set(open_syms))
    bars = bars_1m(allsyms); adv = adv20(allsyms) if allsyms else {}
    bars = {k: v[v.index <= pd.Timestamp(now)] for k, v in bars.items()}  # never look past "now" (replays/tests)
    try:
        sys.path.insert(0, SCAN_DIR)
        from lib import halts
        recs, feed_ok = halts.fetch()
    except Exception:
        halts, recs, feed_ok = None, [], False
    cinfo = {c["symbol"]: c for c in cands}
    gaps: Dict[str, Any] = {}
    if GAPPER_CFG.get("enabled"):
        try:
            gaps = gapper_scan(now, today, hm, persist=not dry_run)
        except Exception as e:
            res["gapper_error"] = str(e)[:200]
        res["gapper_flagged"] = {k: {"gap_pct": round(v[2]["gap"] * 100, 1), "price": round(v[2]["last"], 4)} for k, v in gaps.items()}
    # ---- manage open paper positions
    for tk, tb in book["tiers"].items():
        still = []
        for p in tb["open"]:
            df = bars.get(p["symbol"])
            if df is None or df.empty:
                still.append(p); continue
            last = pd.Timestamp(p["last_bar"])
            seg = df[(df.index > last) & (df.index <= pd.Timestamp(now) - pd.Timedelta(minutes=1))]  # completed bars only
            ev = []; done = False
            allL = df["Low"]; VW = pd.Series(_vwap(df), index=df.index)
            et = pd.Timestamp(p["entry_time"])
            for t, r in seg.iterrows():
                win = list(allL[(allL.index >= et) & (allL.index < t)])
                pv = VW[VW.index < t]
                done = step(p, t, r.Open, r.High, r.Low, r.Close, win, ev, eod=t.strftime("%H:%M") >= P["eod"],
                            vwap=float(pv.iloc[-1]) if len(pv) else None, v=float(r.Volume))
                p["last_bar"] = str(t)
                if done:
                    break
            for e in ev:
                if "cash_in" in e:  # 2026-12-01 pess ledger: cash moves to the cent, net of sale fees
                    tb["cash"] = round(tb["cash"] + e["cash_in"], 2); tb["realized"] = round(tb["realized"] + e["pnl"], 2)
                    tb["daily_pnl"] = round(tb["daily_pnl"] + e["pnl"], 2)
                else:
                    tb["cash"] += e["qty"] * e["price"]; tb["realized"] += e["pnl"]; tb["daily_pnl"] += e["pnl"]
                row = {"time": e["time"], "tier": tk, "strategy": "PENNY_RUNNER", "symbol": p["symbol"], "event": e["event"],
                       "side": "sell", "qty": e["qty"], "price": e["price"], "stop": round(p["stop"], 4), "r_multiple": e["r"],
                       "realized_pnl": e["pnl"], "tier_cash": round(tb["cash"], 2), "reason": e["reason"]}
                res["events"].append(row)
                if not dry_run:
                    _csv(row)
            if done:
                p["closed_at"] = p["last_bar"]; tb["closed"].append(p)
                if PRV is not None:  # 2026-12-01: weekly -3R stop / 15% program drawdown stop bookkeeping
                    try:
                        PRV.record_close(tb, p, now)
                    except Exception:
                        pass
                if p["realized"] < 0:
                    tb["losses_today"] = tb.get("losses_today", 0) + 1
                    ml = int(P.get("max_losses_day", 1) or 0)
                    if ml and tb["losses_today"] >= ml:
                        tb["stopped_out_today"] = True  # daily lockout after max_losses_day losing trades
            else:
                still.append(p)
        tb["open"] = still
    # ---- detect
    work = [(s, bars.get(s), cinfo[s]["prev_close"], adv.get(s, 0.0), None, None) for s in syms]
    gadv = adv20(list(gaps)) if gaps else {}
    try:
        _rep0 = json.load(open(os.path.join(SCAN_DIR, f"reported_{today}.json"))).get("penny_runner", {})
    except Exception:
        _rep0 = {}
    for gs_, (gpc, gdf, ginfo) in gaps.items():
        # 1) the premarket / open FLAG (alert only): fires once per symbol per day
        fa = {"symbol": gs_, "key": f"{gs_}|GAP_FLAG", "setup": "GAP_FLAG", "price": round(ginfo["last"], 4), "prev_close": round(gpc, 4),
              "chg_pct": round(ginfo["gap"] * 100, 1), "hod": round(ginfo["hi"], 4), "flag_time": ginfo["first_flag"],
              "pm_high": ginfo["pm_high"], "pm_bars": ginfo["pm_bars"], "rth_dollar": round(ginfo["rth_dollar"]),
              "mega": ginfo["gap"] >= GAPPER_CFG["mega_gap"],
              "book": "alert-only (no paper entry)",
              "plan": ("ALERT ONLY: big gappers usually fade (30-day test: buying the open, the opening-range break or the premarket-high break lost money). "
                       "Only a confirmed run (GAP_RUN: +30% above the open) is flagged as a possible entry; stop under the pullback low, "
                       "sell 1/3 at +50% and +100%, trail under the 10-min low")}
        if fa["key"] not in _rep0:  # first time today: add dilution / split / news notes (network calls)
            fa.update(_notes(gs_)); fa.update(_gap_news(gs_))
            if P.get("sec_skip"):
                fa.update(_sec_notes(_sec_check(gs_, today, now)))
        res["alerts"].append(fa)
        # 2) confirmation setups on the same name (still alert-only until they pass the paper test)
        work.append((gs_, gdf, gpc, gadv.get(gs_, 0.0), GAPPER_CFG["alert_setups"], "gap"))
    for s, df, c_pc, c_adv, g_setups, kind in work:
        if df is None or df.empty:
            continue
        c = {"prev_close": c_pc}
        sigs = signals(df, c["prev_close"], c_adv, 1, g_setups)
        last_px = float(df["Close"].iloc[-1])
        info = {"symbol": s, "price": round(last_px, 4), "prev_close": round(c["prev_close"], 4),
                "chg_pct": round((last_px / c["prev_close"] - 1) * 100, 1), "hod": round(float(df["High"].max()), 4)}
        fresh = [g for g in sigs if (now - g["time"].to_pydatetime()) <= timedelta(minutes=P["fresh_min"])]
        if not fresh:
            info["first_signal"] = sigs[0]["time"].strftime("%H:%M") if sigs else None
            res["watching"].append(info); continue
        g = fresh[-1]
        if last_px <= g["stop"]:  # already back under the setup's stop -> signal failed, no alert/entry
            info["failed_signal"] = g["time"].strftime("%H:%M"); res["watching"].append(info); continue
        hs = halts.status(s, recs, now, feed_ok) if halts else {"safe_to_enter": False, "feed_ok": False,
                                                                 "reason": "halt feed unavailable - treat as unknown"}
        if hs.get("halted") or hs.get("recently_resumed"):
            info["blocked"] = hs.get("reason"); res["watching"].append(info); continue
        alert = {**info, "key": (f"{s}|{g.get('setup')}" if kind else s), "setup": g.get("setup"), "signal_time": g["time"].strftime("%H:%M"), "entry": round(last_px, 4), "stop": g["stop"],
                 "stop_pct": round((1 - g["stop"] / last_px) * 100, 1), "t1_+50%": round(last_px * 1.5, 4),
                 "t2_+100%": round(last_px * 2, 4), "rvol": g.get("rvol5") or g.get("rvol1"), "cum_dollar": g["cum_dollar"],
                 "first_signal_today": sigs[0]["time"].strftime("%H:%M"), "halt": hs.get("reason"),
                 "plan": PLAN_TEXT.get(EXIT_BY_SETUP.get(g.get("setup"), ex_name), ex_name)}
        alert.update(_notes(s))
        res["alerts"].append(alert)
        if P.get("sec_skip"):  # 2026-12-01: tender offer / fixed-price deal -> price pinned, not momentum: alert, no paper entry
            _sr = _sec_check(s, today, now)
            alert.update(_sec_notes(_sr))
            if _sr and _sr.get("skip"):
                alert["book"] = "skipped (SEC filing: tender offer / fixed-price deal - price pinned, not momentum)"; continue
        if kind == "gap" and alert.get("recent_split"):  # a fresh (reverse) split makes the "gap" a data artifact -> never paper-trade it
            try:
                if (now.date() - datetime.strptime(alert["recent_split"][:10], "%Y-%m-%d").date()).days <= 10:
                    alert["book"] = "skipped (split in last 10 days: gap may be an artifact)"; continue
            except Exception:
                pass
        # ---- paper entries
        if g.get("setup") in ALERT_ONLY:  # alert fires/delivers, but the paper book doesn't trade this setup
            alert["book"] = "alert-only (no paper entry)"; continue
        if s in open_syms or hm > P["last_entry"]:
            continue
        _paper_enter(book, s, g, last_px, float(df["High"].iloc[-1]), df.index[-1], ex_name, res, alert, dry_run,
                     now=now, pc=c_pc, df=df, halt=hs)
    res["book"] = {k: {"cash": round(v["cash"], 2), "realized": round(v["realized"], 2), "daily_pnl": round(v["daily_pnl"], 2),
                       "open": [{x: p[x] for x in ("symbol", "qty", "entry", "stop", "stage")} for p in v["open"]]}
                   for k, v in book["tiers"].items()}
    if not dry_run:
        book["updated_at"] = now.isoformat(timespec="seconds"); _atomic(BOOK_JSON, book)
        res["undelivered_alerts"] = _write_reported(today, res)
    return res


def _write_reported(today: str, res: Dict[str, Any]) -> List[str]:
    """Merge alerts (first writer wins) and trade events (by key) into reported_<today>.json; return undelivered alert keys."""
    rp = os.path.join(SCAN_DIR, f"reported_{today}.json")
    try:
        rep = json.load(open(rp))
    except Exception:
        rep = {"tickers": [], "reported": {}, "delivered_to_rahul": []}
    pr = rep.setdefault("penny_runner", {}); rep.setdefault("penny_delivered_to_rahul", [])
    for a in res.get("alerts", []):
        pr.setdefault(a.get("key", a["symbol"]), {**a, "first_alert": res["as_of"]})
    for e in res.get("opened", []) + res.get("events", []):
        rep.setdefault("penny_trade_events", [])
        key = f"{e['tier']}|{e['symbol']}|{e['event']}|{e['time']}"
        if key not in [x.get("key") for x in rep["penny_trade_events"]]:
            rep["penny_trade_events"].append({**e, "key": key})
    _atomic(rp, rep)
    return [s for s in pr if s not in rep["penny_delivered_to_rahul"]]


def _sig_id(sym: str, g: Dict[str, Any]) -> str:
    return f"{sym}|{g.get('setup')}|{pd.Timestamp(g['time']).strftime('%H:%M')}"


def _review_gate(s, g, last_px, now, pc, df, halt, alert, quote_fn=None, pm_fn=None) -> Dict[str, Any]:
    """2026-12-01 review plan entry gate (FAIL CLOSED). Returns the signal-log row with 'decision' ('pass' or 'skip: ...'),
    the live quote and the 5-min $ volume. Alerts still go out; a skip only blocks the PAPER entry."""
    today = now.strftime("%Y-%m-%d")
    row: Dict[str, Any] = {"logged_at": now.isoformat(timespec="seconds"), "symbol": s, "setup": g.get("setup"),
                           "signal_bar": pd.Timestamp(g["time"]).strftime("%H:%M"), "signal_px": g["price"], "stop": g["stop"],
                           "last_px": round(float(last_px), 4), "prior_close": pc, "source": (alert or {}).get("source", "live_5m")}
    gap = None
    try:
        if df is not None and pc:
            rth = df[df.index.strftime("%H:%M") >= P["start"]]
            if len(rth):
                gap = float(rth["Open"].iloc[0]) / float(pc) - 1
            done = df[df.index < pd.Timestamp(now).floor("min")]
            tail = done[done.index.strftime("%H:%M") >= P["start"]].tail(5)
            row["dv5"] = round(float((tail["Close"] * tail["Volume"]).sum()))
    except Exception:
        pass
    row["open_gap_pct"] = round(gap * 100, 1) if gap is not None else None
    q = PRV.get_quote(s, fetch=quote_fn)
    row.update({k: q.get(k) for k in ("bid", "ask", "bid_size", "ask_size", "spread_pct", "quote_ok", "quote_note")})
    row["quote_source"] = q.get("source")
    pm = PRV.premarket(s, today, fetch=pm_fn)
    row["pm_volume"] = pm.get("pm_volume"); row["pm_dollar_est"] = pm.get("pm_dollar_est")
    if halt is None:
        try:
            from lib import halts as _h
            recs, ok = _h.fetch(); halt = _h.status(s, recs, now, ok)
        except Exception:
            halt = None
    row["halt_feed_ok"] = bool(halt and halt.get("feed_ok")); row["halt_reason"] = (halt or {}).get("reason")
    uok, ufails, uunk = PRV.universe_check(pc, gap, pm.get("pm_dollar_est"), True)
    row["universe_ok"] = uok
    sec_res = _sec_check(s, today, now)
    fv = PRV.sec_filing_vetoes(s, now)
    vt = PRV.vetoes(s, now, sec_res, alert or {}, halt, None, fv)
    row["vetoes"] = vt["vetoes"]; row["unchecked"] = vt["unchecked"]; row["flags"] = vt["flags"]
    why: List[str] = []
    if any("halt feed" in x for x in vt["vetoes"]):
        why.append("halt feed down, no entry")
    why += [x for x in vt["vetoes"] if "halt feed" not in x]
    why += ufails + [f"{u} unavailable (fail closed)" for u in uunk]
    if not q.get("quote_ok"):
        why.append(f"no usable live quote ({q.get('source')}: {q.get('quote_note') or q.get('error')}) (fail closed)")
    elif q["spread_pct"] > PRV.CFG["max_spread_pct"]:
        why.append(f"spread {q['spread_pct']:.2%} > {PRV.CFG['max_spread_pct']:.0%}")
    row["decision"] = "pass" if not why else "skip: " + "; ".join(why[:4])
    row["_quote"] = q
    return row


def _paper_enter(book, s, g, last_px, bar_high, bar_t, ex_name, res, alert=None, dry_run=False, now=None, pc=None, df=None,
                 halt=None, quote_fn=None, pm_fn=None) -> int:
    """Open the PAPER position for signal g in every FREE tier (full buying power, one open position per tier).
    2026-12-01 jemfix: a tier with ANY open penny position never opens another (leftover cash is not enough),
    matching the research book (_book: one position at a time).
    Shared by `live` (5-min) and `fast` (60-s). Honest fill: current price + slip, capped at the forming bar's high + slip.
    Never enters the same signal twice (book['signals_taken']). Returns the number of tiers opened."""
    n_ent = book["entries_today"].get(s, 0)
    sid = _sig_id(s, g)
    taken = book.setdefault("signals_taken", [])
    if n_ent >= P["max_entries_per_sym"] or sid in taken:
        return 0
    if not chase_ok_r(g["price"], g["stop"], last_px):  # 2026-12-01 chase cap in R (off unless live_config sets it)
        if alert is not None:
            alert["book"] = f"skipped (chase cap {P.get('chase_cap_r')}R: {last_px:.4f} vs signal {g['price']})"
        return 0
    review = bool(P.get("review_gates")) and PRV is not None
    sig_row = None
    if review:  # 2026-12-01 review plan: fail-closed gates + live quote; every book signal is logged
        now = now or datetime.now(ET)
        sig_row = _review_gate(s, g, last_px, now, pc, df, halt, alert, quote_fn, pm_fn)
        q = sig_row.pop("_quote", {})
        if sig_row["decision"] != "pass":
            if alert is not None:
                alert["book"] = sig_row["decision"]
                if "halt feed down" in sig_row["decision"]:
                    alert["halt"] = "halt feed down, no entry"
            if not dry_run:
                PRV.log_signal(sig_row)
            res.setdefault("review_skips", []).append({"symbol": s, "decision": sig_row["decision"]})
            return 0
        fill = PRV.entry_from_quote(float(q["ask"]))  # buy at the live ask + size cost (never inside the bar)
        spread_pct = q.get("spread_pct")
    elif P.get("fill_mode", "bar") == "legacy":
        fill = last_px * (1 + cost_side(last_px)); spread_pct = None
    else:  # honest: current price (inside the forming 1-min bar) + slippage, never above that bar's high + slip
        fill = entry_fill(last_px, last_px, max(float(bar_high), float(last_px))); spread_pct = None
    if fill - g["stop"] <= 0:
        if sig_row is not None and not dry_run:
            sig_row["decision"] = f"skip: ask {fill} not above stop {g['stop']}"; PRV.log_signal(sig_row)
        return 0
    ex = EXIT_BY_SETUP.get(g.get("setup"), ex_name)
    n = 0; per_tier: Dict[str, Any] = {}
    for tk, tb in book["tiers"].items():
        if review:
            blk = PRV.entry_block(tb, now)
            if blk:
                per_tier[tk] = blk; continue
            dv5 = (sig_row or {}).get("dv5")
            qty, why, _inf = PRV.size_shares(round(tb["cash"], 2), fill, g["stop"], dv5)
            if qty < 1:
                per_tier[tk] = why; continue
        else:
            if tb.get("stopped_out_today") or tb["open"]:  # one open position per tier (was: only same-symbol)
                continue
            qty = int(min(tb["cash"], TIERS[tk]) // fill)  # full buying power: all available tier cash
            if qty < 1:
                continue
        p = new_pos(s, g, qty, fill, tk, bar_t, ex, 1)
        if review:
            p["fill_mode"] = "pess"; p["spread_pct"] = spread_pct; p["cost_left"] = PRV.cents(qty * fill)
            p["sizing"] = "review 0.5% risk"; p["quote"] = {k: q.get(k) for k in ("source", "bid", "ask", "bid_size", "ask_size")}
            tb["cash"] = round(tb["cash"] - p["cost_left"], 2)
        else:
            tb["cash"] -= qty * fill
        tb["open"].append(p); n += 1; per_tier[tk] = qty
        row = {"time": str(bar_t), "tier": tk, "strategy": "PENNY_RUNNER", "symbol": s, "event": "OPEN", "side": "buy",
               "qty": qty, "price": round(fill, 4), "stop": g["stop"], "realized_pnl": 0, "tier_cash": round(tb["cash"], 2),
               "reason": f"{g.get('setup')} +{g['chg_pct']}% ({ex})" + (" [review sizing 0.5% risk]" if review else "")}
        res["opened"].append(row)
        if not dry_run:
            _csv(row)
    if sig_row is not None:
        sig_row["tiers"] = per_tier
        sig_row["qty_by_tier"] = {k: v for k, v in per_tier.items() if isinstance(v, int)}
        if n:
            sig_row["decision"] = "entered"; sig_row["fill_px"] = fill
            sig_close = pd.Timestamp(g["time"]) + pd.Timedelta(minutes=1)
            sig_row["signal_to_fill_sec"] = round((pd.Timestamp(now) - sig_close).total_seconds(), 1)
        else:
            sig_row["decision"] = "skip: no tier could enter (" + "; ".join(f"{k}: {v}" for k, v in per_tier.items()) + ")"
            if alert is not None:
                alert["book"] = sig_row["decision"]
        if not dry_run:
            PRV.log_signal(sig_row)
    if n:
        book["entries_today"][s] = n_ent + 1; taken.append(sid)
    return n


# ---------------------------------------------------------------- fast: 1-minute PMH_BREAK entry loop (2026-12-01)
# Research 2026-12-01 (penny/fills/RESULTS_2026-12-01.md): on honest fills PMH_BREAK + exit C made +$90 (20 days, $100) when
# entering at the open of the bar after the signal, but -$186 with the old 5-min routine's timing. `fast` checks the live
# book setups on COMPLETED 1-min bars every 60 s and paper-enters at the current price. The 5-min `live` routine keeps doing
# alerts, gappers, and exits; both share the book under _book_lock and never take the same signal twice.
FAST_DIR = os.path.join(SCAN_DIR, "penny", "fast")
FAST_CFG = dict(start="09:30", until="11:00", fresh_sec=150, cands_every_sec=300, min_gap=0.15, max_syms=80)


def _fast_state(today: str) -> Dict[str, Any]:
    try:
        st = json.load(open(os.path.join(FAST_DIR, f"state_{today}.json")))
        return st if st.get("date") == today else {"date": today}
    except Exception:
        return {"date": today}


def _fast_cands(now, st: Dict[str, Any], fetch=None) -> Dict[str, Dict[str, Any]]:
    """Candidates (prior close in the penny band) refreshed every cands_every_sec; names that opened < min_gap are dropped."""
    last = st.get("cands_at")
    if not st.get("cands") or not last or (now - datetime.fromisoformat(last)).total_seconds() >= FAST_CFG["cands_every_sec"]:
        got = (fetch or candidates)()
        cs = dict(st.get("cands") or {})
        for c in sorted(got, key=lambda c: -float(c.get("chg") or 0)):  # biggest movers first (max_syms cap)
            if P["min_pc"] <= c["prev_close"] <= P["max_pc"] and c["symbol"] not in (st.get("dropped") or []):
                cs.setdefault(c["symbol"], {"prev_close": float(c["prev_close"])})
        st["cands"] = cs; st["cands_at"] = now.isoformat(timespec="seconds")
    return st["cands"]


FAST_GAP_SETUPS = ("GAP_PMH", "GAP_RUN")


def _fast_gap_alerts(now, today: str, st: Dict[str, Any], res: Dict[str, Any], bars_fn=None) -> List[Dict[str, Any]]:
    """2026-12-01 jemfix (Rahul approved): the 1-min loop also checks GAP_PMH / GAP_RUN on the day's flagged gapper names
    (gapper/flagged_<day>.json, written by the 5-min live pass) so a JEM-style 10:11 break is alerted within ~1 min instead of
    waiting for the irregular auto-trader pass (which missed JEM's 10-min freshness window). ALERT ONLY: no paper entry,
    no change to entry rules / live_setups (the 5-min `live` pass still owns any GAP_PMH paper entry). Key "SYM|SETUP",
    the same key `live` uses, so _write_reported (first writer wins) + penny_delivered_to_rahul dedupe both passes."""
    try:
        flagged = json.load(open(os.path.join(GAPPER_DIR, f"flagged_{today}.json")))
    except Exception:
        return []
    if not flagged or not GAPPER_CFG.get("enabled", True):
        return []
    hm = now.strftime("%H:%M")
    if hm < "09:31" or hm > max(G["win_end"], G["run_end"]):
        return []
    try:
        rep0 = json.load(open(os.path.join(SCAN_DIR, f"reported_{today}.json"))).get("penny_runner", {})
    except Exception:
        rep0 = {}
    done_keys = set(st.get("gap_alerted") or []) | set(rep0)
    syms = sorted(s for s in flagged if any(f"{s}|{g}" not in done_keys for g in FAST_GAP_SETUPS))
    if not syms:
        return []
    bars = (bars_fn or bars_1m)(syms)
    cutoff = pd.Timestamp(now) - pd.Timedelta(minutes=1)
    out = []
    for sy in syms:
        df = bars.get(sy)
        pc = float((flagged.get(sy) or {}).get("pc") or 0)
        if df is None or df.empty or not pc:
            continue
        df = df[(df.index <= pd.Timestamp(now)) & (df.index.strftime("%Y-%m-%d") == today)]
        done = df[df.index <= cutoff]  # completed bars only
        if done.empty:
            continue
        last_px = float(df["Close"].iloc[-1])
        for setup in FAST_GAP_SETUPS:
            key = f"{sy}|{setup}"
            if key in done_keys:
                continue
            sigs = signals(done, pc, 0.0, 1, [setup])
            if not sigs:
                continue
            g = sigs[0]  # both setups fire once per day
            st.setdefault("gap_alerted", []).append(key); done_keys.add(key)  # decided once: alert now or never
            age_min = (pd.Timestamp(now) - (pd.Timestamp(g["time"]) + pd.Timedelta(minutes=1))).total_seconds() / 60
            if age_min > P["fresh_min"] or last_px <= g["stop"]:
                res.setdefault("gap_stale", []).append(key); continue
            a = {"symbol": sy, "key": key, "setup": setup, "price": round(last_px, 4), "prev_close": round(pc, 4),
                 "chg_pct": round((last_px / pc - 1) * 100, 1), "hod": round(float(df["High"].max()), 4),
                 "signal_time": pd.Timestamp(g["time"]).strftime("%H:%M"), "signal_px": g["price"], "entry": round(last_px, 4),
                 "stop": g["stop"], "stop_pct": round((1 - g["stop"] / last_px) * 100, 1),
                 "t1_+50%": round(last_px * 1.5, 4), "t2_+100%": round(last_px * 2, 4), "cum_dollar": g["cum_dollar"],
                 "pm_high": g.get("pm_high"), "run_from_open": g.get("run_from_open"), "source": "fast_1m_gapper",
                 "book": "alert-only (fast loop gapper alert; no paper entry from this alert)",
                 "plan": "ALERT ONLY (paper research): gapper " + ("broke the premarket high" if setup == "GAP_PMH" else "ran +30% over the open")
                         + "; possible plan: stop under the pullback low, sell 1/3 at +50% and +100%, trail under the 10-min low"}
            try:
                a.update(_notes(sy))
                if P.get("sec_skip"):
                    a.update(_sec_notes(_sec_check(sy, today, now)))
            except Exception:
                pass
            res["alerts"].append(a); out.append(a)
    return out


def fast(dry_run=False, now=None, bars_fn=None, cands_fn=None, quote_fn=None, pm_fn=None) -> Dict[str, Any]:
    """One 1-minute pass: PAPER entries only for the book setups (live_config live_setups minus alert_only/gapper setups).
    Quiet: returns {"quiet": True} when nothing happened. bars_fn/cands_fn are injectable for tests."""
    now = now or datetime.now(ET)
    today = now.strftime("%Y-%m-%d"); hm = now.strftime("%H:%M")
    res: Dict[str, Any] = {"as_of": now.isoformat(timespec="seconds"), "mode": "PAPER", "fast": True, "alerts": [], "opened": [],
                           "events": []}
    if MCAL is not None:
        try:
            if not MCAL.is_trading_day(now):
                res["note"] = "market closed"; return res
        except Exception:
            pass
    if now.weekday() >= 5:
        res["note"] = "market closed"; return res
    saved = {k: P[k] for k in ("last_entry", "eod")}
    try:
        _load_live_config()
        _dt = _day_times(now)
        if _dt:
            P.update(_dt)
        end = min(FAST_CFG["until"], P["last_entry"])
        if hm < FAST_CFG["start"] or hm > end:
            res["note"] = f"outside fast window {FAST_CFG['start']}-{end}"; return res
        setups = [x for x in LIVE_SETUPS if x not in ALERT_ONLY and x not in GAP_SETUPS]
        ex_name = LIVE_EXIT or DEFAULT_EXIT
        os.makedirs(FAST_DIR, exist_ok=True)
        st = _fast_state(today)
        cands = _fast_cands(now, st, cands_fn)
        with _book_lock(timeout=0 if dry_run else 50):
            book = _load_book(today)
            free = [k for k, t in book["tiers"].items() if not t.get("stopped_out_today") and not t["open"]]
            syms = [x for x in cands if x not in (st.get("dropped") or []) and x not in (st.get("signaled") or [])
                    and book["entries_today"].get(x, 0) < P["max_entries_per_sym"]][: FAST_CFG["max_syms"]]
            res["checked"] = len(syms)
            if not setups:
                res["note"] = "no book setups"
            if not setups or not free or not syms:  # nothing can be entered -> no bar requests (Yahoo rate limits)
                res["quiet"] = True
            else:
                bars = (bars_fn or bars_1m)(syms)
                cutoff = pd.Timestamp(now) - pd.Timedelta(minutes=1)
                for x in syms:
                    df = bars.get(x)
                    if df is None or df.empty:
                        continue
                    df = df[df.index <= pd.Timestamp(now)]
                    pc = cands[x]["prev_close"]
                    rth = df[df.index.strftime("%H:%M") >= P["start"]]
                    if len(rth) and float(rth["Open"].iloc[0]) / pc - 1 < FAST_CFG["min_gap"]:
                        st.setdefault("dropped", []).append(x); continue  # PMH_BREAK needs a >= +15% open gap
                    done = df[df.index <= cutoff]  # completed bars only (signal on the 1-min close, as in research)
                    sigs = signals(done, pc, 0.0, 1, setups)
                    if not sigs:
                        continue
                    g = sigs[-1]
                    st.setdefault("signaled", []).append(x)  # PMH_BREAK fires once per day
                    age = (pd.Timestamp(now) - (pd.Timestamp(g["time"]) + pd.Timedelta(minutes=1))).total_seconds()
                    last_px = float(df["Close"].iloc[-1])
                    alert = {"symbol": x, "key": x, "price": round(last_px, 4), "prev_close": round(pc, 4),
                             "chg_pct": round((last_px / pc - 1) * 100, 1), "hod": round(float(df["High"].max()), 4),
                             "setup": g.get("setup"), "signal_time": pd.Timestamp(g["time"]).strftime("%H:%M"),
                             "entry": round(last_px, 4), "stop": g["stop"], "stop_pct": round((1 - g["stop"] / last_px) * 100, 1),
                             "t1_+50%": round(last_px * 1.5, 4), "t2_+100%": round(last_px * 2, 4), "cum_dollar": g["cum_dollar"],
                             "first_signal_today": pd.Timestamp(sigs[0]["time"]).strftime("%H:%M"), "source": "fast_1m",
                             "plan": PLAN_TEXT.get(EXIT_BY_SETUP.get(g.get("setup"), ex_name), ex_name)}
                    if age > FAST_CFG["fresh_sec"]:
                        alert["book"] = f"not entered by fast loop (signal {int(age)}s old)"; res.setdefault("stale", []).append(alert)
                        continue
                    if last_px <= g["stop"]:
                        continue
                    try:
                        from lib import halts
                        recs, feed_ok = halts.fetch()
                        hs = halts.status(x, recs, now, feed_ok)
                    except Exception:
                        hs = {"feed_ok": False, "safe_to_enter": False, "reason": "halt feed unavailable - treat as unknown"}
                    if hs.get("halted") or hs.get("recently_resumed"):
                        continue
                    alert.update(_notes(x))
                    if P.get("sec_skip"):
                        _sr = _sec_check(x, today, now)
                        alert.update(_sec_notes(_sr))
                        if _sr and _sr.get("skip"):
                            alert["book"] = "skipped (SEC filing: tender offer / fixed-price deal - price pinned, not momentum)"
                            res["alerts"].append(alert); continue
                    res["alerts"].append(alert)
                    _paper_enter(book, x, g, last_px, float(df["High"].iloc[-1]), df.index[-1], ex_name, res, alert, dry_run,
                                 now=now, pc=pc, df=df, halt=hs, quote_fn=quote_fn, pm_fn=pm_fn)
            try:  # 2026-12-01 jemfix: GAP_PMH / GAP_RUN ALERTS (never entries) for the day's flagged gappers, every minute
                _fast_gap_alerts(now, today, st, res, bars_fn)
            except Exception as e:
                res["gap_alert_error"] = f"{type(e).__name__}: {str(e)[:150]}"
            if not dry_run:
                if res["opened"] or res["alerts"]:
                    book["updated_at"] = now.isoformat(timespec="seconds"); _atomic(BOOK_JSON, book)
                    res["undelivered_alerts"] = _write_reported(today, res)
                st["last_run"] = res["as_of"]
                _atomic(os.path.join(FAST_DIR, f"state_{today}.json"), st)
        if not res["opened"] and not res["alerts"]:
            res["quiet"] = True
        return res
    finally:
        P.update(saved)


def fast_loop(until: Optional[str] = None, interval: int = 60, dry_run=False):
    """Run `fast` every `interval` s (aligned ~3 s after each minute) until `until` ET (default FAST_CFG until); one
    instance per box (penny/fast/loop.lock). Prints one JSON line only when something opened/alerted or errored."""
    import fcntl, time as _t
    os.makedirs(FAST_DIR, exist_ok=True)
    lk = open(os.path.join(FAST_DIR, "loop.lock"), "a+")
    try:
        fcntl.flock(lk, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print(json.dumps({"fast_loop": "already running"})); return
    if until:
        FAST_CFG["until"] = until
    last_err = None
    while True:
        now = datetime.now(ET)
        if now.strftime("%H:%M") > FAST_CFG["until"] or (MCAL is not None and not MCAL.is_trading_day(now)):
            break
        try:
            r = fast(dry_run=dry_run, now=now)
            if r.get("opened") or r.get("alerts"):
                print(json.dumps(r, default=str), flush=True)
        except Exception as e:  # keep looping; report each distinct error once
            msg = f"{type(e).__name__}: {str(e)[:200]}"
            if msg != last_err:
                print(json.dumps({"fast_error": msg, "at": now.isoformat(timespec="seconds")}), flush=True)
            last_err = msg
        nxt = (datetime.now(ET) + timedelta(seconds=interval)).replace(second=3, microsecond=0)
        _t.sleep(max(1.0, (nxt - datetime.now(ET)).total_seconds()))
    print(json.dumps({"fast_loop": "done", "at": datetime.now(ET).isoformat(timespec="seconds")}), flush=True)


# ---------------------------------------------------------------- research (setup x exit comparison on 1m bars)
BARS1M_CACHE = os.path.join(SCAN_DIR, "penny", "data", "bars1m_research.pkl")


def _refresh_daily(days: int):
    """Append recent daily bars for the listed universe if daily.pkl is stale (used by the daily research routine)."""
    import yfinance as yf
    path = os.path.join(SCAN_DIR, "penny", "data", "daily.pkl")
    d = pd.read_pickle(path)
    last = pd.Timestamp(d.Date.max()).tz_localize(None) if pd.Timestamp(d.Date.max()).tzinfo else pd.Timestamp(d.Date.max())
    today = pd.Timestamp(datetime.now(ET).date())
    fetched = datetime.fromtimestamp(os.path.getmtime(path), ET)
    # fresh = has today's bar fetched after the close, or it's before the next session's data exists
    if last >= today and fetched.strftime("%H:%M") >= "16:05" and fetched.date() >= last.date():
        return d
    if (today - last).days < 1 and fetched.date() == today.date() and datetime.now(ET).strftime("%H:%M") < "16:05":
        return d
    syms = list(pd.read_csv(UNIVERSE_CSV).sym)
    out = []
    for i in range(0, len(syms), 400):
        x = yf.download(syms[i:i + 400], start=(today - pd.Timedelta(days=max(45, days * 2))).strftime("%Y-%m-%d"),
                        interval="1d", auto_adjust=False, group_by="ticker", threads=True, progress=False)
        x = x.stack(level=0, future_stack=True).reset_index().rename(columns={"level_1": "sym", "Ticker": "sym"})
        out.append(x.dropna(subset=["Close"]))
    d = pd.concat(out); d.to_pickle(path)
    return d


def _research_data(days=20, refresh=False):
    import yfinance as yf
    d = _refresh_daily(days) if refresh else pd.read_pickle(os.path.join(SCAN_DIR, "penny", "data", "daily.pkl"))
    d = d.sort_values(["sym", "Date"]); d["pc"] = d.groupby("sym")["Close"].shift(1)
    d["adv"] = d.groupby("sym")["Volume"].transform(lambda v: v.shift(1).rolling(20, min_periods=5).mean())
    dates = sorted(d.Date.unique())[-days:]
    # superset universe: anything that traded >= +10% intraday (lowest trigger of any setup) -> no look-ahead from "big" days
    ev = d[d.Date.isin(dates) & d.pc.between(P["min_pc"], P["max_pc"]) & (d.High / d.pc - 1 >= 0.10) &
           (d.Volume * d.Close >= 50_000)].copy()
    ev["day"] = ev.Date.map(lambda x: pd.Timestamp(x).strftime("%Y-%m-%d"))
    cache: Dict[tuple, pd.DataFrame] = pd.read_pickle(BARS1M_CACHE) if os.path.exists(BARS1M_CACHE) else {}
    oldest_ok = (datetime.now(ET) - timedelta(days=29)).strftime("%Y-%m-%d")
    # a day fetched before its 16:05 close is partial -> refetch it (fixes 2026-11-16 cache taken at 13:20)
    fj = BARS1M_CACHE.replace(".pkl", "_fetched.json")
    try:
        fetched_at = json.load(open(fj))
    except Exception:
        fetched_at = {}
        last_hm: Dict[str, str] = {}
        for k, v in cache.items():  # bootstrap: a day with no bar at/after 15:50 in ANY symbol was fetched intraday
            if len(v):
                last_hm[k[1]] = max(last_hm.get(k[1], ""), v.index[-1].strftime("%H:%M"))
        for dy, hmx in last_hm.items():
            fetched_at[dy] = f"{dy}T23:59" if hmx >= _close_hm_for(dy, "15:50") else f"{dy}T12:00"
    # 2026-12-01: a half day (13:00 close) is complete once fetched after 13:05, not 16:05.
    partial = {dy for dy, ts in fetched_at.items() if ts < f"{dy}T{_close_hm_for(dy, '16:05')}"}
    if partial:
        cache = {k: v for k, v in cache.items() if k[1] not in partial}
    need = ev[(ev.day >= oldest_ok) & ~ev.apply(lambda r: (r.sym, r.day) in cache, axis=1)]
    # fetch in 7-day windows (Yahoo 1m limit 8 days/request, 30 days back)
    if len(need):
        start = pd.Timestamp(need.day.min()); end = pd.Timestamp(datetime.now(ET).date()) + pd.Timedelta(days=1)
        w = start
        while w < end:
            we = min(w + pd.Timedelta(days=7), end)
            wsyms = sorted(need[(need.day >= w.strftime("%Y-%m-%d")) & (need.day < we.strftime("%Y-%m-%d"))].sym.unique())
            for i in range(0, len(wsyms), 80):
                ch = wsyms[i:i + 80]
                try:
                    b = yf.download(ch, start=w.strftime("%Y-%m-%d"), end=we.strftime("%Y-%m-%d"), interval="1m", prepost=True,
                                    group_by="ticker", progress=False, auto_adjust=False, threads=True)
                except Exception:
                    continue
                for s in ch:
                    try:
                        df = (b[s] if isinstance(b.columns, pd.MultiIndex) else b)[["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Close"])
                    except Exception:
                        continue
                    if df.empty:
                        continue
                    df.index = (df.index.tz_localize("UTC") if df.index.tz is None else df.index).tz_convert(ET)
                    for day, g in df.groupby(df.index.strftime("%Y-%m-%d")):
                        cache[(s, day)] = g
            print("1m window", w.date(), len(wsyms), "syms", flush=True)
            w = we
        pd.to_pickle(cache, BARS1M_CACHE)
        stamp_now = datetime.now(ET).isoformat()
        for dy in set(need.day):
            fetched_at[dy] = stamp_now
        _atomic(fj, fetched_at)
    rows = []
    for _, r in ev.iterrows():
        g = cache.get((r.sym, r.day))
        if g is not None and len(g):
            rows.append((r.sym, r.day, float(r.pc), float(r.adv or 0), g, round((r.High / r.pc - 1) * 100)))
    return rows, sorted(set(ev.day))


def portfolio(days_list, account, exit_name, setups, bar_min=1):
    """Full buying power, ONE position at a time, first alert wins; no new entries that day after a losing trade."""
    by_day: Dict[str, List[Dict[str, Any]]] = {}
    for sym, day, pc, adv, dd, hp in days_list:
        for t in run_day(sym, dd, pc, adv, account, bar_min=bar_min, exit_name=exit_name, setups=setups):
            if P.get("sec_skip") and (_sec_check(sym, day, t["entry_ts"]) or {}).get("skip"):
                continue  # 2026-12-01: same SEC corporate-action skip as the live book (filings accepted by entry time)
            by_day.setdefault(day, []).append(t)
    return _book(by_day)


def _book(by_day):
    """One position at a time, first alert wins; lockout after P['max_losses_day'] losing trades (0 = never).
    A shakeout re-entry is allowed through the lockout only for the stock whose loss we just took.
    P['rotate_min_up']: when busy in a red position (no partials yet) and a new alert is up >= that much, sell the
    current position at the new entry bar's open and take the new one."""
    taken, ml, rot = [], int(P.get("max_losses_day", 1) or 0), P.get("rotate_min_up")
    for day in sorted(by_day):
        busy, losses, last_loss_sym, taken_keys, cur = None, 0, None, set(), None
        for t in sorted(by_day[day], key=lambda x: x["entry_ts"]):
            if t.get("reentry"):
                if busy is not None and t["entry_ts"] < busy:
                    continue
                if (t["symbol"], "orig") not in taken_keys or last_loss_sym != t["symbol"]:
                    continue
            else:
                if ml and losses >= ml:
                    mu = P.get("after_loss_min_up")
                    if mu is None or t.get("chg_at_alert", 0) < mu * 100:
                        continue
                if busy is not None and t["entry_ts"] < busy:
                    cut = _rotate_cut(cur, t) if (rot is not None and cur is not None and t["symbol"] != cur["symbol"]
                                                    and t.get("chg_at_alert", 0) >= rot * 100) else None
                    if cut is None:
                        continue
                    taken[-1] = cut
                    if cut["pnl"] < 0:
                        losses += 1; last_loss_sym = cut["symbol"]
            taken.append(t); busy = t["exit_ts"]; taken_keys.add((t["symbol"], "orig")); cur = t
            if t["pnl"] < 0:
                losses += 1; last_loss_sym = t["symbol"]
            else:
                last_loss_sym = None
    return taken


def _rotate_cut(cur, new):
    """Truncate cur at new's entry bar open if cur is red there and has taken no partials; else None."""
    df = cur.get("_df")
    if df is None or any(pd.Timestamp(e["time"]) < new["entry_ts"] for e in cur["events"]):
        return None
    after = df[df.index >= new["entry_ts"]]
    if after.empty:
        return None
    px = float(after["Open"].iloc[0])
    fpx = exit_fill(px, px, float(after["Low"].iloc[0]), "stop_mkt")
    if fpx >= cur["fill"]:
        return None
    pnl = round(cur["qty"] * (fpx - cur["fill"]), 2)
    rps = cur["fill"] - cur["stop"]
    return {**cur, "exit_ts": after.index[0], "exit_time": after.index[0].strftime("%H:%M"), "exit_px": round(fpx, 4),
            "pnl": pnl, "R": round(pnl / (cur["qty"] * rps), 2) if rps > 0 else 0, "rotated": True,
            "events": [{"time": str(after.index[0]), "event": "CLOSE", "qty": cur["qty"], "price": round(fpx, 4), "pnl": pnl,
                        "r": 0, "reason": f"rotated into {new['symbol']}"}]}


def _stats(tr, half):
    pnl = pd.Series([t["pnl"] for t in sorted(tr, key=lambda x: x["entry_ts"])], dtype=float)
    eq = pnl.cumsum()
    win = pnl[pnl > 0].sum(); loss = -pnl[pnl < 0].sum()
    return {"trades": len(pnl), "win%": round(100 * (pnl > 0).mean(), 1) if len(pnl) else 0.0,
            "total": round(pnl.sum(), 2), "PF": round(win / loss, 2) if loss > 0 else (99.0 if win > 0 else 0.0),
            "maxDD": round(float((eq - eq.cummax().clip(lower=0)).min()), 2) if len(eq) else 0.0,
            "H1": round(sum(t["pnl"] for t in tr if t["date"] < half), 2), "H2": round(sum(t["pnl"] for t in tr if t["date"] >= half), 2),
            "ex_best": round(pnl.sum() - pnl.max(), 2) if len(pnl) else 0.0}


RESEARCH_EXITS = ["C_thirds50_100_trail10", "A_q100_trail20", "B_trail15", "D_be_hold_eod"]


def research(days=20, refresh=False, apply=True):
    """Compare every setup (alone + combos) x exit on 1m bars, $100 full buying power; write CSV; pick live config."""
    _load_live_config()  # evaluate with the current live rules (e.g. close-based PMH stop)
    days_list, dates = _research_data(days, refresh)
    half = dates[len(dates) // 2] if dates else ""
    print(f"{len(days_list)} symbol-days with 1m bars (prior close $0.10-2, high >= +10%, $50K) over {len(dates)} days", flush=True)
    rows, trades_out = [], []
    combos = [[s] for s in SETUPS] + [["HOD_3X", "DIP_RIP"], ["HOD_5X", "DIP_RIP", "HALT_RESUME"], ["PMH_BREAK", "HOD_3X"],
                                      ["SURGE_EARLY", "HOD_3X", "DIP_RIP"]]
    for setups in combos:
        for ex in RESEARCH_EXITS:
            tr = portfolio(days_list, 100, ex, setups)
            st = {"setups": "+".join(setups), "exit": ex, **_stats(tr, half)}
            # robustness: same signals, entry 1 bar later (late fill)
            rows.append(st); print(st, flush=True)
            for t in tr:
                trades_out.append({"setups": st["setups"], "exit": ex, **{k: t[k] for k in ("setup", "symbol", "date", "alert", "fill", "stop", "qty", "exit_time", "exit_px", "pnl")}})
    res = pd.DataFrame(rows)
    stamp = f"{datetime.now(ET):%Y-%m-%d}"
    res.to_csv(os.path.join(SCAN_DIR, "penny", f"research_{stamp}.csv"), index=False)
    pd.DataFrame(trades_out).to_csv(os.path.join(SCAN_DIR, "penny", f"research_trades_{stamp}.csv"), index=False)
    cfg = _pick(res, days, len(days_list))
    # report what the paper BOOK actually trades: live setups minus alert_only (same rules, $100, one position)
    bs = [x for x in cfg["live_setups"] if x not in ALERT_ONLY]
    cfg["book_setups"] = bs
    if bs:
        btr = portfolio(days_list, 100, cfg["exit_by_setup"].get(bs[0], DEFAULT_EXIT), bs)
        cfg["book_stats"] = json.loads(json.dumps(_stats(btr, half), default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    frozen = _frozen()
    if apply and frozen:  # 2026-12-01 review plan: PMH_BREAK is frozen -> log results, never change live setups/exits/rules
        apply = False
        try:
            os.makedirs(os.path.join(SCAN_DIR, "penny", "review"), exist_ok=True)
            _atomic(os.path.join(SCAN_DIR, "penny", "review", f"research_proposal_{stamp}.json"),
                    {"frozen": frozen, "not_applied": True, "would_pick": cfg})
            _count_trials(len(rows), f"nightly research {stamp}: {len(rows)} setup x exit rows evaluated (logged only, frozen)")
        except Exception as e:
            print(f"frozen log failed: {e}", file=sys.stderr)
        print(f"FROZEN ({frozen.get('spec')}): live_config NOT changed; proposal -> penny/review/research_proposal_{stamp}.json")
    if apply:
        try:  # keep the GAPPER_10 block (separate research: gapper/RESULTS.md) across the daily penny research
            old = json.load(open(LIVE_CONFIG_JSON))
            for _k in ("gapper", "sec_filter", "fills", "fast_entry", "research_exclude"):  # 2026-12-01: keep hand-written blocks
                if old.get(_k):
                    cfg[_k] = old[_k]
            cfg.setdefault("exit_by_setup", {}).update({k: v for k, v in (old.get("exit_by_setup") or {}).items() if k in GAP_SETUPS})
        except Exception:
            pass
        _atomic(LIVE_CONFIG_JSON, cfg)
    print(json.dumps(cfg, indent=1, default=str))
    return res


TRIALS_JSON = os.path.join(SCAN_DIR, "penny", "review", "trial_counter.json")


def _frozen() -> Dict[str, Any]:
    try:
        return dict(json.load(open(LIVE_CONFIG_JSON)).get("frozen") or {})
    except Exception:
        return {}


def _count_trials(n: int, note: str) -> int:
    """Add n trials to the global trial counter (deflated-Sharpe denominator). Returns the new total."""
    try:
        c = json.load(open(TRIALS_JSON))
    except Exception:
        c = {"total": 921, "log": [{"at": "2026-12-01", "n": 921, "note": "starting count from the 2026-12-01 review"}]}
    c["total"] = int(c.get("total", 0)) + int(n)
    c.setdefault("log", []).append({"at": datetime.now(ET).isoformat(timespec="seconds"), "n": int(n), "note": note})
    _atomic(TRIALS_JSON, c)
    return c["total"]


def _pick(res: pd.DataFrame, days: int, n_days: int) -> Dict[str, Any]:
    """Live = every SINGLE setup whose best exit made money at $100 full buying power with >= 8 trades
    (alerts fire on any of them; each trade uses its setup's best exit). 'robust' only if it also made money in both
    halves and without its single best trade. If none made money, keep the best total so alerts keep flowing (PAPER)."""
    res = res[~res.setups.isin(RESEARCH_EXCLUDE)]  # 2026-12-01: never auto-add excluded setups (HOD_3X: H2 -105.67, one simple signal)
    single = res[~res.setups.str.contains("\\+") & (res.trades >= 8) & (res.ex_best > 0)]  # not a one-trade wonder
    fallback = not len(single)
    if fallback:  # 2026-11-24: nothing survives the one-trade-wonder filter -> keep ONE setup, the least best-trade-dependent
        single = res[~res.setups.str.contains("\\+") & (res.trades >= 8)]
        if not len(single):
            single = res[~res.setups.str.contains("\\+")]
    best = single.sort_values("total", ascending=False).groupby("setups", sort=False).head(1)
    if fallback:
        pos = best[best.total > 0]
        win = (pos if len(pos) else best).sort_values("ex_best", ascending=False).head(1)
    else:
        win = best[best.total > 0]
        if not len(win):
            win = best.head(1)
    cfg = {"updated_at": datetime.now(ET).isoformat(timespec="seconds"), "days": days, "symbol_days": n_days,
           "live_setups": list(win.setups), "exit_by_setup": dict(zip(win.setups, win.exit)),
           "live_exit": win.iloc[0].exit,
           "robust": {r.setups: bool(r.H1 >= 0 and r.H2 >= 0 and r.ex_best > 0) for r in win.itertuples()},
           "stats": {r.setups: {k: getattr(r, k) for k in ("exit", "trades", "total", "PF", "maxDD", "H1", "H2", "ex_best")} for r in win.itertuples()},
           "rules": {k: P.get(k) for k in RULE_KEYS},
           "alert_only": list(ALERT_ONLY),
           "rule": "single setups with total>0 and still >0 without the best trade (>=8 trades) at $100 full buying power, "
                   "1 position at a time, stop for the day after a loss; 'rules' = entry/stop rules used (2026-11-17)"}
    return json.loads(json.dumps(cfg, default=lambda o: o.item() if hasattr(o, "item") else str(o)))


EXIT_BY_SETUP: Dict[str, str] = {}
RESEARCH_EXCLUDE: List[str] = ["HOD_3X"]  # live_config "research_exclude": setups research may never pick as live (Rahul 2026-12-01)
ALERT_ONLY: List[str] = []  # live_config "alert_only": setups that alert but the paper book never enters (2026-11-17: HOD_3X)
RULE_KEYS = ("chase_cap", "chase_mode", "stop_mode", "disaster_pct", "reentry", "max_losses_day", "close_stop_setups",
             "after_loss_min_up", "rotate_min_up", "last_entry", "sec_skip", "fill_mode", "fill_slip", "fill_slip_ticks",
             "chase_cap_r", "sizing")


def _load_live_config():
    global LIVE_SETUPS, LIVE_EXIT, EXIT_BY_SETUP, ALERT_ONLY, RESEARCH_EXCLUDE
    try:
        c = json.load(open(LIVE_CONFIG_JSON))
        EXIT_BY_SETUP = {k: v for k, v in (c.get("exit_by_setup") or {}).items() if v in EXITS}
        ALERT_ONLY = [x for x in (c.get("alert_only") or []) if x in SETUPS or x == "GAP_FLAG"]
        if isinstance(c.get("research_exclude"), list):
            RESEARCH_EXCLUDE = sorted(set(RESEARCH_EXCLUDE) | set(c["research_exclude"]))
        gc = c.get("gapper") or {}
        for k, v in (gc.get("cfg") or {}).items():
            if k in GAPPER_CFG:
                GAPPER_CFG[k] = v
        for k, v in (gc.get("G") or {}).items():
            if k in G:
                G[k] = v
        if all(s in SETUPS for s in c.get("live_setups", [])) and c.get("live_setups"):
            LIVE_SETUPS = list(c["live_setups"])
        if c.get("live_exit") in EXITS:
            LIVE_EXIT = c["live_exit"]
        for k, v in (c.get("rules") or {}).items():  # 2026-11-17 adapt rules (close-based PMH stop, lockout, ...)
            if k in RULE_KEYS:
                P[k] = v
        rp = c.get("review_plan") or {}  # 2026-12-01 review plan (sizing, fail-closed gates, pessimistic fills)
        if rp.get("enabled"):
            P["review_gates"] = True; P["sizing"] = "review"
            if PRV is not None:
                for k, v in (rp.get("cfg") or {}).items():
                    if k in PRV.CFG:
                        PRV.CFG[k] = v
    except Exception:
        pass


# ---------------------------------------------------------------- replay
BARS_CACHE = os.path.join(SCAN_DIR, "penny", "data", "bars5m_replay.pkl")


def _replay_data(days=20):
    import yfinance as yf
    d = pd.read_pickle(os.path.join(SCAN_DIR, "penny", "data", "daily.pkl"))
    d = d.sort_values(["sym", "Date"]); d["pc"] = d.groupby("sym")["Close"].shift(1)
    d["adv"] = d.groupby("sym")["Volume"].transform(lambda v: v.shift(1).rolling(20, min_periods=5).mean())
    dates = sorted(d.Date.unique())[-days:]
    ev = d[d.Date.isin(dates) & d.pc.between(P["min_pc"], P["max_pc"]) & (d.High / d.pc - 1 >= P["min_up"]) &
           (d.Volume * d.Close >= P["min_cum_dollar"])]
    syms = sorted(ev.sym.unique())
    bars = pd.read_pickle(BARS_CACHE) if os.path.exists(BARS_CACHE) else {}
    need = [s for s in syms if s not in bars]
    for i in range(0, len(need), 60):
        ch = need[i:i + 60]
        b5 = yf.download(ch, period="60d", interval="5m", prepost=True, group_by="ticker", progress=False, auto_adjust=False)
        for s in ch:
            try:
                df = b5[s][["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Close"])
                df.index = df.index.tz_convert(ET); bars[s] = df
            except Exception:
                pass
        print("fetched", i + len(ch), "/", len(need), flush=True)
    if need:
        pd.to_pickle(bars, BARS_CACHE)
    days_list = []
    for _, r in ev.iterrows():
        df = bars.get(r.sym)
        if df is None:
            continue
        day = pd.Timestamp(r.Date).strftime("%Y-%m-%d")
        dd = df[df.index.strftime("%Y-%m-%d") == day]
        if not dd.empty:
            days_list.append((r.sym, day, float(r.pc), float(r.adv or 0), dd, round((r.High / r.pc - 1) * 100)))
    return days_list, [pd.Timestamp(x).strftime("%Y-%m-%d") for x in dates]


def _portfolio_5m(days_list, account, exit_name):
    """Full buying power, ONE position at a time, first alert wins; no new entries that day after a losing trade."""
    by_day: Dict[str, List[Dict[str, Any]]] = {}
    for sym, day, pc, adv, dd, hp in days_list:
        for t in run_day(sym, dd, pc, adv, account, bar_min=5, exit_name=exit_name, setups=["HOD_5X"]):
            by_day.setdefault(day, []).append(t)
    taken = []
    for day in sorted(by_day):
        busy, lost = None, False
        for t in sorted(by_day[day], key=lambda x: x["entry_ts"]):
            if lost or (busy is not None and t["entry_ts"] < busy):
                continue
            taken.append(t); busy = t["exit_ts"]; lost = t["pnl"] < 0
    return taken


def replay(days=20):
    days_list, dates = _replay_data(days)
    print(f"{len(days_list)} symbol-days (prior close $0.10-2, high >= +20%, $vol >= 200K), {len(dates)} days", flush=True)
    half = dates[len(dates) // 2]
    g1 = bars_1m(["GDHG"]).get("GDHG")
    rows, detail = [], []
    for name in EXITS:
        rec = {"exit": name}
        for acct in (100, 200, 500):
            gt = run_day("GDHG", g1, 0.825, 60000, acct, bar_min=1, exit_name=name) if g1 is not None else []
            rec[f"GDHG_{acct}"] = round(sum(t["pnl"] for t in gt), 2)
            if acct == 100 and gt:
                rec["GDHG_exit"] = f"{gt[0]['exit_time']} @ {gt[0]['exit_px']}"
            tr = _portfolio_5m(days_list, acct, name)
            pnl = pd.Series([t["pnl"] for t in sorted(tr, key=lambda x: x["entry_ts"])], dtype=float)
            eq = pnl.cumsum(); dd = (eq - eq.cummax().clip(lower=0)).min() if len(eq) else 0.0
            rec[f"total_{acct}"] = round(pnl.sum(), 2); rec[f"maxDD_{acct}"] = round(float(dd), 2)
            if acct == 100:
                rec["trades"] = len(tr); rec["win%"] = round(100 * (pnl > 0).mean(), 1) if len(pnl) else 0
                rec["H1_100"] = round(sum(t["pnl"] for t in tr if t["date"] < half), 2)
                rec["H2_100"] = round(sum(t["pnl"] for t in tr if t["date"] >= half), 2)
                rec["ex_top_100"] = round(pnl.sum() - pnl.max(), 2) if len(pnl) else 0
                for t in tr:
                    detail.append({"exit": name, **{k: t[k] for k in ("symbol", "date", "alert", "fill", "stop", "qty", "exit_time", "exit_px", "pnl")}})
        rows.append(rec); print(rec, flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(SCAN_DIR, "penny", f"exit_variants_{datetime.now(ET):%Y-%m-%d}.csv"), index=False)
    pd.DataFrame(detail).to_csv(os.path.join(SCAN_DIR, "penny", f"exit_variant_trades_{datetime.now(ET):%Y-%m-%d}.csv"), index=False)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    a = sp.add_parser("live"); a.add_argument("--dry-run", action="store_true")
    f = sp.add_parser("fast", help="1-minute PAPER entry check (PMH_BREAK); --loop runs until --until ET")
    f.add_argument("--dry-run", action="store_true"); f.add_argument("--loop", action="store_true")
    f.add_argument("--until", default=None); f.add_argument("--interval", type=int, default=60)
    b = sp.add_parser("replay"); b.add_argument("--days", type=int, default=20)
    c = sp.add_parser("research"); c.add_argument("--days", type=int, default=20)
    c.add_argument("--refresh", action="store_true", help="refresh daily bars first (daily routine)")
    c.add_argument("--no-apply", action="store_true", help="do not update penny/live_config.json")
    c.add_argument("--force", action="store_true", help="run even on an NYSE holiday / weekend")
    args = ap.parse_args()
    if args.cmd == "research" and not args.force and MCAL is not None:
        _n = datetime.now(ET)
        if _n.weekday() < 5 and not MCAL.is_trading_day(_n):  # weekday NYSE holiday (weekends unchanged)
            print(json.dumps({"skipped": True, "market_closed": True,
                              "reason": "NYSE closed today (%s); no new session to research. Use --force to run anyway."
                                        % (MCAL.holiday_name(_n) or "weekend"),
                              "next_trading_day": MCAL.next_trading_day(_n).isoformat()}))
            sys.exit(0)
    if args.cmd == "live":
        print(json.dumps(live(dry_run=args.dry_run), indent=1, default=str))
    elif args.cmd == "fast":
        if args.loop:
            fast_loop(args.until, args.interval, args.dry_run)
        else:
            print(json.dumps(fast(dry_run=args.dry_run), indent=1, default=str))
    elif args.cmd == "research":
        research(args.days, refresh=args.refresh, apply=not args.no_apply)
    else:
        print(replay(args.days).to_string())
