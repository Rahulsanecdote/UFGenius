"""One-shot entry verdict for the auto-trader.
  python -m lib.check TICKER --bars bars.csv [--prev-close X --prev-high Y] [--cash 30]
  python -m lib.check TICKER --yf          # fetch 5m bars from yfinance instead
bars.csv: 5-min bars (time,open,high,low,close,volume), ideally including the prior session.
Prints JSON; exit 0 = qualifies, 1 = no, 3 = error."""
from __future__ import annotations
import argparse, json, sys
from datetime import datetime, timezone
import os
import pandas as pd
from .bars import normalize, last_session, premarket_high, ET
from .early import evaluate_early, EarlyParams
from .strategy import breakout_at, StratParams
from .risk import size, guard, load_trades, RiskParams, TRADES_CSV
from .breaker import Breaker
from .features import vwap, opening_range, atr, ema
from .data import prior_session


def verdict(symbol, bars, prev_close=None, prev_high=None, cash=30.0, trades=None, halt_status=None,
            breaker=None, now=None, overnight_ok=False, bar_minutes=5, max_cost_r=0.25):
    bars = normalize(bars)
    sess = last_session(bars)
    if now is not None and len(sess) > 1:   # drop an in-progress bar (index = bar start)
        n_ = now if now.tzinfo else now.replace(tzinfo=ET)
        if sess.index[-1] + pd.Timedelta(minutes=bar_minutes) > n_:
            sess = sess.iloc[:-1]
    pc, ph = prior_session(bars)
    prev_close, prev_high = prev_close or pc, prev_high or ph
    out = {"symbol": symbol.upper(), "qualifies": False, "reasons": [], "as_of": None}
    if sess.empty:
        out["reasons"].append("no regular-session bars")
        return out
    out["as_of"] = str(sess.index[-1])
    early = evaluate_early(sess, prev_close, prev_high=prev_high, pm_high=premarket_high(bars))
    out["early"] = {k: early.get(k) for k in ("fire", "change_pct", "rvol_accel", "pressing", "coiled", "score", "reasons")}
    bo = breakout_at(sess, len(sess) - 1, StratParams())
    out["features"] = {"vwap": vwap(sess), "orh": (opening_range(sess) or {}).get("high"),
                       "hod": float(sess["High"].max()), "atr": atr(sess), "ema9": float(ema(sess["Close"]).iloc[-1])}
    if bo is None:
        out["reasons"].append("last completed bar is not a HOD breakout w/ >=2x volume, above VWAP, upper-half close")
    else:
        out["plan"] = {"entry_limit": round(bo["entry"] + 0.01, 4), "stop": bo["stop"], "risk_per_share": round(bo["risk"], 4),
                       "breakeven_at": round(bo["be"], 4), "sell_half_at": round(bo["target_half"], 4), "vol_surge": bo["vol_surge"]}
        from .backtest import Costs
        rt = 2 * Costs().per_side(bo["entry"])
        out["plan"]["round_trip_cost"] = round(rt, 4)
        out["plan"]["cost_R"] = round(rt / bo["risk"], 3)
        if rt / bo["risk"] > max_cost_r:
            out["reasons"].append(f"costs {rt/bo['risk']:.2f}R > {max_cost_r}R (stop too tight for spread; backtest: tight-stop breakouts lose after costs)")
        from .tiers import compute_tier_sizing
        rp = RiskParams(account=cash, max_risk_per_trade=round(float(cash) * 0.02, 4), daily_loss_cap=round(float(cash) * 0.04, 4))
        sz = size(bo["entry"] + 0.01, bo["stop"], rp, cash)
        out["size"] = sz
        out["tier_sizing"] = compute_tier_sizing(bo["entry"] + 0.01, bo["stop"])
        if sz["shares"] < 1:
            out["reasons"].append(f"size: {sz['reason']}")
    if not early["fire"]:
        out["reasons"] += [f"early: {r}" for r in early["reasons"] if r.startswith(("extended", "price"))]
    if trades is not None:
        g = guard(trades, now, RiskParams(account=cash), holding_overnight_ok=overnight_ok)
        out["risk_guard"] = g
        out["reasons"] += g["reasons"]
    if halt_status is not None:
        out["halt"] = halt_status
        if not halt_status["safe_to_enter"]:
            out["reasons"].append(f"halt: {halt_status['reason']}")
    if breaker is not None:
        blocked, why = breaker.blocks_entry(sess.index[-1].to_pydatetime(), now.astimezone(timezone.utc) if now and now.tzinfo else None)
        out["breaker"] = why
        if blocked:
            out["reasons"].append(f"breaker: {why}")
    out["qualifies"] = not out["reasons"]
    return out


EXTRAS_LOG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "extras_warnings.log")


def add_extras(v, ticker, price=None, setup="BRK", want=("setup_stats", "regime", "dilution")):
    """Informational fields only (never touch qualifies/reasons). Fail-open: errors -> logged warning."""
    warns = []
    def run(name, fn):
        if name not in want:
            return
        try:
            v[name] = fn()
        except Exception as e:
            v[name] = {"error": f"{type(e).__name__}: {e}"}
            warns.append(f"{name}: {type(e).__name__}: {e}")
    from . import setup_stats, regime, dilution
    run("setup_stats", lambda: setup_stats.lookup(setup, ticker, price))
    run("regime", lambda: {k: x for k, x in regime.get().items() if k in ("regime", "score", "reasons", "breadth", "as_of", "cached")})
    def dil():
        r = dilution.check(ticker)
        if "error" in r:
            warns.append(f"dilution: {r['error']}")
        return r
    run("dilution", dil)
    if warns:
        v["extras_warnings"] = warns
        try:
            with open(EXTRAS_LOG, "a") as f:
                for w in warns:
                    f.write(f"{datetime.now().isoformat(timespec='seconds')} {ticker} {w}\n")
        except Exception:
            pass
    return v


def main(argv=None):
    ap = argparse.ArgumentParser(prog="lib.check")
    ap.add_argument("ticker")
    ap.add_argument("--bars")
    ap.add_argument("--yf", action="store_true", help="fetch 5m bars (Alpaca first when keys present, else yfinance)")
    ap.add_argument("--alpaca", action="store_true", help="fetch 5m bars + real-time bid/ask quote directly from Alpaca")
    ap.add_argument("--prev-close", type=float)
    ap.add_argument("--prev-high", type=float)
    ap.add_argument("--cash", type=float, default=30.0)
    ap.add_argument("--trades", default=TRADES_CSV)
    ap.add_argument("--paper", action="store_true", help="paper mode: ignore live trade history (empty trades, no file needed)")
    ap.add_argument("--no-halts", action="store_true")
    ap.add_argument("--no-breaker", action="store_true", help="skip breaker (also skips stale-data check, e.g. replay)")
    ap.add_argument("--overnight-ok", action="store_true", help="allow entry at PDT limit (will hold overnight)")
    ap.add_argument("--setup", default="BRK", help="setup for informational setup_stats (BRK|ORB)")
    ap.add_argument("--no-extras", action="store_true", help="skip informational setup_stats/regime/dilution fields")
    a = ap.parse_args(argv)
    try:
        quote_info = None
        if a.bars:
            bars = pd.read_csv(a.bars)
        elif a.alpaca or a.yf:
            from .data import alpaca_bars, alpaca_quote, alpaca_headers, yf_bars
            if a.alpaca:
                bars = alpaca_bars(a.ticker, period="5d", interval="5m", prepost=True)
                if bars.empty:
                    bars = yf_bars(a.ticker, period="5d", interval="5m", prepost=True)
            else:
                bars = yf_bars(a.ticker, period="5d", interval="5m", prepost=True)
            if alpaca_headers():
                quote_info = alpaca_quote(a.ticker)
                if quote_info:
                    if not a.prev_close and quote_info.get("prev_close"):
                        a.prev_close = quote_info["prev_close"]
                    if not a.prev_high and quote_info.get("prev_high"):
                        a.prev_high = quote_info["prev_high"]
        else:
            ap.error("need --bars, --yf, or --alpaca")
        hs = None
        if not a.no_halts:
            from .halts import fetch, status
            recs, ok = fetch()
            hs = status(a.ticker, recs, feed_ok=ok)
        v = verdict(a.ticker, bars, a.prev_close, a.prev_high, a.cash, (load_trades(os.devnull) if a.paper else load_trades(a.trades)), hs,
                    None if a.no_breaker else Breaker(), datetime.now(ET))
        if quote_info:
            v["quote"] = quote_info
    except Exception as e:
        print(json.dumps({"symbol": a.ticker.upper(), "qualifies": False, "error": f"{type(e).__name__}: {e}"}))
        return 3
    if not a.no_extras:
        try:
            px = (v.get("plan") or {}).get("entry_limit")
            if px is None:
                px = float(normalize(bars)["Close"].dropna().iloc[-1])
        except Exception:
            px = None
        try:
            add_extras(v, a.ticker.upper(), px, a.setup.upper())
        except Exception as e:  # never let extras break the verdict
            v["extras_warnings"] = [f"extras: {type(e).__name__}: {e}"]
    print(json.dumps(v, default=str))
    return 0 if v["qualifies"] else 1


if __name__ == "__main__":
    sys.exit(main())
