"""Per-trade journal for the paper books -> /workspace/trading/trade_journal.csv (new file, owned by this module).
  python -m lib.journal open  --book BRK --symbol HOS --qty 3 --fill 7.04 --stop 6.905 [--signal 7.045] [--time "2026-10-23 11:15"] [--thesis ...] [--setup ...]
  python -m lib.journal close --symbol HOS [--book BRK] --exit 7.20 [--time ...] [--reason ...] [--no-bars]
  python -m lib.journal backfill [--date 2026-10-23 | --all] [--no-bars]   # rebuild rows from paper_trades.csv (read-only)
  python -m lib.journal report [--since 2026-10-22]
Columns: slippage = fill - signal ($/sh, positive = paid up), slippage_R = slippage / initial risk.
MFE/MAE in R from yfinance 1-min bars (5-min fallback) between entry and exit (open trades: entry -> now).
paper_trades.csv is never written."""
from __future__ import annotations
import argparse, csv, json, os, re, sys, tempfile, warnings
from datetime import datetime
import pandas as pd

TRADING = "/workspace/trading"
PAPER = os.path.join(TRADING, "paper_trades.csv")
JOURNAL = os.path.join(TRADING, "trade_journal.csv")
COLS = ["trade_id", "date", "book", "symbol", "status", "qty", "entry_time", "signal_price", "fill_price", "slippage", "slippage_R",
        "stop", "risk_ps", "setup", "thesis", "exit_time", "exit_price", "exit_reason", "pnl", "R", "mfe_R", "mae_R", "mfe_price",
        "mae_price", "bars", "verdict", "notes", "updated_at"]
SETUPS = {
    "BRK": "BRK: first 5m HOD breakout >=2x vol, above VWAP, upper-half close",
    "ORB": "ORB: 5m opening-range buy-stop, green candle, RVOL; stop min(0.1ATR,4%), EOD exit",
    "ORB_TRL": "ORB_TRL: adaptive trailing ORB (BE at +1.2R, half at +2R, 5m 9EMA trail, cost_R<=0.21)",
    "VWP": "VWP: big-gainer (10-60%+) VWAP pullback & reclaim w/ 9EMA & volume confirmation (disabled)",
    "FPB": "FPB: post-9:40 AM first-pullback continuation above rising VWAP & 9EMA",
    "HOD_COIL": "HOD_COIL: tight 3-bar volatility contraction near HOD above rising VWAP",
    "ODP": "ODP: post-9:45 AM opening-drive (>=3.5%) shallow pullback & reclaim on >=$3M dollar volume",
    "HTF": "HTF: high-tight flag breakout (gap>=2%, intraday>=2%, 3-bar flag <=2.8% above VWAP, cost_R<=0.22)",
}


# ---------- io ----------
def load(path=JOURNAL):
    if not os.path.exists(path):
        return pd.DataFrame(columns=COLS)
    d = pd.read_csv(path, dtype=str, keep_default_na=False)
    for c in COLS:
        if c not in d:
            d[c] = ""
    return d[COLS]


def save(d, path=JOURNAL):
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path), suffix=".tmp")
    with os.fdopen(fd, "w", newline="") as f:
        d[COLS].to_csv(f, index=False, quoting=csv.QUOTE_MINIMAL)
    os.replace(tmp, path)


def upsert(d, row):
    row = {k: ("" if row.get(k) is None else str(row.get(k))) for k in COLS}
    row["updated_at"] = datetime.now().isoformat(timespec="seconds")
    m = d["trade_id"] == row["trade_id"]
    if m.any():
        i = d.index[m][0]
        for k, v in row.items():
            old = d.at[i, k]
            if k in ("thesis", "notes", "signal_price") and old not in ("", None) and v in ("", None):
                continue   # keep manual fields
            d.at[i, k] = v
        return d
    return pd.concat([d, pd.DataFrame([row])], ignore_index=True)


# ---------- math ----------
def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def r_multiple(fill, exit_, risk):
    return round((exit_ - fill) / risk, 3) if risk else None


def excursions(bars, fill, risk):
    """bars: DataFrame High/Low already windowed. -> (mfe_R, mae_R, hi, lo)."""
    if bars is None or len(bars) == 0 or not risk:
        return None, None, None, None
    hi, lo = float(bars["High"].max()), float(bars["Low"].min())
    return round((hi - fill) / risk, 3), round((lo - fill) / risk, 3), hi, lo


def verdict(R, mfe, mae, slip_R):
    if R is None:
        return "open"
    tags = ["win" if R >= 0.1 else ("loss" if R <= -0.1 else "scratch")]
    if mfe is not None:
        if mfe >= 1 and R < 0.3:
            tags.append(f"gave back (MFE {mfe:.1f}R)")
        if R <= -0.9 and mfe < 0.25:
            tags.append("never worked")
        if mae is not None and mae <= -0.8 and R > 0:
            tags.append("survived near-stop")
        if R > 0 and mfe >= 2 * max(R, 0.1) + 0.5:
            tags.append("left a lot on table")
    if R < -1.1:
        tags.append("stop slippage")
    if slip_R is not None and slip_R >= 0.15:
        tags.append(f"high entry slippage ({slip_R:.2f}R)")
    return "; ".join(tags)


def exit_reason_from(text):
    t = (text or "").lower()
    if "stop hit" in t or "stopped" in t:
        return "stop"
    if "9ema" in t or "9 ema" in t:
        return "ema9_close"
    if "15:55" in t or "eod" in t or "end of day" in t:
        return "eod"
    if "target" in t or "+2r" in t:
        return "target"
    return (text or "")[:60]


def signal_from(text):
    t = text or ""
    m = re.search(r"buy-stop (\d+\.\d+)", t)
    if m:
        return float(m.group(1))
    m = re.search(r"entry_limit (\d+\.\d+)", t)
    if m:
        return round(float(m.group(1)) - 0.01, 4)   # lib.check entry_limit = breakout bar close + 0.01
    return None


# ---------- bars ----------
def fetch_bars(symbol, day):
    d0 = pd.Timestamp(day)
    try:
        from .data import alpaca_bars, alpaca_headers
        if alpaca_headers():
            s_str = d0.strftime("%Y-%m-%d 09:30:00")
            e_str = d0.strftime("%Y-%m-%d 16:00:00")
            for iv in ("1m", "5m"):
                df_a = alpaca_bars(symbol, interval=iv, prepost=False, start=s_str, end=e_str)
                if df_a is not None and not df_a.empty:
                    df_a = df_a.copy()
                    idx = df_a.index.tz_convert("America/New_York") if df_a.index.tz is not None else df_a.index
                    df_a.index = idx.tz_localize(None)
                    return df_a, iv
    except Exception:
        pass
    import yfinance as yf
    for iv in ("1m", "5m"):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                df = yf.download(symbol, start=d0.strftime("%Y-%m-%d"), end=(d0 + pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
                                 interval=iv, prepost=False, progress=False, auto_adjust=False)
            if df is not None and len(df):
                if isinstance(df.columns, pd.MultiIndex):
                    df.columns = df.columns.get_level_values(0)
                idx = df.index.tz_convert("America/New_York") if df.index.tz is not None else df.index.tz_localize("America/New_York")
                df.index = idx.tz_localize(None)
                return df, iv
        except Exception:
            continue
    return None, None


def window(bars, entry_time, exit_time=None):
    if bars is None:
        return None
    t0 = pd.Timestamp(entry_time).floor("min")
    w = bars[bars.index >= t0]
    if exit_time:
        w = w[w.index <= pd.Timestamp(exit_time)]
    return w


def _tid(book, sym, entry_time):
    t = pd.Timestamp(entry_time)
    return f"{t:%Y-%m-%d}_{book}_{sym}_{t:%H%M}"


def build_row(book, sym, qty, fill, stop, entry_time, signal=None, thesis="", exit_time=None, exit_price=None,
              exit_reason="", bars=None, bar_iv="", setup=None, notes=""):
    risk = round(fill - stop, 4) if fill is not None and stop is not None else None
    slip = round(fill - signal, 4) if signal is not None else None
    slip_R = round(slip / risk, 3) if slip is not None and risk else None
    R = r_multiple(fill, exit_price, risk) if exit_price is not None else None
    mfe, mae, hi, lo = excursions(window(bars, entry_time, exit_time), fill, risk)
    return {"trade_id": _tid(book, sym, entry_time), "date": f"{pd.Timestamp(entry_time):%Y-%m-%d}", "book": book, "symbol": sym,
            "status": "closed" if exit_price is not None else "open", "qty": qty, "entry_time": str(entry_time),
            "signal_price": signal, "fill_price": fill, "slippage": slip, "slippage_R": slip_R, "stop": stop, "risk_ps": risk,
            "setup": setup or SETUPS.get(book, book), "thesis": thesis, "exit_time": exit_time or "", "exit_price": exit_price,
            "exit_reason": exit_reason, "pnl": round((exit_price - fill) * float(qty), 2) if exit_price is not None else None,
            "R": R, "mfe_R": mfe, "mae_R": mae, "mfe_price": hi, "mae_price": lo, "bars": bar_iv,
            "verdict": verdict(R, mfe, mae, slip_R), "notes": notes}


def open_trade(book, symbol, qty, fill, stop, time=None, signal=None, thesis="", setup=None, path=JOURNAL):
    t = pd.Timestamp(time) if time else pd.Timestamp.now().floor("s")
    row = build_row(str(book).strip().upper(), str(symbol).strip().upper(), int(qty), float(fill), float(stop),
                    t, signal, thesis, setup=setup)
    save(upsert(load(path), row), path)
    return row


def close_trade(symbol, exit_price, book=None, time=None, reason="", no_bars=False, path=JOURNAL):
    """Close an open journal row for `symbol` (filtered by `book` when provided)."""
    d = load(path)
    sym_u = str(symbol).strip().upper()
    m = (d["symbol"].str.upper() == sym_u) & (d["status"] == "open")
    if book:
        book_u = str(book).strip().upper()
        m &= (d["book"].str.upper() == book_u)
    if not m.any():
        suffix = f" in book {str(book).strip().upper()}" if book else ""
        raise SystemExit(json.dumps({"error": f"no open journal row for {symbol}{suffix}"}))
    o_ = d[m].iloc[-1]
    t = pd.Timestamp(time) if time else pd.Timestamp.now().floor("s")
    bars, iv = (None, "") if no_bars else fetch_bars(o_["symbol"], o_["date"])
    row = build_row(o_["book"], o_["symbol"], int(float(o_["qty"])), float(o_["fill_price"]), float(o_["stop"]),
                    o_["entry_time"], _f(o_["signal_price"]), o_["thesis"], t, float(exit_price),
                    reason or "manual", bars, iv or "", setup=o_["setup"], notes=o_["notes"])
    save(upsert(d, row), path)
    return row


close = close_trade


def paper_trades(path=PAPER, date=None):
    """Pair buy/sell rows of paper_trades.csv per (book, symbol). Returns list of dicts."""
    d = pd.read_csv(path)
    d = d[d["side"].isin(["buy", "sell"])].copy()
    d["t"] = pd.to_datetime(d["time"], format="mixed")
    d = d.sort_values("t", kind="stable")
    open_, out = {}, []
    for _, r in d.iterrows():
        k = (r["strategy"], r["symbol"])
        if r["side"] == "buy":
            open_[k] = {"book": r["strategy"], "symbol": r["symbol"], "qty": int(r["qty"]), "fill": float(r["price"]),
                        "stop": float(r["stop"]), "entry_time": r["t"], "signal": signal_from(r["reason"]),
                        "thesis": str(r["reason"])[:300], "exit_time": None, "exit_price": None, "exit_reason": ""}
            out.append(open_[k])
        elif k in open_:
            o = open_.pop(k)
            o.update(exit_time=r["t"], exit_price=float(r["price"]), exit_reason=exit_reason_from(r["reason"]),
                     exit_text=str(r["reason"])[:300])
    if date:
        out = [o for o in out if f"{o['entry_time']:%Y-%m-%d}" == date]
    return out


def backfill(date=None, use_bars=True, path=JOURNAL, paper=PAPER):
    d = load(path)
    rows = []
    for o in paper_trades(paper, date):
        bars, iv = fetch_bars(o["symbol"], f"{o['entry_time']:%Y-%m-%d}") if use_bars else (None, "")
        end = o["exit_time"] if o["exit_time"] is not None else pd.Timestamp.now(tz="America/New_York").tz_localize(None)
        row = build_row(o["book"], o["symbol"], o["qty"], o["fill"], o["stop"], o["entry_time"], o["signal"], o["thesis"],
                        o["exit_time"], o["exit_price"], o["exit_reason"], bars, iv or "",
                        notes=("exit: " + o.get("exit_text", "")) if o.get("exit_text") else "")
        if o["exit_time"] is None and bars is not None:   # open: excursions so far
            mfe, mae, hi, lo = excursions(window(bars, o["entry_time"], end), o["fill"], row["risk_ps"])
            row.update(mfe_R=mfe, mae_R=mae, mfe_price=hi, mae_price=lo)
        d = upsert(d, row)
        rows.append(row)
    save(d, path)
    return rows


def report(path=JOURNAL, since=None):
    d = load(path)
    if since:
        d = d[d["date"] >= since]
    out = {}
    for book, g in d.groupby("book"):
        c = g[g["status"] == "closed"]
        num = lambda col: pd.to_numeric(c[col], errors="coerce")
        R = num("R")
        out[book] = {"closed": int(len(c)), "open": int((g["status"] == "open").sum()),
                     "win_rate": round(float((R > 0).mean()), 3) if len(c) else None,
                     "avg_R": round(float(R.mean()), 3) if len(c) else None, "sum_R": round(float(R.sum()), 3),
                     "pnl": round(float(num("pnl").sum()), 2),
                     "avg_mfe_R": round(float(num("mfe_R").mean()), 3) if num("mfe_R").notna().any() else None,
                     "avg_mae_R": round(float(num("mae_R").mean()), 3) if num("mae_R").notna().any() else None,
                     "avg_slippage": round(float(num("slippage").mean()), 4) if num("slippage").notna().any() else None,
                     "avg_slippage_R": round(float(num("slippage_R").mean()), 3) if num("slippage_R").notna().any() else None,
                     "trades": [f"{r.date} {r.symbol} R={r.R} MFE={r.mfe_R} MAE={r.mae_R} [{r.verdict}]" for r in g.itertuples()]}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(prog="lib.journal")
    sp = ap.add_subparsers(dest="cmd", required=True)
    o = sp.add_parser("open")
    o.add_argument("--book", required=True); o.add_argument("--symbol", required=True)
    o.add_argument("--qty", type=int, required=True); o.add_argument("--fill", type=float, required=True)
    o.add_argument("--stop", type=float, required=True); o.add_argument("--signal", type=float)
    o.add_argument("--time"); o.add_argument("--thesis", default=""); o.add_argument("--setup")
    c = sp.add_parser("close")
    c.add_argument("--symbol", required=True); c.add_argument("--book"); c.add_argument("--exit", type=float, required=True)
    c.add_argument("--time"); c.add_argument("--reason", default=""); c.add_argument("--no-bars", action="store_true")
    b = sp.add_parser("backfill")
    b.add_argument("--date"); b.add_argument("--all", action="store_true"); b.add_argument("--no-bars", action="store_true")
    r = sp.add_parser("report"); r.add_argument("--since")
    for p_ in (o, c, b, r):
        p_.add_argument("--journal", default=JOURNAL)
    b.add_argument("--paper", default=PAPER)
    a = ap.parse_args(argv)
    try:
        if a.cmd == "open":
            res = open_trade(a.book, a.symbol, a.qty, a.fill, a.stop, time=a.time, signal=a.signal,
                             thesis=a.thesis, setup=a.setup, path=a.journal)
        elif a.cmd == "close":
            res = close_trade(a.symbol, a.exit, book=a.book, time=a.time, reason=a.reason,
                              no_bars=a.no_bars, path=a.journal)
        elif a.cmd == "backfill":
            res = backfill(None if a.all else (a.date or datetime.now().strftime("%Y-%m-%d")), not a.no_bars, a.journal, a.paper)
        else:
            res = report(a.journal, a.since)
    except SystemExit:
        raise
    except Exception as e:
        print(json.dumps({"error": f"{type(e).__name__}: {e}"})); return 3
    print(json.dumps(res, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
